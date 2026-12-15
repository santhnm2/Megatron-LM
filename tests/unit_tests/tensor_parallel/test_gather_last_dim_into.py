# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The vocab-parallel output all-gather written straight into a destination tensor.

`ColumnParallelLinear.gather_tensor_parallel_output(out=...)` (used by the LM head to fill the
controller's persistent logits buffer) must give exactly ``out.copy_(<gathered output>)`` on the
multimem (NVLS) path, the inference NCCL fallback and the default NCCL path, eagerly and replayed
from a CUDA graph, while copying the logits once instead of concatenating them first.
"""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from megatron.core.inference.communication.torch_symm_triton import is_device_nvls_capable
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.inference.utils import InferenceMode
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import inference_layers, mappings
from megatron.core.tensor_parallel.layers import ColumnParallelLinear
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

VOCAB = 512
HIDDEN = 64
BUFFER_ROWS = 24


class _LogitsWrites(TorchDispatchMode):
    """Record the ops that write the gathered logits' element count (views and allocations,
    which move no data, are not recorded)."""

    def __init__(self, numel):
        super().__init__()
        self.numel = numel
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func.overloadpacket.__name__
        if (
            isinstance(out, torch.Tensor)
            and out.numel() == self.numel
            and not func.is_view
            and not name.startswith(("empty", "alias"))
        ):
            self.ops.append(name)
        return out


@pytest.fixture(params=[2, 4], ids=lambda tp: f"tp{tp}")
def tp_group(request):
    tp = request.param
    if Utils.world_size < tp or Utils.world_size % tp:
        pytest.skip(f"{Utils.world_size} ranks do not split into TP={tp}")
    Utils.initialize_model_parallel(tensor_model_parallel_size=tp)
    group = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp"]).tp
    nvls = is_device_nvls_capable(torch.device("cuda", torch.cuda.current_device()))
    if nvls:
        SymmetricMemoryManager.get_buffer("tp", process_group=group, size_mb=8)
    yield group, nvls
    torch.cuda.synchronize()
    SymmetricMemoryManager.destroy()
    InferenceMode.unset_active()
    Utils.destroy_model_parallel()


@pytest.fixture
def collective_calls(monkeypatch):
    """Record which all-gather ran: "multimem" or "nccl"."""
    calls = []
    multimem, nccl = inference_layers.multimem_all_gather, mappings.dist_all_gather_func

    def record_multimem(*args, **kwargs):
        calls.append("multimem")
        return multimem(*args, **kwargs)

    def record_nccl(*args, **kwargs):
        calls.append("nccl")
        return nccl(*args, **kwargs)

    monkeypatch.setattr(inference_layers, "multimem_all_gather", record_multimem)
    monkeypatch.setattr(mappings, "dist_all_gather_func", record_nccl)
    return calls


def _lm_head(group, path):
    model_parallel_cuda_manual_seed(123)
    config = TransformerConfig(
        num_layers=1,
        hidden_size=HIDDEN,
        num_attention_heads=4,
        use_cpu_initialization=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        tensor_model_parallel_size=group.size(),
    )
    head = ColumnParallelLinear(
        HIDDEN,
        VOCAB,
        config=config,
        init_method=torch.nn.init.normal_,
        bias=False,
        gather_output=True,
        tp_group=group,
    )
    # As built with transformer_impl="inference_optimized" (default path: the training gather);
    # "nccl" disables the NVLS kernels, so the inference gather falls back to NCCL.
    head.use_inference_optimized_all_gather = path != "default"
    config.inference_disable_triton_nvls_kernels = path == "nccl"
    return head.cuda().eval()


def _rank_randn(rows, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed + torch.distributed.get_rank())
    return torch.randn(rows, 1, HIDDEN, generator=generator, device="cuda", dtype=torch.bfloat16)


@pytest.mark.parametrize("output_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("rows", [7])
@pytest.mark.parametrize("path", ["multimem", "nccl", "default"])
@torch.inference_mode()
def test_gather_into_buffer_matches_gather_then_copy(
    tp_group, collective_calls, path, rows, output_dtype
):
    group, nvls = tp_group
    if path == "multimem" and not nvls:
        pytest.skip("needs NVLS (multicast) capable devices")
    head = _lm_head(group, path)
    expected_call = "multimem" if path == "multimem" else "nccl"
    # The controller's persistent fp32 logits buffer; the rows past this step's stay untouched.
    buffer = torch.full((1, BUFFER_ROWS, VOCAB), -7.0, device="cuda")
    inputs = [_rank_randn(rows, seed) for seed in (1, 2)]

    # Back-to-back all-gathers on the shared symmetric buffer: each barriers first (as the LM
    # head's does after the hidden-state gather), so no rank overwrites a peer's unread result.
    def old(x):
        logits, _ = head(x, output_dtype=output_dtype, inference_tp_ag_barrier=True)
        buffer[0, :rows].copy_(logits.squeeze(1).float())
        return buffer[0, :rows].unsqueeze(1)

    def new(x):
        dst = buffer[0, :rows].unsqueeze(1)
        logits, _ = head(
            x, output_dtype=output_dtype, inference_tp_ag_barrier=True, gather_output_into=dst
        )
        assert logits.data_ptr() == buffer.data_ptr()
        return logits

    with InferenceMode.active() if path != "default" else torch.inference_mode():
        reference = []
        for x in inputs:
            reference.append(old(x).clone())
        assert collective_calls == [expected_call] * len(inputs)

        # Eager: the same logits, written once (no intermediate tensor, no second copy).
        collective_calls.clear()
        buffer.fill_(-7.0)
        with _LogitsWrites(rows * VOCAB) as writes:
            out = new(inputs[0])
        assert collective_calls == [expected_call]
        # In place: the concatenation kernel into the buffer, or a casting copy into it.
        assert writes.ops == (["cat"] if output_dtype == buffer.dtype else ["copy_"])
        assert torch.equal(out, reference[0])
        assert torch.all(buffer[0, rows:] == -7.0)
        with _LogitsWrites(rows * VOCAB) as writes:
            old(inputs[0])
        assert writes.ops.count("copy_") + writes.ops.count("cat") == 2

        # CUDA graph replay on new inputs.
        static = torch.zeros_like(inputs[0])
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            new(static)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = new(static)
        for x, ref in zip(inputs, reference):
            buffer.fill_(-7.0)
            static.copy_(x)
            graph.replay()
            assert torch.equal(static_out, ref)
            assert torch.all(buffer[0, rows:] == -7.0)


def test_copy_first_dim_gather_to_last_dim_matches_cat():
    """Beyond the head test: casting and non-contiguous destinations equal cat-then-copy."""
    for world_size, lead, n, src, dst, pad in (
        (2, (5, 1), 8, torch.float32, torch.float32, 0),
        (4, (3, 2), 12, torch.float32, torch.float32, 4),  # rows of a wider tensor
        (4, (3, 2), 12, torch.bfloat16, torch.float32, 0),
        (8, (1,), 4, torch.float32, torch.bfloat16, 0),
    ):
        gathered = torch.randn(world_size * lead[0], *lead[1:], n, device="cuda").to(src)
        expected = torch.cat(gathered.chunk(world_size, dim=0), dim=-1).to(dst)
        wide = torch.zeros(*lead, world_size * n + pad, device="cuda", dtype=dst)
        out = wide[..., : world_size * n]
        assert mappings.copy_first_dim_gather_to_last_dim(gathered, world_size, out) is out
        assert torch.equal(out, expected)
        assert not wide[..., world_size * n :].any()
