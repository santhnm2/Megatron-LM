# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Sequence-parallel collectives fused into the NVLS dispatcher's, at TP=2=EP on two ranks.

The shortcut-MoE overlap path runs the compute layer's input all-gather inside the MoE
AllGather-V and the shared expert's output reduce-scatter inside the ReduceScatter-V: one
kernel and one barrier per pair. Each fused kernel must write what the separate kernels write,
bit for bit (the same copies and the same multimem reductions per element), eagerly and
replayed from a CUDA graph. The linear hooks that hand those collectives to the caller must
reproduce the ordinary forward exactly.
"""

import pytest
import torch

from megatron.core.inference.communication.torch_symm_triton import (
    is_device_nvls_capable,
    multimem_all_gather,
    multimem_all_gatherv_3tensor,
    multimem_reduce_scatter,
    multimem_reduce_scatter_v,
)
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import inference_layers
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.test_utilities import Utils, clear_nvte_env_vars

WORLD = 2
H, H_LAT, TOPK = 256, 64, 6
MAX_ROWS = 16


@pytest.fixture(scope="module", autouse=True)
def runtime():
    # The pairs profile allows skips, so a wrong world size must fail rather than skip.
    assert Utils.world_size == WORLD, f"runs at exactly {WORLD} ranks"
    clear_nvte_env_vars()
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=WORLD,
        expert_model_parallel_size=WORLD,
        expert_tensor_parallel_size=1,
    )
    if not is_device_nvls_capable(torch.device("cuda", torch.cuda.current_device())):
        Utils.destroy_model_parallel()
        pytest.skip("needs NVLS (multicast) capable devices")
    pgs = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp", "tp_ep"])

    def buf(key, group, shape, dtype):
        return SymmetricMemoryManager.get_buffer(
            key, process_group=group, size_mb=4
        ).maybe_get_tensor(shape, dtype)

    rows = MAX_ROWS * WORLD
    buffers = dict(
        tp=buf("tp", pgs.tp, [rows, H], torch.bfloat16),
        h=buf("ep_agv_h", pgs.tp_ep, [rows, H_LAT], torch.bfloat16),
        r=buf("ep_agv_r", pgs.tp_ep, [rows, TOPK], torch.int64),
        p=buf("ep_agv_p", pgs.tp_ep, [rows, TOPK], torch.float32),
        rsv_bf16=buf("ep_rsv_bf16", pgs.tp_ep, [rows, H_LAT], torch.bfloat16),
        rsv_fp32=buf("ep_rsv_fp32", pgs.tp_ep, [rows, H_LAT], torch.float32),
    )
    yield pgs, buffers
    torch.cuda.synchronize()
    SymmetricMemoryManager.destroy()
    Utils.destroy_model_parallel()


def _rank_rand(shape, dtype, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed * 7 + torch.distributed.get_rank())
    if dtype == torch.int64:
        return torch.randint(0, 64, shape, generator=gen, device="cuda", dtype=dtype)
    return torch.randn(*shape, generator=gen, device="cuda", dtype=torch.float32).to(dtype)


def _offsets(n):
    rank = torch.distributed.get_rank()
    return (
        torch.tensor([rank * n], dtype=torch.int32, device="cuda"),
        torch.tensor([n], dtype=torch.int32, device="cuda"),
    )


def _graph_replays_match(run, load_inputs, read_outputs, seeds):
    """Capture ``run`` once, then for each seed load inputs, replay, and compare against the
    eager reference that ``load_inputs`` returns."""
    load_inputs(seeds[0])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    torch.distributed.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for seed in seeds:
        expected = load_inputs(seed)
        torch.cuda.synchronize()
        torch.distributed.barrier()
        graph.replay()
        torch.cuda.synchronize()
        for out, ref in zip(read_outputs(), expected):
            assert torch.equal(out, ref)
        torch.distributed.barrier()


@pytest.mark.parametrize("n", [1, 3, 8])
@torch.inference_mode()
def test_all_gatherv_with_sp_gather_matches_separate_kernels(runtime, n):
    _, b = runtime
    rank_off, ep_max = _offsets(n)
    T = n * WORLD
    outs = (b["h"]["tensor"][:T], b["r"]["tensor"][:T], b["p"]["tensor"][:T])
    sp_out = b["tp"]["tensor"][:T]
    handles = (b["h"]["handle"], b["r"]["handle"], b["p"]["handle"])
    inputs = {}

    def load(seed):
        inputs.update(
            h=_rank_rand((n, H_LAT), torch.bfloat16, seed),
            r=_rank_rand((n, TOPK), torch.int64, seed + 1),
            p=_rank_rand((n, TOPK), torch.float32, seed + 2),
            x=_rank_rand((n, H), torch.bfloat16, seed + 3),
        )
        torch.distributed.barrier()
        multimem_all_gatherv_3tensor(
            *outs,
            inputs["h"],
            inputs["r"],
            inputs["p"],
            *handles,
            rank_token_offset=rank_off,
            ep_max_tokens=ep_max,
            per_rank_max_tokens=MAX_ROWS,
        )
        multimem_all_gather(sp_out, inputs["x"], b["tp"]["handle"])
        torch.cuda.synchronize()
        expected = [t.clone() for t in (*outs, sp_out)]
        torch.distributed.barrier()
        for t in (*outs, sp_out):
            t.zero_()
        torch.cuda.synchronize()
        torch.distributed.barrier()
        return expected

    def fused():
        multimem_all_gatherv_3tensor(
            *outs,
            inputs["h"],
            inputs["r"],
            inputs["p"],
            *handles,
            rank_token_offset=rank_off,
            ep_max_tokens=ep_max,
            per_rank_max_tokens=MAX_ROWS,
            sp_output=sp_out,
            sp_input=inputs["x"],
            sp_symm_mem_hdl=b["tp"]["handle"],
        )

    # Eager.
    expected = load(1)
    fused()
    torch.cuda.synchronize()
    for out, ref in zip((*outs, sp_out), expected):
        assert torch.equal(out, ref)
    # The SP rows are this rank's and its peer's shards in TP order (exact all-gather).
    gathered = [torch.empty_like(inputs["x"]) for _ in range(WORLD)]
    torch.distributed.all_gather(gathered, inputs["x"])
    assert torch.equal(sp_out, torch.cat(gathered))

    # CUDA graph: static input tensors, refreshed in place per seed.
    static = {k: v.clone() for k, v in inputs.items()}

    def load_static(seed):
        expected = load(seed)
        for k, v in inputs.items():
            static[k].copy_(v)
        inputs.update(static)
        return expected

    inputs.update(static)
    _graph_replays_match(fused, load_static, lambda: (*outs, sp_out), seeds=[2, 3])


@pytest.mark.parametrize("combine_dtype", ["bf16", "fp32"])
@pytest.mark.parametrize("n", [1, 3, 8])
@torch.inference_mode()
def test_reduce_scatter_v_with_sp_reduce_scatter_matches_separate_kernels(
    runtime, n, combine_dtype
):
    _, b = runtime
    rank_off, ep_max = _offsets(n)
    T = n * WORLD
    rsv = b[f"rsv_{combine_dtype}"]
    rsv_in, sp_in = rsv["tensor"][:T], b["tp"]["tensor"][:T]
    rsv_out = torch.empty(n, H_LAT, device="cuda", dtype=rsv_in.dtype)
    sp_out = torch.empty(n, H, device="cuda", dtype=torch.bfloat16)

    def load(seed):
        rsv_in.copy_(_rank_rand((T, H_LAT), rsv_in.dtype, seed))
        sp_in.copy_(_rank_rand((T, H), torch.bfloat16, seed + 1))
        torch.cuda.synchronize()
        torch.distributed.barrier()
        multimem_reduce_scatter(sp_out, sp_in, b["tp"]["handle"])
        multimem_reduce_scatter_v(
            rsv_out,
            rsv_in,
            rsv["handle"],
            rank_token_offset=rank_off,
            ep_max_tokens=ep_max,
            per_rank_max_tokens=MAX_ROWS,
        )
        torch.cuda.synchronize()
        expected = [rsv_out.clone(), sp_out.clone()]
        rsv_out.zero_()
        sp_out.zero_()
        torch.cuda.synchronize()
        torch.distributed.barrier()
        return expected

    def fused():
        multimem_reduce_scatter_v(
            rsv_out,
            rsv_in,
            rsv["handle"],
            rank_token_offset=rank_off,
            ep_max_tokens=ep_max,
            per_rank_max_tokens=MAX_ROWS,
            sp_output=sp_out,
            sp_input=sp_in,
            sp_symm_mem_hdl=b["tp"]["handle"],
        )

    expected = load(1)
    fused()
    torch.cuda.synchronize()
    assert torch.equal(rsv_out, expected[0]) and torch.equal(sp_out, expected[1])
    _graph_replays_match(fused, load, lambda: (rsv_out, sp_out), seeds=[2, 3])


def _linear_config():
    return TransformerConfig(
        num_layers=1,
        hidden_size=H,
        num_attention_heads=4,
        params_dtype=torch.bfloat16,
        bf16=True,
        tensor_model_parallel_size=WORLD,
        sequence_parallel=True,
        transformer_impl="inference_optimized",
        normalization="RMSNorm",
        add_bias_linear=False,
        use_cpu_initialization=True,
    )


@torch.inference_mode()
def test_column_parallel_takes_a_caller_gathered_input(runtime):
    pgs, _ = runtime
    model_parallel_cuda_manual_seed(123)
    linear = inference_layers.InferenceColumnParallelLinear(
        H,
        2 * H,
        config=_linear_config(),
        init_method=torch.nn.init.normal_,
        gather_output=False,
        bias=False,
        skip_bias_add=True,
        is_expert=False,
        tp_group=pgs.tp,
    ).cuda()
    linear.eval()
    x = _rank_rand((5, 1, H), torch.bfloat16, 11)
    reference, _ = linear(x)

    gather = linear.input_all_gather(x)
    assert gather is not None
    multimem_all_gather(*gather)  # stands in for the fused dispatch kernel
    out, _ = linear(x)
    assert torch.equal(out, reference)
    assert linear._gathered_input is None

    # A pre-gathered input is bound to the tensor it was gathered from.
    linear.input_all_gather(x)
    with pytest.raises(RuntimeError, match="does not belong"):
        linear(x[:4])
    # Ineligible (barrier requested before the gather): the layer gathers itself.
    linear.set_barrier_before_all_gather(True)
    assert linear.input_all_gather(x) is None
    linear.set_barrier_before_all_gather(False)


@torch.inference_mode()
def test_row_parallel_defers_its_reduce_scatter_to_the_caller(runtime):
    pgs, _ = runtime
    model_parallel_cuda_manual_seed(123)
    linear = inference_layers.InferenceRowParallelLinear(
        2 * H,
        H,
        config=_linear_config(),
        init_method=torch.nn.init.normal_,
        bias=False,
        input_is_parallel=True,
        skip_bias_add=True,
        is_expert=False,
        tp_group=pgs.tp,
    ).cuda()
    linear.eval()
    x = _rank_rand((6, 1, 2 * H // WORLD), torch.bfloat16, 21)
    reference, _ = linear(x)

    linear.defer_reduce_scatter()
    out, _ = linear(x)
    deferred = linear.take_deferred_reduce_scatter()
    assert deferred is not None and deferred[0] is out
    multimem_reduce_scatter(*deferred)  # stands in for the fused combine kernel
    assert torch.equal(out, reference)
    # One forward only: the next one reduces itself.
    out2, _ = linear(x)
    assert torch.equal(out2, reference)
    assert linear.take_deferred_reduce_scatter() is None
