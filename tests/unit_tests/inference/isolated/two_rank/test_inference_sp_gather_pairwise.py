# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Inference sequence-parallel all-gathers on the NVLS path, at TP=2 on exactly two ranks.

The DSA indexer's input gather, the hybrid model's LM-head gather and attention's QKV-column
gather (fewer KV groups than TP ranks) use the multimem all-gather when the symmetric buffer
and the device allow it. An all-gather is exact, so
they must match the NCCL path bit for bit, eagerly and replayed from a CUDA graph.
"""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from megatron.core.extensions.transformer_engine import TELinear, TENorm
from megatron.core.inference.communication.torch_symm_triton import is_device_nvls_capable
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_submodules,
)
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import inference_layers
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import MLATransformerConfig, TransformerConfig
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAIndexer,
    DSAIndexerSubmodules,
)
from megatron.core.transformer.spec_utils import ModuleSpec
from tests.unit_tests.test_utilities import Utils, clear_nvte_env_vars

TP_SIZE = 2


@pytest.fixture(scope="module", autouse=True)
def tp2_runtime():
    # The pairs profile allows skips, so a wrong world size must fail rather than skip.
    assert Utils.world_size == TP_SIZE, f"runs at exactly {TP_SIZE} ranks"
    Utils.initialize_model_parallel(tensor_model_parallel_size=TP_SIZE)
    if not is_device_nvls_capable(torch.device("cuda", torch.cuda.current_device())):
        Utils.destroy_model_parallel()
        pytest.skip("needs NVLS (multicast) capable devices")
    pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp", "cp"])
    SymmetricMemoryManager.get_buffer("tp", process_group=pg_collection.tp, size_mb=64)
    yield pg_collection
    torch.cuda.synchronize()
    SymmetricMemoryManager.destroy()  # its buffers are registered on this TP group
    Utils.destroy_model_parallel()


@pytest.fixture
def multimem_calls(monkeypatch):
    """Record the ``barrier_before`` flag of every multimem all-gather launched."""
    calls = []
    original = inference_layers.multimem_all_gather

    def record(*args, **kwargs):
        calls.append(kwargs.get("barrier_before", False))
        return original(*args, **kwargs)

    monkeypatch.setattr(inference_layers, "multimem_all_gather", record)
    yield calls
    InferenceMode.unset_active()


def _rank_randn(*shape, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed + torch.distributed.get_rank())
    return torch.randn(*shape, generator=generator, device="cuda", dtype=torch.bfloat16)


def _replay_matches(forward, inputs, reference):
    """Capture ``forward`` on static inputs, then replay it on ``inputs`` against ``reference``."""
    static = [torch.zeros_like(x) for x in inputs[0]]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward(*static)  # warm-up outside the capture
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = forward(*static)
    for args, expected in zip(inputs, reference):
        for buffer, x in zip(static, args):
            buffer.copy_(x)
        graph.replay()
        for out, ref in zip(static_out, expected):
            assert torch.equal(out, ref)


@torch.inference_mode()
def test_gather_helper_matches_nccl_eagerly_and_in_a_graph(tp2_runtime, multimem_calls):
    group = tp2_runtime.tp
    config = SimpleNamespace(inference_disable_triton_nvls_kernels=False)
    inputs = [(_rank_randn(8, 1, 256, seed=s), _rank_randn(8, 1, 72, seed=s + 50)) for s in (1, 2)]
    reference = [
        tuple(gather_from_sequence_parallel_region(x, group=group) for x in t) for t in inputs
    ]

    outputs = inference_layers.inference_gather_from_sequence_parallel_region(
        inputs[0], group, config
    )
    # One multimem all-gather per tensor; only the first barriers before reusing the buffer.
    assert multimem_calls == [True, False]
    assert all(torch.equal(out, ref) for out, ref in zip(outputs, reference[0]))

    def forward(x, qr):
        return inference_layers.inference_gather_from_sequence_parallel_region(
            (x, qr), group, config
        )

    _replay_matches(forward, inputs, reference)

    # Ineligible input (byte size not a multiple of 16): NCCL, same result.
    multimem_calls.clear()
    odd = _rank_randn(3, 1, 5, seed=7)
    (out,) = inference_layers.inference_gather_from_sequence_parallel_region((odd,), group, config)
    assert multimem_calls == []
    assert torch.equal(out, gather_from_sequence_parallel_region(odd, group=group))


def _build_indexer(pg_collection):
    model_parallel_cuda_manual_seed(123)
    config = MLATransformerConfig(
        num_layers=2,
        hidden_size=256,
        num_attention_heads=16,
        use_cpu_initialization=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        tensor_model_parallel_size=TP_SIZE,
        sequence_parallel=True,
        q_lora_rank=64,
        kv_lora_rank=64,
        qk_head_dim=64,
        qk_pos_emb_head_dim=32,
        v_head_dim=64,
        rope_type="rope",
        rotary_base=10000,
        rotary_percent=1.0,
        dsa_indexer_n_heads=8,
        dsa_indexer_head_dim=64,
        dsa_indexer_topk=32,
    )
    submodules = DSAIndexerSubmodules(
        linear_wq_b=ModuleSpec(module=TELinear),
        linear_wk=ModuleSpec(module=TELinear),
        k_norm=ModuleSpec(module=TENorm),
        linear_weights_proj=ModuleSpec(module=TELinear),
    )
    return DSAIndexer(config, submodules, pg_collection).cuda().eval()


@torch.inference_mode()
def test_dsa_indexer_input_gather_takes_the_multimem_path(tp2_runtime, multimem_calls):
    indexer = _build_indexer(tp2_runtime)
    inputs = [(_rank_randn(8, 1, 256, seed=s), _rank_randn(8, 1, 64, seed=s + 50)) for s in (3, 4)]
    # Reference: the NCCL gathers of the training path.
    reference = [indexer.forward_before_topk(x, qr) for x, qr in inputs]
    assert multimem_calls == []

    with InferenceMode.active():
        outputs = indexer.forward_before_topk(*inputs[0])
        assert multimem_calls == [True, False]  # x, then qr
        assert all(torch.equal(out, ref) for out, ref in zip(outputs, reference[0]))
        _replay_matches(indexer.forward_before_topk, inputs, reference)

        # Disabling the NVLS kernels falls back to NCCL with the same result.
        multimem_calls.clear()
        indexer.config.inference_disable_triton_nvls_kernels = True
        outputs = indexer.forward_before_topk(*inputs[1])
        indexer.config.inference_disable_triton_nvls_kernels = False
    assert multimem_calls == []
    assert all(torch.equal(out, ref) for out, ref in zip(outputs, reference[1]))


class _PassThroughDecoder(torch.nn.Module):
    """Stands in for the decoder: returns its (sequence-parallel) input as the hidden states."""

    input_tensor = None

    def forward(self, hidden_states, **kwargs):
        return hidden_states.unwrap()


class _LastTokenContext:
    """The parts of a dynamic inference context the LM head reads: logits of the last tokens."""

    num_speculative_tokens = 0
    logits_output_buffer = None

    def __init__(self, padded_token_count, last_token_rows):
        self.config = SimpleNamespace(materialize_only_last_token_logits=True)
        self.padded_active_token_count = padded_token_count
        self.last_token_rows = last_token_rows

    def is_static_batching(self):
        return False

    def is_dynamic_batching(self):
        return True

    def last_token_logits(self, logits):
        return logits.squeeze(0)[self.last_token_rows]


@torch.inference_mode()
def test_lm_head_gather_takes_the_multimem_path(tp2_runtime, multimem_calls):
    # The indexer test's config set the NVTE attention variables; the model sets its own.
    clear_nvte_env_vars()
    model_parallel_cuda_manual_seed(123)
    config = TransformerConfig(
        num_layers=1,
        hidden_size=256,
        num_attention_heads=4,
        use_cpu_initialization=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        tensor_model_parallel_size=TP_SIZE,
        sequence_parallel=True,
    )
    model = HybridModel(
        config=config,
        hybrid_stack_spec=hybrid_stack_spec,
        vocab_size=128,
        max_sequence_length=64,
        hybrid_layer_pattern="-",
        position_embedding_type="none",
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )
    model.decoder = _PassThroughDecoder()
    model = model.cuda().eval()
    # The inference-optimized logits all-gather follows the hidden-state gather on the same
    # buffer, so it must barrier first; route it through multimem too.
    model.output_layer.use_inference_optimized_all_gather = True

    padded_tokens = 16
    context = _LastTokenContext(padded_tokens, torch.tensor([3, 9, 15], device="cuda"))
    hidden = [(_rank_randn(padded_tokens // TP_SIZE, 1, 256, seed=s),) for s in (5, 6)]

    def forward(decoder_input):
        logits = model(
            input_ids=None,
            position_ids=None,
            attention_mask=None,
            decoder_input=decoder_input,
            inference_context=context,
            runtime_gather_output=True,
        )
        return (logits,)

    with InferenceMode.active():
        config.inference_disable_triton_nvls_kernels = True
        reference = [forward(*h) for h in hidden]
        assert multimem_calls == []

        config.inference_disable_triton_nvls_kernels = False
        (logits,) = forward(*hidden[0])
        # The hidden-state gather, then the logits gather, each behind a barrier.
        assert multimem_calls == [True, True]
        assert logits.shape == (1, 3, 128)
        assert torch.equal(logits, reference[0][0])
        _replay_matches(forward, hidden, reference)


@pytest.mark.parametrize("nvls", [True, False], ids=["multimem", "nccl"])
@torch.inference_mode()
def test_lm_head_gathers_logits_into_the_persistent_buffer(
    tp2_runtime, multimem_calls, cat_widths, nvls
):
    """Under CUDA graphs the controller sets ``logits_output_buffer``: the LM head gathers the
    logits straight into its rows, bit-identical to gathering first and copying them in."""
    clear_nvte_env_vars()
    model_parallel_cuda_manual_seed(123)
    config = TransformerConfig(
        num_layers=1,
        hidden_size=256,
        num_attention_heads=4,
        use_cpu_initialization=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        tensor_model_parallel_size=TP_SIZE,
        sequence_parallel=True,
    )
    model = HybridModel(
        config=config,
        hybrid_stack_spec=hybrid_stack_spec,
        vocab_size=128,
        max_sequence_length=64,
        hybrid_layer_pattern="-",
        position_embedding_type="none",
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )
    model.decoder = _PassThroughDecoder()
    model = model.cuda().eval()
    model.output_layer.use_inference_optimized_all_gather = True

    padded_tokens = 16
    context = _LastTokenContext(padded_tokens, torch.tensor([3, 9, 15], device="cuda"))
    hidden = [(_rank_randn(padded_tokens // TP_SIZE, 1, 256, seed=s),) for s in (5, 6)]
    # Padded rows past this step's three stay untouched.
    buffer = torch.full((1, 8, 128), -7.0, device="cuda")

    def forward(decoder_input):
        logits = model(
            input_ids=None,
            position_ids=None,
            attention_mask=None,
            decoder_input=decoder_input,
            inference_context=context,
            runtime_gather_output=True,
        )
        return (logits,)

    with InferenceMode.active():
        config.inference_disable_triton_nvls_kernels = not nvls
        # Reference: no persistent buffer, so the gathered logits are concatenated.
        reference = [forward(*h) for h in hidden]
        # The gathered logits (vocab 128), concatenated.
        assert cat_widths.count(128) == len(hidden)

        context.logits_output_buffer = buffer
        multimem_calls.clear()
        cat_widths.clear()
        (logits,) = forward(*hidden[0])
        assert multimem_calls == ([True, True] if nvls else [])
        assert 128 not in cat_widths  # concatenated straight into the buffer instead
        assert logits.data_ptr() == buffer.data_ptr()
        assert torch.equal(logits, reference[0][0])
        assert torch.all(buffer[0, 3:] == -7.0)
        _replay_matches(forward, hidden, reference)
        assert torch.all(buffer[0, 3:] == -7.0)
    config.inference_disable_triton_nvls_kernels = False


@pytest.fixture
def cat_widths(monkeypatch):
    """Record the output width of every last-dimension ``torch.cat`` into a new tensor (the
    full concatenation of the gathered columns used to be one); a ``torch.cat`` into an
    existing ``out`` tensor is not recorded."""
    widths = []
    original = torch.cat

    def record(tensors, dim=0, **kwargs):
        if dim in (-1, tensors[0].dim() - 1) and kwargs.get("out") is None:
            widths.append(sum(t.size(-1) for t in tensors))
        return original(tensors, dim, **kwargs)

    monkeypatch.setattr(torch, "cat", record)
    return widths


@torch.inference_mode()
def test_column_gather_copies_only_the_selected_columns(tp2_runtime, multimem_calls, cat_widths):
    group = tp2_runtime.tp
    config = SimpleNamespace(inference_disable_triton_nvls_kernels=False)
    cols = 48
    # Ranges in the full rank-ordered gather (width 96): one straddles the two ranks' chunks.
    ranges = [(32, 64), (80, 96)]
    inputs = [(_rank_randn(6, 1, cols, seed=s),) for s in (8, 9)]
    # Reference: the full last-dimension gather (NCCL), then the slices.
    reference = []
    for (x,) in inputs:
        full = inference_layers.gather_from_tensor_model_parallel_region(x, group=group)
        reference.append((torch.cat([full[..., s:e] for s, e in ranges], dim=-1),))
    cat_widths.clear()

    def forward(x):
        return (inference_layers.inference_gather_last_dim_columns(x, group, config, ranges, True),)

    (out,) = forward(*inputs[0])
    assert multimem_calls == [True]
    assert out.shape == (6, 1, 48) and torch.equal(out, reference[0][0])
    _replay_matches(forward, inputs, reference)
    # The selected columns are copied straight out of the gathered chunks: nothing
    # concatenates the full width of 96.
    assert max(cat_widths, default=0) < 96

    # Ineligible input (byte size not a multiple of 16): NCCL, same result.
    multimem_calls.clear()
    odd = _rank_randn(3, 1, 5, seed=10)
    full = inference_layers.gather_from_tensor_model_parallel_region(odd, group=group)
    out = inference_layers.inference_gather_last_dim_columns(odd, group, config, [(1, 2), (3, 8)])
    assert multimem_calls == []
    assert torch.equal(out, torch.cat([full[..., 1:2], full[..., 3:8]], dim=-1))


def _reference_qkv(attention, mixed_qkv, output_gate):
    """The rank's query, key, value (and gate) from the full last-dimension gather of its QKV
    columns: slice the rank's KV group, split it, then keep the rank's query and gate heads."""
    config, hn = attention.config, attention.hidden_size_per_attention_head
    full = inference_layers.gather_from_tensor_model_parallel_region(
        mixed_qkv, group=attention.pg_collection.tp
    )
    ranks_per_group = TP_SIZE // config.num_query_groups
    group, sub = divmod(torch.distributed.get_rank(attention.pg_collection.tp), ranks_per_group)
    width = full.size(-1) // config.num_query_groups
    columns = full[..., group * width : (group + 1) * width]
    heads = config.num_attention_heads // config.num_query_groups
    split = [heads * hn] + ([heads * hn] if output_gate else []) + [hn, hn]
    parts = list(torch.split(columns, split, dim=-1))
    for i in range(2 if output_gate else 1):  # query, gate: this rank's heads
        part = parts[i].reshape(*parts[i].shape[:2], -1, hn)
        parts[i] = part[:, :, sub * heads // ranks_per_group : (sub + 1) * heads // ranks_per_group]
    for i in (-2, -1):
        parts[i] = parts[i].unsqueeze(2)
    query, *rest = parts
    if output_gate:
        gate, key, value = rest
        return query, key, value, gate
    return (query, *rest)


@pytest.mark.parametrize("output_gate", [False, True])
@torch.inference_mode()
def test_attention_qkv_column_gather_matches_the_full_gather(
    tp2_runtime, multimem_calls, cat_widths, output_gate
):
    """With fewer KV groups than TP ranks, each rank keeps its own query (and gate) heads and
    its group's key and value from the all-gathered QKV columns. The inference (NVLS) and the
    training (NCCL) paths give exactly the heads of the full gather, and neither concatenates
    the full gathered width. The second rank's query heads span both ranks' columns."""
    clear_nvte_env_vars()
    model_parallel_cuda_manual_seed(123)
    config = TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        num_query_groups=1,
        attention_output_gate=output_gate,
        use_cpu_initialization=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        tensor_model_parallel_size=TP_SIZE,
    )
    attention = (
        SelfAttention(
            config,
            get_gpt_layer_with_transformer_engine_submodules().self_attention.submodules,
            layer_number=1,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=["tp", "cp", "dp"]
            ),
        )
        .cuda()
        .eval()
    )
    generator = torch.Generator(device="cuda").manual_seed(11)  # the same input on both ranks
    hidden = torch.randn(8, 1, 128, generator=generator, device="cuda", dtype=torch.bfloat16)
    mixed_qkv, _ = attention.linear_qkv(hidden)
    full_width = TP_SIZE * mixed_qkv.size(-1)
    reference = _reference_qkv(attention, mixed_qkv, output_gate)
    cat_widths.clear()

    for inference in (False, True):
        multimem_calls.clear()
        with InferenceMode.active() if inference else contextlib.nullcontext():
            outputs = attention.get_query_key_value_tensors(hidden, output_gate=output_gate)
        assert multimem_calls == ([True] if inference else [])
        assert len(outputs) == len(reference)
        for out, ref in zip(outputs, reference):
            assert out.shape == ref.shape and torch.equal(out, ref)
    assert max(cat_widths, default=0) < full_width
