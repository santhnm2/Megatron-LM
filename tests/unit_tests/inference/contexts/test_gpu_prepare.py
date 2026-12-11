# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Differential tests of the GPU-side decode prepare against the CPU prepare.

Two identical contexts run the same decode steps with the same accepted draft counts. One
prepares each successor forward as the async-overlap step always has (CPU rewind, then
`prepare_requests` + `initialize_attention_state` + the bookkeeping transfer); the other through
`gpu_prepare_*` (worst-case allocation, one transfer and the GPU length derivation, CPU rewind
after the launch). Between steps both GPU bookkeeping buffers are scrambled the same way, as the
MTP draft forwards overwrite them.

Everything the forward reads must be identical. The one allowed difference is the documented
one: the GPU path may own one more KV block per request, allocated for full acceptance up to a
step before the CPU path would; physical block ids therefore differ and are compared through the
(row, column) mapping.
"""

import types

import pytest
import torch

from megatron.core.inference.config import InferenceConfig, MambaInferenceStateConfig
from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
from megatron.core.inference.inference_request import DynamicInferenceRequest
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.text_generation_controllers.text_generation_controller import (
    TextGenerationController,
)
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.single_rank

BLOCK_SIZE_TOKENS = 8
MAX_SEQUENCE_LENGTH = 96
DEVICE = "cuda"

# Fields holding physical KV block ids; compared through the (row, column) mapping.
_BLOCK_ID_FIELDS = ("token_to_block_idx", "mha_block_table")


def _make_context(num_speculative_tokens, is_hybrid_model, max_requests=8, buffer_size_gb=0.1):
    mamba_inference_state_config = None
    layer_type_list = None
    if is_hybrid_model:
        layer_type_list = [Symbols.MAMBA, Symbols.MLP, Symbols.ATTENTION, Symbols.MLP]
        mamba_inference_state_config = MambaInferenceStateConfig(
            layer_type_list=layer_type_list,
            conv_states_shape=(544, 4),
            ssm_states_shape=(8, 64, 16),
            conv_states_dtype=torch.bfloat16,
            ssm_states_dtype=torch.bfloat16,
        )
    context = DynamicInferenceContext(
        model_config=TransformerConfig(
            params_dtype=torch.bfloat16,
            num_layers=4,
            kv_channels=16,
            num_attention_heads=4,
            mtp_num_layers=1,
            mtp_use_repeated_layer=True,
        ),
        inference_config=InferenceConfig(
            max_sequence_length=MAX_SEQUENCE_LENGTH,
            buffer_size_gb=buffer_size_gb,
            paused_buffer_size_gb=0.02,
            block_size_tokens=BLOCK_SIZE_TOKENS,
            max_tokens=256,
            max_requests=max_requests,
            num_cuda_graphs=4,
            num_speculative_tokens=num_speculative_tokens,
            mamba_inference_state_config=mamba_inference_state_config,
            layer_type_list=layer_type_list,
            enable_prefix_caching=True,
            use_flashinfer_fused_rope=None,
            unified_memory_level=0,
        ),
    )
    assert context.enable_mtp_kv_cache
    return context


def _controller(context, accepted):
    controller = TextGenerationController.__new__(TextGenerationController)
    controller.inference_wrapped_model = types.SimpleNamespace(inference_context=context)
    controller.num_speculative_tokens = context.num_speculative_tokens
    controller._accepted_token_counts_per_request = accepted.to(DEVICE)
    return controller


def _add_and_start_decoding(context, prompt_lengths):
    """Prefill `prompt_lengths` requests, then prepare and publish their first decode forward."""
    for i, length in enumerate(prompt_lengths):
        context.add_request(
            DynamicInferenceRequest(
                request_id=i,
                prompt_tokens=torch.arange(length, device=DEVICE) + 7 * i,
                sampling_params=SamplingParams(num_tokens_to_generate=1000),
                block_size_tokens=BLOCK_SIZE_TOKENS,
                enable_prefix_caching=True,
            )
        )
    context.initialize_attention_state()
    n = len(prompt_lengths)
    d = context.num_speculative_tokens
    context.update_requests(
        torch.ones(n, dtype=torch.int32, device=DEVICE),
        torch.full((n,), 3, dtype=torch.int64, device=DEVICE),
        torch.full((d, n), 4, dtype=torch.int64, device=DEVICE),
    )
    context.initialize_attention_state(transfer_bookkeeping_to_gpu=False)
    context.transfer_bookkeeping_to_gpu(skip_token_input_ids=True, record_done_event=True)
    torch.cuda.synchronize()


def _scramble(context, seed):
    """Overwrite the GPU bookkeeping (except the input ids) as the MTP draft forwards do."""
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    offset = context.token_to_input_ids.numel() * context.token_to_input_ids.element_size()
    buf = context.gpu_view._buf
    buf[offset:] = torch.randint(0, 256, (buf.numel() - offset,), generator=gen, device=DEVICE).to(
        torch.uint8
    )
    mha = context.graph_attn_metadata["mha_metadata"]
    mha.set_state_data(padded_active_request_count=1, max_seqlen_q=1, max_seqlen_k=1)


def _cpu_step(context, accepted):
    controller = _controller(context, accepted)
    released, mask = controller._rewind_kv_cache(accepted_counts_cpu=accepted)
    context.kv_block_allocator.release_memory_blocks(released[mask])
    resolved = context.get_active_sequence_lengths() + 1
    context.prepare_requests()
    context.initialize_attention_state(transfer_bookkeeping_to_gpu=False)
    context.transfer_bookkeeping_to_gpu(skip_token_input_ids=True, record_done_event=True)
    return resolved


def _gpu_step(context, accepted):
    assert context.gpu_prepare_ready()
    assert context.gpu_prepare_agree()
    n = context.total_request_count
    # The verified base position, as `_run_async_sched_sample_mtp` derives it on the GPU.
    base = (context.request_kv_length_offsets[:n] + accepted + 1).to(DEVICE, torch.int64)
    controller = _controller(context, accepted)
    controller._rewind_mamba_states()
    context.gpu_prepare_allocate()
    context.gpu_prepare_publish(base)
    released, mask = controller._rewind_kv_cache_cpu(accepted)
    context.kv_block_allocator.release_memory_blocks(released[mask])
    resolved = context.get_active_sequence_lengths() + 1
    context.gpu_prepare_reconcile()
    return resolved


def _block_map(cpu_ctx, gpu_ctx):
    """Physical block id of the CPU path -> the GPU path's, by (row, column)."""
    mapping = {
        cpu_ctx.kv_block_allocator.dummy_block_idx: gpu_ctx.kv_block_allocator.dummy_block_idx
    }
    for r in range(cpu_ctx.total_request_count):
        count = int(cpu_ctx.request_kv_block_counts[r])
        for c in range(count):
            a = int(cpu_ctx.request_to_kv_block_ids[r, c])
            b = int(gpu_ctx.request_to_kv_block_ids[r, c])
            assert mapping.setdefault(a, b) == b
    return mapping


def _assert_equivalent(cpu_ctx, gpu_ctx):
    n = cpu_ctx.total_request_count
    assert gpu_ctx.total_request_count == n
    d = cpu_ctx.num_speculative_tokens
    rows = slice(0, n)
    # Request-level CPU bookkeeping.
    for name in (
        "request_kv_length_offsets",
        "request_query_lengths",
        "request_last_kv_block_offset",
        "request_in_prefill_status_tensor",
    ):
        assert torch.equal(getattr(cpu_ctx, name)[rows], getattr(gpu_ctx, name)[rows]), name
    # Block ownership: the GPU path owns what the CPU path does, plus at most one block per
    # request reserved early for full acceptance -- never one a request could not reach.
    extra = gpu_ctx.request_kv_block_counts[rows] - cpu_ctx.request_kv_block_counts[rows]
    assert ((extra == 0) | (extra == 1)).all(), extra
    worst = (
        gpu_ctx.request_kv_length_offsets[rows]
        + gpu_ctx.request_query_lengths[rows]
        + gpu_ctx._decode_kv_lookahead_tokens
        + d
        + 1
        + BLOCK_SIZE_TOKENS
        - 1
    ) // BLOCK_SIZE_TOKENS
    assert (gpu_ctx.request_kv_block_counts[rows] <= worst).all()
    mapping = _block_map(cpu_ctx, gpu_ctx)
    last_columns = (
        gpu_ctx.request_kv_length_offsets[rows] + gpu_ctx.request_query_lengths[rows] - 1
    ) // BLOCK_SIZE_TOKENS
    for r in range(n):
        assert (
            int(gpu_ctx.request_last_kv_block_id[r])
            == mapping[int(cpu_ctx.request_last_kv_block_id[r])]
        )
        assert int(gpu_ctx.request_last_kv_block_id[r]) == int(
            gpu_ctx.request_to_kv_block_ids[r, last_columns[r]]
        )
    # Early-reserved blocks are not registered for prefix reuse (only prompt blocks are).
    pc_state = getattr(gpu_ctx.kv_block_allocator, "pc_state", None)
    if pc_state is not None:
        for r in torch.nonzero(extra, as_tuple=True)[0].tolist():
            block = int(gpu_ctx.request_to_kv_block_ids[r, int(cpu_ctx.request_kv_block_counts[r])])
            assert int(pc_state.block_hashes[block]) == -1

    # Everything the forward reads.
    torch.cuda.synchronize()
    cpu_view, gpu_view = cpu_ctx.gpu_view, gpu_ctx.gpu_view
    for name, value in vars(cpu_view).items():
        if not isinstance(value, torch.Tensor) or name == "_buf" or name in _BLOCK_ID_FIELDS:
            continue
        if name == "token_to_input_ids":
            continue  # populated from the GPU samples by the controller on both paths
        assert torch.equal(value, getattr(gpu_view, name)), name
    remap = lambda t: torch.tensor([mapping.get(int(v), int(v)) for v in t.flatten().tolist()])
    tokens = cpu_ctx.padded_active_token_count
    assert torch.equal(
        remap(cpu_view.token_to_block_idx[:tokens].cpu()),
        gpu_view.token_to_block_idx[:tokens].cpu(),
    )
    padded = cpu_ctx.padded_active_request_count
    cpu_table = cpu_view.mha_block_table[:padded].cpu()
    gpu_table = gpu_view.mha_block_table[:padded].cpu()
    dummy = gpu_ctx.kv_block_allocator.dummy_block_idx
    early = (cpu_table == cpu_ctx.kv_block_allocator.dummy_block_idx) & (gpu_table != dummy)
    for r, c in torch.nonzero(early).tolist():
        assert r < n and c == int(cpu_ctx.request_kv_block_counts[r]), (r, c)
    same = ~early
    assert torch.equal(remap(cpu_table)[same.flatten()], gpu_table.flatten()[same.flatten()])
    cpu_mha = cpu_ctx.active_attn_metadata["mha_metadata"]
    gpu_mha = gpu_ctx.active_attn_metadata["mha_metadata"]
    assert (cpu_mha._max_seqlen_q, cpu_mha._max_seqlen_k) == (
        gpu_mha._max_seqlen_q,
        gpu_mha._max_seqlen_k,
    )
    assert cpu_mha.state_data["block_table"].shape == gpu_mha.state_data["block_table"].shape
    assert cpu_ctx.padded_batch_dimensions == gpu_ctx.padded_batch_dimensions
    assert gpu_ctx.using_cuda_graph_this_step()


class TestGpuPrepare:

    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        model_parallel_cuda_manual_seed(123)

    @classmethod
    def teardown_class(cls):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("is_hybrid_model", [False, True])
    @pytest.mark.parametrize("num_speculative_tokens", [1, 2, 3])
    @pytest.mark.parametrize("acceptance", ["none", "all", "random"])
    def test_gpu_prepare_matches_cpu_prepare(
        self, is_hybrid_model, num_speculative_tokens, acceptance
    ):
        # Prompts ending at every offset near a block boundary, and a short one (padding
        # requests fill the graph).
        prompt_lengths = [5, 6, 7, 8, 13]
        cpu_ctx = _make_context(num_speculative_tokens, is_hybrid_model)
        gpu_ctx = _make_context(num_speculative_tokens, is_hybrid_model)
        for ctx in (cpu_ctx, gpu_ctx):
            _add_and_start_decoding(ctx, prompt_lengths)
        assert gpu_ctx.gpu_prepare_ready()
        n = len(prompt_lengths)
        gen = torch.Generator().manual_seed(num_speculative_tokens)
        steps = 0
        while cpu_ctx.can_prepare_requests():
            assert gpu_ctx.can_prepare_requests()
            if acceptance == "none":
                accepted = torch.zeros(n, dtype=torch.int64)
            elif acceptance == "all":
                accepted = torch.full((n,), num_speculative_tokens, dtype=torch.int64)
            else:
                accepted = torch.randint(0, num_speculative_tokens + 1, (n,), generator=gen)
            for ctx in (cpu_ctx, gpu_ctx):
                _scramble(ctx, seed=steps)
            resolved_cpu = _cpu_step(cpu_ctx, accepted)
            resolved_gpu = _gpu_step(gpu_ctx, accepted)
            assert torch.equal(resolved_cpu, resolved_gpu)
            _assert_equivalent(cpu_ctx, gpu_ctx)
            steps += 1
        # The max-length bound stops both paths at the same step.
        assert not gpu_ctx.can_prepare_requests()
        assert steps > 2 * BLOCK_SIZE_TOKENS // (num_speculative_tokens + 1)

    def test_block_is_reserved_one_step_early_without_output_effect(self):
        """A rejected step whose full-acceptance successor would cross a block boundary.

        The GPU path reserves the next block before the accepted count is known; the CPU path
        only once the request reaches it. Every position the forward writes or reads maps to
        the same logical block on both paths, and the early block is not a cached prefix block.
        """
        d = 2
        cpu_ctx, gpu_ctx = _make_context(d, False), _make_context(d, False)
        for ctx in (cpu_ctx, gpu_ctx):
            # Prompt of 3: the first decode forward writes positions 3..5 of block 0.
            _add_and_start_decoding(ctx, [3])
        # Accepting nothing advances one position per step. The CPU path reserves block 2 once
        # the committed length plus the 2D lookahead passes 16 (length 13); the GPU path
        # reserves for full acceptance, D more positions ahead (length 10), so for three steps
        # it owns a block the CPU path does not.
        early_seen = False
        for step in range(14):
            accepted = torch.zeros(1, dtype=torch.int64)
            for ctx in (cpu_ctx, gpu_ctx):
                _scramble(ctx, seed=100 + step)
            _cpu_step(cpu_ctx, accepted)
            _gpu_step(gpu_ctx, accepted)
            _assert_equivalent(cpu_ctx, gpu_ctx)
            early_seen |= bool(
                gpu_ctx.request_kv_block_counts[0] > cpu_ctx.request_kv_block_counts[0]
            )
        assert early_seen, "the scenario never reserved a block early"

    @staticmethod
    def _decode_until_a_block_is_needed(d):
        """A context whose next decode forward must reserve at least one block."""
        ctx = _make_context(d, False)
        _add_and_start_decoding(ctx, [7, 7, 7])
        full = torch.full((3,), d, dtype=torch.int64)
        while int(ctx._next_decode_block_counts(slice(0, 3)).sum()) == 0:
            _scramble(ctx, seed=0)
            _gpu_step(ctx, full)
        return ctx, int(ctx._next_decode_block_counts(slice(0, 3)).sum())

    @pytest.mark.parametrize("shortfall", [0, 1])
    def test_reservation_is_the_demand_the_overlap_gate_checks(self, shortfall):
        """The worst-case reservation is exactly the demand `can_prepare_requests` checks.

        With the pool holding exactly that demand the gate admits the overlap step and the
        reservation leaves the pool empty and nothing owed; one block short, the gate refuses
        the overlap step (the CPU path then runs), so the reservation never over-commits.
        """
        ctx, need = self._decode_until_a_block_is_needed(2)
        allocator = ctx.kv_block_allocator
        allocator.allocate_memory_blocks(allocator.get_allocatable_count() - need + shortfall)
        assert ctx.can_prepare_requests() == (not shortfall)
        if shortfall:
            return
        assert ctx.gpu_prepare_ready() and ctx.gpu_prepare_agree()
        ctx.gpu_prepare_allocate()
        assert int(ctx._next_decode_block_counts(slice(0, 3)).sum()) == 0
        assert allocator.get_allocatable_count() == 0

    def test_lifecycle_changes_take_the_cpu_path(self):
        d = 2
        ctx = _make_context(d, False)
        _add_and_start_decoding(ctx, [5, 9])
        assert ctx.gpu_prepare_ready()
        # A finished request compacts the rows of the forward in flight.
        ctx.resolve_requests(torch.tensor([0, 1], dtype=torch.uint8))
        assert not ctx.gpu_prepare_ready()

        ctx = _make_context(d, False)
        _add_and_start_decoding(ctx, [5, 9])
        ctx.update_requests(
            torch.ones(2, dtype=torch.int32, device=DEVICE),
            torch.full((2,), 3, dtype=torch.int64, device=DEVICE),
            torch.full((d, 2), 4, dtype=torch.int64, device=DEVICE),
        )
        assert not ctx.gpu_prepare_ready()

        ctx = _make_context(d, False)
        _add_and_start_decoding(ctx, [5, 9])
        ctx.reset()
        assert not ctx.gpu_prepare_ready()

    def test_changed_graph_agreement_is_reused_by_the_cpu_prepare(self):
        """When the agreed graph differs, the CPU prepare reuses the agreement (one per step)."""
        d = 2
        ctx = _make_context(d, False)
        _add_and_start_decoding(ctx, [5, 9])
        template = ctx._gpu_prepare_template
        template.padded_batch_dimensions = None  # pretend the previous step ran another graph
        calls = []
        agree = ctx._agree_step_graph
        ctx._agree_step_graph = lambda dims: calls.append(dims) or agree(dims)
        assert not ctx.gpu_prepare_agree()
        assert not ctx.gpu_prepare_ready()
        _cpu_step(ctx, torch.zeros(2, dtype=torch.int64))
        assert len(calls) == 1
        assert ctx._preagreed_step_graph is None
        assert ctx.gpu_prepare_ready()
