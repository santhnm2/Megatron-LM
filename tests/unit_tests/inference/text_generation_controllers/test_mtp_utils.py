# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for MTP Triton kernels.

Each test runs both the pure-PyTorch reference (from mtp_utils_pytorch) and
the Triton kernel (from mtp_utils_triton) on the same inputs, and asserts
that the outputs match exactly.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.inference.contexts.attention_context.dsa_flashinfer_metadata import (
    FlashInferDSAMetadata,
)
from megatron.core.inference.contexts.mtp_metadata import MTPMetadata
from megatron.core.inference.text_generation_controllers.mtp_utils_pytorch import (
    mamba_state_selective_copy as mamba_state_selective_copy_pytorch,
)
from megatron.core.inference.text_generation_controllers.mtp_utils_pytorch import (
    prepare_next_forward_pass as prepare_next_forward_pass_pytorch,
)
from megatron.core.inference.text_generation_controllers.mtp_utils_pytorch import (
    rewind_kv_cache as rewind_kv_cache_cpu,
)
from megatron.core.inference.text_generation_controllers.mtp_utils_pytorch import (
    verify_speculative_tokens as verify_speculative_tokens_pytorch,
)
from megatron.core.inference.text_generation_controllers.mtp_utils_triton import (
    mamba_state_selective_copy,
    mtp_commit_step_metadata,
    mtp_draft_step_metadata,
    mtp_draft_tail,
    mtp_stage_fixed_inputs,
    prepare_next_forward_pass,
    rewind_kv_cache,
    verify_speculative_tokens,
)

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

DEVICE = "cuda"


def _clone_tensors(*tensors):
    """Return a tuple of cloned tensors (for running reference vs kernel on the same data)."""
    return tuple(t.clone() for t in tensors)


def rewind_kv_cache_pytorch(*args, **kwargs):
    """The CPU rewind (the reference) on CPU copies of device tensors, written back in place."""
    tensors = [arg for arg in args if isinstance(arg, torch.Tensor)]
    cpu_tensors = [t.cpu() for t in tensors]
    release, mask = rewind_kv_cache_cpu(*cpu_tensors, *args[len(tensors) :], **kwargs)
    for tensor, cpu_tensor in zip(tensors, cpu_tensors):
        tensor.copy_(cpu_tensor)
    return release.to(tensors[0].device), mask.to(tensors[0].device)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRewindKvCache:
    """Tests for the rewind_kv_cache Triton kernel."""

    @pytest.mark.parametrize("num_requests", [1, 4, 16])
    @pytest.mark.parametrize("num_speculative_tokens", [1, 2, 4])
    @pytest.mark.parametrize("block_size_tokens", [8, 16, 64])
    def test_basic(self, num_requests, num_speculative_tokens, block_size_tokens):
        N = num_requests
        max_blocks = 8

        accepted_counts = torch.randint(0, num_speculative_tokens + 1, (N,), device=DEVICE)
        prefill_status = torch.zeros(N, dtype=torch.int32, device=DEVICE)

        last_kv_block_offset = torch.randint(0, block_size_tokens, (N,), device=DEVICE)
        kv_length_offsets = torch.randint(
            block_size_tokens, block_size_tokens * 4, (N,), device=DEVICE
        )
        kv_block_counts = torch.randint(2, max_blocks, (N,), device=DEVICE)
        last_kv_block_id = torch.randint(0, 100, (N,), device=DEVICE)
        kv_block_ids = torch.randint(0, 100, (N, max_blocks), device=DEVICE)

        ref_offset, ref_kv_len, ref_block_counts, ref_last_block, ref_block_ids = _clone_tensors(
            last_kv_block_offset, kv_length_offsets, kv_block_counts, last_kv_block_id, kv_block_ids
        )
        tri_offset, tri_kv_len, tri_block_counts, tri_last_block, tri_block_ids = _clone_tensors(
            last_kv_block_offset, kv_length_offsets, kv_block_counts, last_kv_block_id, kv_block_ids
        )

        ref_release, ref_mask = rewind_kv_cache_pytorch(
            accepted_counts.clone(),
            prefill_status.clone(),
            ref_offset,
            ref_kv_len,
            ref_block_counts,
            ref_last_block,
            ref_block_ids,
            num_speculative_tokens,
            block_size_tokens,
        )

        tri_release, tri_mask = rewind_kv_cache(
            accepted_counts.clone(),
            prefill_status.clone(),
            tri_offset,
            tri_kv_len,
            tri_block_counts,
            tri_last_block,
            tri_block_ids,
            num_speculative_tokens,
            block_size_tokens,
        )

        torch.testing.assert_close(tri_offset, ref_offset)
        torch.testing.assert_close(tri_kv_len, ref_kv_len)
        torch.testing.assert_close(tri_block_counts, ref_block_counts)
        torch.testing.assert_close(tri_last_block, ref_last_block)
        torch.testing.assert_close(tri_block_ids, ref_block_ids)
        torch.testing.assert_close(tri_release, ref_release)
        torch.testing.assert_close(tri_mask, ref_mask)

    def test_prefill_requests_skip_rewind(self):
        N = 4
        num_spec = 3
        block_size = 16

        accepted_counts = torch.tensor([1, 0, 2, 0], device=DEVICE)
        prefill_status = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=DEVICE)
        last_kv_block_offset = torch.tensor([5, 10, 2, 7], device=DEVICE)
        kv_length_offsets = torch.tensor([100, 200, 300, 400], device=DEVICE)
        kv_block_counts = torch.tensor([3, 4, 2, 5], device=DEVICE)
        last_kv_block_id = torch.tensor([10, 20, 30, 40], device=DEVICE)
        kv_block_ids = torch.randint(0, 50, (N, 8), device=DEVICE)

        ref_offset, ref_kv_len, ref_block_counts, ref_last_block, ref_block_ids = _clone_tensors(
            last_kv_block_offset, kv_length_offsets, kv_block_counts, last_kv_block_id, kv_block_ids
        )
        tri_offset, tri_kv_len, tri_block_counts, tri_last_block, tri_block_ids = _clone_tensors(
            last_kv_block_offset, kv_length_offsets, kv_block_counts, last_kv_block_id, kv_block_ids
        )

        ref_release, ref_mask = rewind_kv_cache_pytorch(
            accepted_counts.clone(),
            prefill_status.clone(),
            ref_offset,
            ref_kv_len,
            ref_block_counts,
            ref_last_block,
            ref_block_ids,
            num_spec,
            block_size,
        )
        tri_release, tri_mask = rewind_kv_cache(
            accepted_counts.clone(),
            prefill_status.clone(),
            tri_offset,
            tri_kv_len,
            tri_block_counts,
            tri_last_block,
            tri_block_ids,
            num_spec,
            block_size,
        )

        # Prefill requests (indices 1, 3) should be unchanged.
        for idx in [1, 3]:
            assert ref_kv_len[idx] == kv_length_offsets[idx]
            assert ref_offset[idx] == last_kv_block_offset[idx]

        torch.testing.assert_close(tri_offset, ref_offset)
        torch.testing.assert_close(tri_kv_len, ref_kv_len)
        torch.testing.assert_close(tri_block_counts, ref_block_counts)
        torch.testing.assert_close(tri_last_block, ref_last_block)
        torch.testing.assert_close(tri_block_ids, ref_block_ids)
        torch.testing.assert_close(tri_mask, ref_mask)

    def test_block_boundary_crossing(self):
        """When offset - rewind < 0, a block boundary is crossed."""
        N = 2
        num_spec = 3
        block_size = 16

        accepted_counts = torch.tensor([0, 0], device=DEVICE)
        prefill_status = torch.zeros(N, dtype=torch.int32, device=DEVICE)
        last_kv_block_offset = torch.tensor([1, 10], device=DEVICE)
        kv_length_offsets = torch.tensor([100, 200], device=DEVICE)
        kv_block_counts = torch.tensor([3, 4], device=DEVICE)
        last_kv_block_id = torch.tensor([50, 60], device=DEVICE)
        kv_block_ids = torch.tensor(
            [[10, 20, 50, -1, -1, -1, -1, -1], [15, 25, 35, 60, -1, -1, -1, -1]], device=DEVICE
        )

        ref_offset, ref_kv_len, ref_block_counts, ref_last_block, ref_block_ids = _clone_tensors(
            last_kv_block_offset, kv_length_offsets, kv_block_counts, last_kv_block_id, kv_block_ids
        )
        tri_offset, tri_kv_len, tri_block_counts, tri_last_block, tri_block_ids = _clone_tensors(
            last_kv_block_offset, kv_length_offsets, kv_block_counts, last_kv_block_id, kv_block_ids
        )

        rewind_kv_cache_pytorch(
            accepted_counts.clone(),
            prefill_status.clone(),
            ref_offset,
            ref_kv_len,
            ref_block_counts,
            ref_last_block,
            ref_block_ids,
            num_spec,
            block_size,
        )
        rewind_kv_cache(
            accepted_counts.clone(),
            prefill_status.clone(),
            tri_offset,
            tri_kv_len,
            tri_block_counts,
            tri_last_block,
            tri_block_ids,
            num_spec,
            block_size,
        )

        # Request 0: offset 1 - 3 = -2 → crosses boundary.
        assert ref_block_counts[0] == 2
        assert tri_block_counts[0] == 2
        assert ref_last_block[0] == 20  # previous block
        assert tri_last_block[0] == 20

        # Request 1: offset 10 - 3 = 7 → no crossing.
        assert ref_block_counts[1] == 4
        assert tri_block_counts[1] == 4

        torch.testing.assert_close(tri_offset, ref_offset)
        torch.testing.assert_close(tri_kv_len, ref_kv_len)
        torch.testing.assert_close(tri_block_ids, ref_block_ids)

    def test_padding_programs(self):
        """Padding slots (pid >= num_active_requests) must produce safe no-ops."""
        N = 8  # grid size
        active = 3
        num_spec = 2
        block_size = 16

        accepted_counts = torch.randint(0, num_spec + 1, (N,), device=DEVICE)
        prefill_status = torch.zeros(N, dtype=torch.int32, device=DEVICE)
        last_kv_block_offset = torch.randint(0, block_size, (N,), device=DEVICE)
        kv_length_offsets = torch.randint(block_size, block_size * 4, (N,), device=DEVICE)
        kv_block_counts = torch.randint(2, 6, (N,), device=DEVICE)
        last_kv_block_id = torch.randint(0, 100, (N,), device=DEVICE)
        kv_block_ids = torch.randint(0, 100, (N, 8), device=DEVICE)

        ref_offset, ref_kv_len, ref_block_counts, ref_last_block, ref_block_ids = _clone_tensors(
            last_kv_block_offset, kv_length_offsets, kv_block_counts, last_kv_block_id, kv_block_ids
        )
        tri_offset, tri_kv_len, tri_block_counts, tri_last_block, tri_block_ids = _clone_tensors(
            last_kv_block_offset, kv_length_offsets, kv_block_counts, last_kv_block_id, kv_block_ids
        )

        rewind_kv_cache_pytorch(
            accepted_counts.clone(),
            prefill_status.clone(),
            ref_offset,
            ref_kv_len,
            ref_block_counts,
            ref_last_block,
            ref_block_ids,
            num_spec,
            block_size,
            num_active_requests=active,
        )
        tri_release, tri_mask = rewind_kv_cache(
            accepted_counts.clone(),
            prefill_status.clone(),
            tri_offset,
            tri_kv_len,
            tri_block_counts,
            tri_last_block,
            tri_block_ids,
            num_spec,
            block_size,
            num_active_requests=active,
        )

        # Active slots should match.
        torch.testing.assert_close(tri_offset[:active], ref_offset[:active])
        torch.testing.assert_close(tri_kv_len[:active], ref_kv_len[:active])
        torch.testing.assert_close(tri_block_counts[:active], ref_block_counts[:active])
        torch.testing.assert_close(tri_last_block[:active], ref_last_block[:active])
        torch.testing.assert_close(tri_block_ids[:active], ref_block_ids[:active])

        # Padding slots: release=0, mask=False.
        assert (tri_release[active:] == 0).all()
        assert (~tri_mask[active:]).all()

    @pytest.mark.parametrize("keep_extra_blocks", [False, True])
    def test_cpu_bookkeeping_matches_per_row_rule(self, keep_extra_blocks):
        """The CPU rewind (the context's int32 bookkeeping) against the per-row rule, over
        block-boundary crossings, prefill rows, and padding rows past the active count."""
        g = torch.Generator().manual_seed(0)
        n, active, k, bs, cols = 64, 57, 2, 8, 24

        def i32(t):
            return t.to(torch.int32)

        accepted = i32(torch.randint(0, k + 1, (n,), generator=g))
        prefill = i32(torch.rand(n, generator=g) < 0.1)
        kv_len = torch.randint(k + 1, (cols - 2) * bs, (n,), generator=g)
        state = [
            i32(torch.randint(0, 3, (n,), generator=g)),  # offset: crossings when < k
            i32(kv_len),
            i32(kv_len // bs + 1),
            i32(torch.randint(0, 1000, (n,), generator=g)),
            i32(torch.randint(0, 1000, (n, cols), generator=g)),
        ]
        expected = [t.clone() for t in state]
        exp_release = torch.zeros(n, dtype=torch.int32)
        exp_mask = torch.zeros(n, dtype=torch.bool)
        e_off, e_len, e_cnt, e_last, e_ids = expected
        for i in range(active):
            rewind = 0 if prefill[i] == 1 else k - int(accepted[i])
            crossed = int(e_off[i]) - rewind < 0
            exp_release[i] = e_last[i]
            e_off[i] = (int(e_off[i]) - rewind) % bs
            e_len[i] -= rewind
            if keep_extra_blocks:
                if prefill[i] != 1:
                    e_last[i] = e_ids[i, (int(e_len[i]) + k) // bs]
            elif crossed:
                e_cnt[i] -= 1
                e_last[i] = e_ids[i, max(int(e_cnt[i]) - 1, 0)]
                e_ids[i, int(e_cnt[i])] = -1
                exp_mask[i] = True

        with torch.inference_mode():
            release, mask = rewind_kv_cache_cpu(
                accepted, prefill, *state, k, bs, active, keep_extra_blocks=keep_extra_blocks
            )
        assert torch.equal(release, exp_release) and torch.equal(mask, exp_mask)
        for actual, ref in zip(state, expected):
            assert torch.equal(actual, ref)
        assert bool(exp_mask.any()) != keep_extra_blocks

    def test_empty(self):
        N = 0
        blocks_to_release, remove_mask = rewind_kv_cache(
            torch.empty(0, device=DEVICE, dtype=torch.int64),
            torch.empty(0, device=DEVICE, dtype=torch.int32),
            torch.empty(0, device=DEVICE, dtype=torch.int64),
            torch.empty(0, device=DEVICE, dtype=torch.int64),
            torch.empty(0, device=DEVICE, dtype=torch.int64),
            torch.empty(0, device=DEVICE, dtype=torch.int64),
            torch.empty(0, 8, device=DEVICE, dtype=torch.int64),
            num_speculative_tokens=2,
            block_size_tokens=16,
        )
        assert blocks_to_release.shape[0] == 0
        assert remove_mask.shape[0] == 0


class TestVerifySpeculativeTokens:
    """Tests for the verify_speculative_tokens Triton kernel."""

    def _make_scenario(self, num_decode, num_prefill, num_spec, *, match_pattern=None):
        """Build input/output token tensors for testing.

        Args:
            match_pattern: list of ints per decode request indicating how many
                speculative tokens should match (0 means only base accepted).
                If None, generates random matches.
        """
        stride = num_spec + 1
        decode_len = num_decode * stride
        total_len = decode_len + num_prefill

        input_tokens = torch.randint(1, 1000, (total_len,), device=DEVICE)
        output_tokens = torch.randint(1, 1000, (total_len,), device=DEVICE)

        if match_pattern is not None:
            assert len(match_pattern) == num_decode
            for req_idx, num_match in enumerate(match_pattern):
                base = req_idx * stride
                for s in range(num_match):
                    output_tokens[base + s] = input_tokens[base + s + 1]

        return input_tokens, output_tokens

    @pytest.mark.parametrize(
        "num_decode,num_prefill,num_spec", [(1, 0, 2), (3, 0, 2), (3, 2, 2), (0, 3, 2), (5, 3, 4)]
    )
    def test_basic(self, num_decode, num_prefill, num_spec):
        input_tokens, output_tokens = self._make_scenario(num_decode, num_prefill, num_spec)

        ref_last, ref_mask, ref_input = verify_speculative_tokens_pytorch(
            input_tokens.clone(), output_tokens.clone(), num_decode, num_prefill, num_spec
        )
        tri_last, tri_mask, tri_input = verify_speculative_tokens(
            input_tokens.clone(), output_tokens.clone(), num_decode, num_prefill, num_spec
        )

        torch.testing.assert_close(tri_mask, ref_mask)
        torch.testing.assert_close(tri_last, ref_last)

    def test_all_accepted(self):
        """All speculative tokens match → all accepted."""
        num_decode, num_prefill, num_spec = 3, 0, 3
        input_tokens, output_tokens = self._make_scenario(
            num_decode, num_prefill, num_spec, match_pattern=[3, 3, 3]
        )

        ref_last, ref_mask, _ = verify_speculative_tokens_pytorch(
            input_tokens.clone(), output_tokens.clone(), num_decode, num_prefill, num_spec
        )
        tri_last, tri_mask, _ = verify_speculative_tokens(
            input_tokens.clone(), output_tokens.clone(), num_decode, num_prefill, num_spec
        )

        assert ref_mask.all()
        torch.testing.assert_close(tri_mask, ref_mask)
        torch.testing.assert_close(tri_last, ref_last)

    def test_none_accepted(self):
        """No speculative tokens match → only base tokens accepted."""
        num_decode, num_prefill, num_spec = 3, 0, 3
        input_tokens, output_tokens = self._make_scenario(
            num_decode, num_prefill, num_spec, match_pattern=[0, 0, 0]
        )

        ref_last, ref_mask, _ = verify_speculative_tokens_pytorch(
            input_tokens.clone(), output_tokens.clone(), num_decode, num_prefill, num_spec
        )
        tri_last, tri_mask, _ = verify_speculative_tokens(
            input_tokens.clone(), output_tokens.clone(), num_decode, num_prefill, num_spec
        )

        stride = num_spec + 1
        for req in range(num_decode):
            base = req * stride
            assert ref_mask[base].item() is True
            assert not ref_mask[base + 1 : base + stride].any()

        torch.testing.assert_close(tri_mask, ref_mask)
        torch.testing.assert_close(tri_last, ref_last)

    def test_mixed_match_pattern(self):
        """Different acceptance counts per request."""
        num_decode, num_prefill, num_spec = 3, 1, 3
        input_tokens, output_tokens = self._make_scenario(
            num_decode, num_prefill, num_spec, match_pattern=[1, 3, 0]
        )

        ref_last, ref_mask, _ = verify_speculative_tokens_pytorch(
            input_tokens.clone(), output_tokens.clone(), num_decode, num_prefill, num_spec
        )
        tri_last, tri_mask, _ = verify_speculative_tokens(
            input_tokens.clone(), output_tokens.clone(), num_decode, num_prefill, num_spec
        )

        torch.testing.assert_close(tri_mask, ref_mask)
        torch.testing.assert_close(tri_last, ref_last)

    def test_2d_input(self):
        """Input tokens with shape [1, total_len] should be squeezed."""
        num_decode, num_prefill, num_spec = 2, 1, 2
        input_tokens, output_tokens = self._make_scenario(num_decode, num_prefill, num_spec)
        input_2d = input_tokens.unsqueeze(0)

        ref_last, ref_mask, _ = verify_speculative_tokens_pytorch(
            input_2d.clone(), output_tokens.clone(), num_decode, num_prefill, num_spec
        )
        tri_last, tri_mask, _ = verify_speculative_tokens(
            input_2d.clone(), output_tokens.clone(), num_decode, num_prefill, num_spec
        )

        torch.testing.assert_close(tri_mask, ref_mask)
        torch.testing.assert_close(tri_last, ref_last)


class TestPrepareNextForwardPass:
    """Tests for the prepare_next_forward_pass Triton kernel."""

    def _setup(self, num_decode, num_prefill, num_spec):
        stride = num_spec + 1
        active = num_decode + num_prefill
        decode_len = num_decode * stride
        total_len = decode_len + num_prefill

        output_tokens = torch.randint(1, 1000, (total_len,), device=DEVICE, dtype=torch.int64)
        required_logit_indices = torch.arange(total_len, device=DEVICE, dtype=torch.int64)
        input_tokens = torch.randint(1, 1000, (total_len,), device=DEVICE, dtype=torch.int64)

        accepted_mask = torch.zeros(total_len, device=DEVICE, dtype=torch.bool)
        last_one_indices = torch.empty(active, device=DEVICE, dtype=torch.int64)

        for req in range(num_decode):
            base = req * stride
            num_match = torch.randint(0, num_spec + 1, (1,)).item()
            for j in range(stride):
                if j <= num_match:
                    accepted_mask[base + j] = True
            last_one_indices[req] = base + num_match

        for p in range(num_prefill):
            idx = decode_len + p
            accepted_mask[idx] = True
            last_one_indices[num_decode + p] = idx

        return output_tokens, required_logit_indices, input_tokens, accepted_mask, last_one_indices

    @pytest.mark.parametrize(
        "num_decode,num_prefill,num_spec",
        [(1, 0, 2), (3, 0, 2), (3, 2, 2), (2, 2, 3), (0, 3, 2), (5, 3, 4)],
    )
    def test_basic(self, num_decode, num_prefill, num_spec):
        output_tokens, required_logit_indices, input_tokens, accepted_mask, last_one_indices = (
            self._setup(num_decode, num_prefill, num_spec)
        )

        active = num_decode + num_prefill

        ref_sampled = torch.zeros(active, device=DEVICE, dtype=torch.int64)
        ref_last_seq = torch.zeros(active, device=DEVICE, dtype=torch.int64)
        ref_accepted = torch.full((active, num_spec), 999, device=DEVICE, dtype=torch.int64)
        ref_counts = torch.full((active,), 999, device=DEVICE, dtype=torch.int64)

        tri_sampled = torch.zeros(active, device=DEVICE, dtype=torch.int64)
        tri_last_seq = torch.zeros(active, device=DEVICE, dtype=torch.int64)
        tri_accepted = torch.full((active, num_spec), 999, device=DEVICE, dtype=torch.int64)
        tri_counts = torch.full((active,), 999, device=DEVICE, dtype=torch.int64)

        prepare_next_forward_pass_pytorch(
            num_decode,
            output_tokens,
            required_logit_indices,
            last_one_indices,
            accepted_mask,
            input_tokens,
            ref_sampled,
            ref_last_seq,
            ref_accepted,
            ref_counts,
            num_spec,
        )

        prepare_next_forward_pass(
            num_decode,
            output_tokens,
            required_logit_indices,
            last_one_indices,
            accepted_mask,
            input_tokens,
            tri_sampled,
            tri_last_seq,
            tri_accepted,
            tri_counts,
            num_spec,
        )

        torch.testing.assert_close(tri_sampled, ref_sampled)
        torch.testing.assert_close(tri_last_seq, ref_last_seq)
        torch.testing.assert_close(tri_accepted, ref_accepted)
        torch.testing.assert_close(tri_counts, ref_counts)
        if num_prefill > 0:
            assert (tri_accepted[num_decode:] == -1).all()
            assert (tri_counts[num_decode:] == 0).all()

    def test_mixed_async_prefill_row_clears_false_termination_match(self):
        """A prefill row cannot inherit a stale accepted termination token."""
        termination_id = 91
        accepted_tokens = torch.tensor([[7, -1], [termination_id, 92]], device=DEVICE)
        accepted_counts = torch.tensor([1, 2], device=DEVICE)

        def prefill_has_valid_termination_match() -> bool:
            valid_count = int(accepted_counts[1].item())
            valid_tokens = accepted_tokens[1, :valid_count]
            return bool((valid_tokens == termination_id).any().item())

        assert accepted_tokens[1].tolist() == [91, 92]
        assert accepted_counts[1].item() == 2
        assert prefill_has_valid_termination_match()

        prepare_next_forward_pass_pytorch(
            num_decode_requests=1,
            output_tokens=torch.tensor([0, 40, 0, 41], device=DEVICE),
            required_logit_indices=torch.arange(4, device=DEVICE),
            last_one_indices=torch.tensor([1, 3], device=DEVICE),
            accepted_tokens_mask=torch.tensor([True, True, False, True], device=DEVICE),
            input_tokens=torch.tensor([0, 7, 0, 0], device=DEVICE),
            sampled_tokens_buf=torch.zeros(2, dtype=torch.long, device=DEVICE),
            last_accepted_seq_buf=torch.zeros(2, dtype=torch.long, device=DEVICE),
            accepted_tokens_per_request=accepted_tokens,
            accepted_token_counts=accepted_counts,
            num_speculative_tokens=2,
        )

        assert accepted_tokens.tolist() == [[7, -1], [-1, -1]]
        assert accepted_counts.tolist() == [1, 0]
        assert not prefill_has_valid_termination_match()

    def test_empty(self):
        """Zero active requests should be a no-op."""
        last_one_indices = torch.empty(0, device=DEVICE, dtype=torch.int64)
        prepare_next_forward_pass(
            num_decode_requests=0,
            output_tokens=torch.empty(0, device=DEVICE, dtype=torch.int64),
            required_logit_indices=torch.empty(0, device=DEVICE, dtype=torch.int64),
            last_one_indices=last_one_indices,
            accepted_tokens_mask=torch.empty(0, device=DEVICE, dtype=torch.bool),
            input_tokens=torch.empty(0, device=DEVICE, dtype=torch.int64),
            sampled_tokens_buf=torch.empty(0, device=DEVICE, dtype=torch.int64),
            last_accepted_seq_buf=torch.empty(0, device=DEVICE, dtype=torch.int64),
            accepted_tokens_per_request=torch.empty(0, 2, device=DEVICE, dtype=torch.int64),
            accepted_token_counts=torch.empty(0, device=DEVICE, dtype=torch.int64),
            num_speculative_tokens=2,
        )


class TestMambaStateSelectiveCopy:
    """Tests for the mamba_state_selective_copy Triton kernel."""

    @pytest.mark.parametrize("num_requests", [1, 4, 8])
    @pytest.mark.parametrize("num_layers", [1, 3])
    def test_basic(self, num_requests, num_layers):
        N = num_requests
        M = N  # 1:1 request-to-slot mapping for simplicity
        S = 4  # speculative tokens + 1
        state_shape = (16, 32)  # arbitrary state dimensions

        intermediate = torch.randn(num_layers, M, S, *state_shape, device=DEVICE)
        current_ref = torch.randn(num_layers, M, *state_shape, device=DEVICE)
        current_tri = current_ref.clone()

        prefill_status = torch.zeros(N, dtype=torch.int32, device=DEVICE)
        state_idx = torch.arange(N, device=DEVICE, dtype=torch.int64)
        accepted_counts = torch.randint(0, S, (N,), device=DEVICE, dtype=torch.int64)

        mamba_state_selective_copy_pytorch(
            intermediate, current_ref, prefill_status, state_idx, accepted_counts, num_layers
        )
        mamba_state_selective_copy(
            intermediate, current_tri, prefill_status, state_idx, accepted_counts, num_layers
        )

        torch.testing.assert_close(current_tri, current_ref)

    def test_prefill_skipped(self):
        N = 4
        num_layers = 2
        M = N
        S = 3
        state_shape = (8,)

        intermediate = torch.randn(num_layers, M, S, *state_shape, device=DEVICE)
        current_ref = torch.randn(num_layers, M, *state_shape, device=DEVICE)
        current_tri = current_ref.clone()
        current_orig = current_ref.clone()

        prefill_status = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=DEVICE)
        state_idx = torch.arange(N, device=DEVICE, dtype=torch.int64)
        accepted_counts = torch.tensor([1, 0, 2, 0], device=DEVICE, dtype=torch.int64)

        mamba_state_selective_copy_pytorch(
            intermediate, current_ref, prefill_status, state_idx, accepted_counts, num_layers
        )
        mamba_state_selective_copy(
            intermediate, current_tri, prefill_status, state_idx, accepted_counts, num_layers
        )

        # Prefill slots should be unchanged from original.
        for layer in range(num_layers):
            for slot in [1, 3]:
                torch.testing.assert_close(current_ref[layer, slot], current_orig[layer, slot])
                torch.testing.assert_close(current_tri[layer, slot], current_orig[layer, slot])

        torch.testing.assert_close(current_tri, current_ref)

    def test_noncontiguous_state_idx(self):
        """state_idx does not have to be a simple arange."""
        N = 3
        num_layers = 2
        M = 6  # more slots than requests
        S = 3
        state_shape = (8, 4)

        intermediate = torch.randn(num_layers, M, S, *state_shape, device=DEVICE)
        current_ref = torch.randn(num_layers, M, *state_shape, device=DEVICE)
        current_tri = current_ref.clone()

        prefill_status = torch.zeros(N, dtype=torch.int32, device=DEVICE)
        state_idx = torch.tensor([1, 4, 0], device=DEVICE, dtype=torch.int64)
        accepted_counts = torch.tensor([2, 0, 1], device=DEVICE, dtype=torch.int64)

        mamba_state_selective_copy_pytorch(
            intermediate, current_ref, prefill_status, state_idx, accepted_counts, num_layers
        )
        mamba_state_selective_copy(
            intermediate, current_tri, prefill_status, state_idx, accepted_counts, num_layers
        )

        torch.testing.assert_close(current_tri, current_ref)

    def test_empty(self):
        """Zero requests should be a no-op."""
        num_layers = 2
        state_shape = (8,)
        intermediate = torch.randn(num_layers, 4, 3, *state_shape, device=DEVICE)
        current = torch.randn(num_layers, 4, *state_shape, device=DEVICE)
        current_before = current.clone()

        mamba_state_selective_copy(
            intermediate,
            current,
            torch.empty(0, dtype=torch.int32, device=DEVICE),
            torch.empty(0, dtype=torch.int64, device=DEVICE),
            torch.empty(0, dtype=torch.int64, device=DEVICE),
            num_layers,
        )

        torch.testing.assert_close(current, current_before)


class TestMtpDraftStepMetadata:
    """Tests for the per-depth MTP draft metadata Triton kernel.

    The reference is the eager path the kernel replaces: `stage_decode_lengths` +
    `write_token_maps` + `write_mha_metadata`. Both write into sentinel-filled buffers, so a
    write the reference does not make (or a missed one) shows up as a mismatch.
    """

    MAX_REQUESTS = 64
    DUMMY_BLOCK = 999
    SENTINEL = -7

    def _make_metadata(self, block_size_tokens, num_cols, max_requests=MAX_REQUESTS):
        meta = MTPMetadata(
            enabled=True,
            max_requests=max_requests,
            max_kv_block_count=num_cols,
            block_size_tokens=block_size_tokens,
            dummy_block_idx=self.DUMMY_BLOCK,
            block_table_dtype=torch.int32,
            hidden_size=8,
            hidden_dtype=torch.bfloat16,
        )
        meta.allocate(device=DEVICE)
        return meta

    def _make_gpu_view(self, num_cols, max_requests=MAX_REQUESTS):
        r, s = max_requests, self.SENTINEL

        def full(n, dtype):
            return torch.full((n,), s, dtype=dtype, device=DEVICE)

        return SimpleNamespace(
            token_to_block_idx=full(r, torch.int64),
            token_to_local_position_within_kv_block=full(r, torch.int32),
            token_to_request_idx=full(r, torch.int32),
            token_to_position_in_request=full(r, torch.int32),
            token_to_pos_ids=full(r, torch.int64),
            mha_query_lengths=full(r, torch.int32),
            mha_cu_query_seq_lengths=full(r + 1, torch.int32),
            mha_kv_seq_lengths=full(r, torch.int32),
            mha_cu_kv_seq_lengths=full(r + 1, torch.int32),
            mha_block_table=torch.full((r, num_cols), s, dtype=torch.int32, device=DEVICE),
        )

    @staticmethod
    def _reference_step(meta, gpu_view):
        n = meta.active_request_count
        query_lengths, kv_lengths = meta.stage_decode_lengths()
        meta.write_token_maps(
            gpu_view=gpu_view,
            rows=meta.row_ids[:n],
            positions=meta.active_offsets,
            block_table=meta.active_block_table,
            padded_token_count=meta.padded_count,
        )
        meta.write_mha_metadata(
            gpu_view=gpu_view,
            query_lengths=query_lengths,
            kv_lengths=kv_lengths,
            block_table=meta.active_block_table,
            padded_request_count=meta.padded_count,
        )

    @staticmethod
    def _kernel_step(meta, gpu_view, count_on_gpu=False):
        # With the count on the GPU, the host count is a placeholder the kernel must ignore.
        mtp_draft_step_metadata(
            gpu_view=gpu_view,
            offsets=meta.offsets,
            block_table=meta.block_table,
            staged_query_lengths=meta.query_lengths,
            staged_kv_lengths=meta.kv_lengths,
            active_request_count=meta.padded_count if count_on_gpu else meta.active_request_count,
            padded_count=meta.padded_count,
            block_size_tokens=meta.block_size_tokens,
            dummy_block_idx=meta.dummy_block_idx,
            active_count_gpu=(
                torch.tensor([meta.active_request_count], dtype=torch.int64, device=DEVICE)
                if count_on_gpu
                else None
            ),
        )

    def _assert_equal(self, ref_meta, ref_view, tri_meta, tri_view):
        for name, ref in vars(ref_view).items():
            assert torch.equal(getattr(tri_view, name), ref), name
        n = ref_meta.active_request_count
        assert torch.equal(tri_meta.query_lengths[:n], ref_meta.query_lengths[:n])
        assert torch.equal(tri_meta.kv_lengths[:n], ref_meta.kv_lengths[:n])

    def _run_draft_loop(
        self,
        active_request_count,
        padded_count,
        block_size_tokens,
        num_cols,
        start_positions,
        num_depths,
        max_requests=MAX_REQUESTS,
    ):
        block_table_src = torch.randint(
            0, 500, (max_requests, num_cols), dtype=torch.int32, device=DEVICE
        )
        ref_meta = self._make_metadata(block_size_tokens, num_cols, max_requests)
        tri_meta = self._make_metadata(block_size_tokens, num_cols, max_requests)
        gpu_meta = self._make_metadata(block_size_tokens, num_cols, max_requests)
        ref_view = self._make_gpu_view(num_cols, max_requests)
        tri_view = self._make_gpu_view(num_cols, max_requests)
        gpu_view = self._make_gpu_view(num_cols, max_requests)
        for meta in (ref_meta, tri_meta, gpu_meta):
            meta.begin_decode(
                active_request_count=active_request_count,
                padded_count=padded_count,
                start_positions=start_positions,
                block_table_src=block_table_src,
                graphed=True,
            )
        for _ in range(num_depths):
            self._reference_step(ref_meta, ref_view)
            self._kernel_step(tri_meta, tri_view)
            self._kernel_step(gpu_meta, gpu_view, count_on_gpu=True)
            self._assert_equal(ref_meta, ref_view, tri_meta, tri_view)
            self._assert_equal(ref_meta, ref_view, gpu_meta, gpu_view)
            for meta in (ref_meta, tri_meta, gpu_meta):
                meta.advance_decode_step()

    @pytest.mark.parametrize(
        "active_request_count, padded_count", [(1, 1), (5, 8), (8, 8), (13, 16), (64, 64)]
    )
    @pytest.mark.parametrize("block_size_tokens", [16, 64])
    @pytest.mark.parametrize("num_cols", [4, 33, 130])
    def test_matches_reference(
        self, active_request_count, padded_count, block_size_tokens, num_cols
    ):
        torch.manual_seed(active_request_count * 1000 + num_cols)
        max_position = block_size_tokens * num_cols - 13
        start_positions = torch.randint(
            0, max_position, (self.MAX_REQUESTS,), dtype=torch.int32, device=DEVICE
        )
        self._run_draft_loop(
            active_request_count,
            padded_count,
            block_size_tokens,
            num_cols,
            start_positions,
            num_depths=12,
        )

    @pytest.mark.parametrize(
        "active_request_count, padded_count, num_cols",
        [
            # Many row tiles, a partial last column tile, and a scan over several chunks.
            (3001, 3072, 130),
            # Padding fills whole row tiles and a whole scan chunk.
            (1000, 2048, 33),
            # Two column tiles, padded count not a power of two.
            (37, 40, 256),
            # Widest row tiles; the scan carries its total across eight chunks.
            (8192, 8192, 8),
        ],
    )
    def test_matches_reference_large(self, active_request_count, padded_count, num_cols):
        # Shapes the kernel splits across several programs (row and column tiles) and scans in
        # several steps; the reference is shape-agnostic.
        block_size_tokens = 16
        torch.manual_seed(padded_count + num_cols)
        start_positions = torch.randint(
            0, block_size_tokens * num_cols - 4, (padded_count,), dtype=torch.int32, device=DEVICE
        )
        self._run_draft_loop(
            active_request_count,
            padded_count,
            block_size_tokens,
            num_cols,
            start_positions,
            num_depths=3,
            max_requests=padded_count,
        )

    def test_block_boundary_crossing(self):
        # Each request's 12 depths straddle a block boundary at a different depth.
        block_size_tokens = 16
        start_positions = torch.tensor(
            [15 - i for i in range(12)] + [0] * (self.MAX_REQUESTS - 12),
            dtype=torch.int32,
            device=DEVICE,
        )
        self._run_draft_loop(12, 16, block_size_tokens, 8, start_positions, num_depths=12)

    def test_all_padding(self):
        # No request drafts, but the forward still launches over padded slots.
        ref_meta = self._make_metadata(16, 8)
        tri_meta = self._make_metadata(16, 8)
        ref_view = self._make_gpu_view(8)
        tri_view = self._make_gpu_view(8)
        for meta in (ref_meta, tri_meta):
            meta._enter_decode(active_request_count=0, padded_count=16, graphed=True)
        self._reference_step(ref_meta, ref_view)
        self._kernel_step(tri_meta, tri_view)
        self._assert_equal(ref_meta, ref_view, tri_meta, tri_view)

    def test_capture_staging(self):
        # `begin_decode_for_capture` treats every padded slot as active at the dummy block.
        ref_meta = self._make_metadata(16, 8)
        tri_meta = self._make_metadata(16, 8)
        ref_view = self._make_gpu_view(8)
        tri_view = self._make_gpu_view(8)
        for meta in (ref_meta, tri_meta):
            meta.begin_decode_for_capture(padded_count=16)
        self._reference_step(ref_meta, ref_view)
        self._kernel_step(tri_meta, tri_view)
        self._assert_equal(ref_meta, ref_view, tri_meta, tri_view)

    def test_dispatcher_uses_kernel(self):
        # `MTPMetadata.write_draft_step_metadata` must produce the reference result.
        ref_meta = self._make_metadata(16, 8)
        tri_meta = self._make_metadata(16, 8)
        ref_view = self._make_gpu_view(8)
        tri_view = self._make_gpu_view(8)
        start_positions = torch.arange(3, 3 + self.MAX_REQUESTS, dtype=torch.int32, device=DEVICE)
        block_table_src = torch.randint(
            0, 500, (self.MAX_REQUESTS, 8), dtype=torch.int32, device=DEVICE
        )
        for meta in (ref_meta, tri_meta):
            meta.begin_decode(
                active_request_count=6,
                padded_count=8,
                start_positions=start_positions,
                block_table_src=block_table_src,
                graphed=False,
            )
        self._reference_step(ref_meta, ref_view)
        kv_lengths = tri_meta.write_draft_step_metadata(tri_view)
        self._assert_equal(ref_meta, ref_view, tri_meta, tri_view)
        assert torch.equal(kv_lengths, ref_meta.kv_lengths[:6])

    def test_padding_count_zero_is_noop(self):
        tri_view = self._make_gpu_view(8)
        before = {k: v.clone() for k, v in vars(tri_view).items()}
        tri_meta = self._make_metadata(16, 8)
        tri_meta.begin_decode_for_capture(padded_count=0)
        self._kernel_step(tri_meta, tri_view)
        for name, ref in before.items():
            assert torch.equal(getattr(tri_view, name), ref), name


class TestMtpCommitStepMetadata:
    """Tests for the metadata Triton kernel of the fixed-shape fused commit + draft-0 forward.

    The reference spells out the fixed-slot layout directly: request r owns rows
    r*S .. r*S+S-1 (S = num_speculative_tokens + 1), slot j writes position base_r - 1 - a_r + j
    when j <= a_r (the accepted drafts' commit rows, then the draft-0 row at base_r - 1; else
    the dummy block), and each real request attends with S query rows over start_r + S keys.
    Padding rows and unused (-1) block-table entries read the dummy block.
    """

    MAX_REQUESTS = 64
    DUMMY_BLOCK = 999
    SENTINEL = -7

    def _make_gpu_view(self, num_tokens, num_cols):
        r, s = self.MAX_REQUESTS, self.SENTINEL

        def full(n, dtype):
            return torch.full((n,), s, dtype=dtype, device=DEVICE)

        return SimpleNamespace(
            token_to_block_idx=full(num_tokens, torch.int64),
            token_to_local_position_within_kv_block=full(num_tokens, torch.int32),
            token_to_request_idx=full(num_tokens, torch.int32),
            token_to_position_in_request=full(num_tokens, torch.int32),
            token_to_pos_ids=full(num_tokens, torch.int64),
            mha_query_lengths=full(r, torch.int32),
            mha_cu_query_seq_lengths=full(r + 1, torch.int32),
            mha_kv_seq_lengths=full(r, torch.int32),
            mha_cu_kv_seq_lengths=full(r + 1, torch.int32),
            mha_block_table=torch.full((r, num_cols), s, dtype=torch.int32, device=DEVICE),
        )

    def _reference(self, view, accepted, base, block_table, n, padded, slots, block_size):
        dummy = self.DUMMY_BLOCK
        accepted = accepted.long().cpu()
        base = base.long().cpu()
        bt = block_table.long().cpu()
        cu_q = cu_kv = 0
        view.mha_cu_query_seq_lengths[0] = 0
        view.mha_cu_kv_seq_lengths[0] = 0
        for r in range(padded):
            real = r < n
            start = int(base[r] - 1 - accepted[r]) if real else 0
            for j in range(slots):
                t = r * slots + j
                pos = start + j
                writes = real and j <= int(accepted[r])
                view.token_to_block_idx[t] = int(bt[r, pos // block_size]) if writes else dummy
                view.token_to_local_position_within_kv_block[t] = pos % block_size if writes else 0
                view.token_to_request_idx[t] = r
                view.token_to_position_in_request[t] = pos if real else 0
                view.token_to_pos_ids[t] = pos if real else 0
            q_len = slots if real else 0
            kv_len = start + slots if real else 0
            cu_q += q_len
            cu_kv += kv_len
            view.mha_query_lengths[r] = q_len
            view.mha_kv_seq_lengths[r] = kv_len
            view.mha_cu_query_seq_lengths[r + 1] = cu_q
            view.mha_cu_kv_seq_lengths[r + 1] = cu_kv
            row = block_table[r].to(torch.int32)
            view.mha_block_table[r] = torch.where(row >= 0, row, dummy) if real else dummy

    def _check(self, n, padded, slots, block_size, num_cols, accepted, base, seed=0):
        torch.manual_seed(seed)
        block_table = torch.randint(
            0, 500, (self.MAX_REQUESTS, num_cols), dtype=torch.int32, device=DEVICE
        )
        num_tokens = self.MAX_REQUESTS * slots
        ref_view = self._make_gpu_view(num_tokens, num_cols)
        tri_view = self._make_gpu_view(num_tokens, num_cols)
        self._reference(ref_view, accepted, base, block_table, n, padded, slots, block_size)
        # The host count, and the count read on the GPU (the host's then a placeholder).
        gpu_view = self._make_gpu_view(num_tokens, num_cols)
        for view, count_on_gpu in ((tri_view, False), (gpu_view, True)):
            mtp_commit_step_metadata(
                gpu_view=view,
                accepted_counts=accepted,
                base_positions=base,
                block_table=block_table,
                active_request_count=padded if count_on_gpu else n,
                padded_count=padded,
                num_slots=slots,
                block_size_tokens=block_size,
                dummy_block_idx=self.DUMMY_BLOCK,
                active_count_gpu=(
                    torch.tensor([n], dtype=torch.int64, device=DEVICE) if count_on_gpu else None
                ),
            )
            for name, ref in vars(ref_view).items():
                assert torch.equal(getattr(view, name), ref), (name, count_on_gpu)

    @pytest.mark.parametrize(
        "active_request_count, padded_count", [(1, 1), (5, 8), (8, 8), (13, 16), (64, 64)]
    )
    @pytest.mark.parametrize("num_slots", [1, 2, 3, 12])
    @pytest.mark.parametrize("block_size_tokens", [16, 64])
    def test_matches_reference(
        self, active_request_count, padded_count, num_slots, block_size_tokens
    ):
        num_cols = 33
        torch.manual_seed(active_request_count * 100 + num_slots)
        # At most S - 1 = num_speculative_tokens accepted drafts.
        accepted = torch.randint(
            0, num_slots, (self.MAX_REQUESTS,), dtype=torch.int64, device=DEVICE
        )
        # base - 1 - accepted >= 0, and base + num_slots stays inside the block table.
        base = torch.randint(
            num_slots + 1,
            block_size_tokens * num_cols - num_slots,
            (self.MAX_REQUESTS,),
            dtype=torch.int64,
            device=DEVICE,
        )
        self._check(
            active_request_count,
            padded_count,
            num_slots,
            block_size_tokens,
            num_cols,
            accepted,
            base,
        )

    def test_block_boundary_crossing(self):
        # Refreshed runs that straddle a block boundary at every offset.
        slots, block_size = 12, 16
        accepted = torch.full((self.MAX_REQUESTS,), slots - 1, dtype=torch.int64, device=DEVICE)
        base = torch.arange(20, 20 + self.MAX_REQUESTS, dtype=torch.int64, device=DEVICE)
        self._check(16, 16, slots, block_size, 8, accepted, base)

    def test_capture_inputs(self):
        # Capture / EP-dummy staging: nothing accepted, base position 1, all rows active.
        accepted = torch.zeros(self.MAX_REQUESTS, dtype=torch.int64, device=DEVICE)
        base = torch.ones(self.MAX_REQUESTS, dtype=torch.int64, device=DEVICE)
        self._check(16, 16, 12, 16, 8, accepted, base)

    @staticmethod
    def _reference_vectorized(
        view, accepted, base, block_table, n, padded, slots, block_size, dummy
    ):
        # The same layout as `_reference`, in tensor ops so it scales to large batches.
        device = block_table.device
        rows = torch.arange(padded, device=device)
        real = rows < n
        accepted = accepted[:padded].long()
        starts = torch.where(real, base[:padded].long() - 1 - accepted, 0)
        slot = torch.arange(slots, device=device)
        positions = starts[:, None] + slot[None, :]
        writes = real[:, None] & (slot[None, :] <= accepted[:, None])
        num_cols = block_table.shape[1]
        columns = torch.where(writes, positions // block_size, 0).clamp(0, num_cols - 1)
        blocks = torch.gather(block_table[:padded].long(), 1, columns)
        tokens = padded * slots
        view.token_to_block_idx[:tokens] = torch.where(writes, blocks, dummy).flatten()
        view.token_to_local_position_within_kv_block[:tokens] = (
            torch.where(writes, positions % block_size, 0).flatten().to(torch.int32)
        )
        view.token_to_request_idx[:tokens] = rows.repeat_interleave(slots).to(torch.int32)
        request_positions = torch.where(real[:, None], positions, 0).flatten()
        view.token_to_position_in_request[:tokens] = request_positions.to(torch.int32)
        view.token_to_pos_ids[:tokens] = request_positions
        query_lengths = torch.where(real, slots, 0).to(torch.int32)
        kv_lengths = torch.where(real, starts + slots, 0)
        kv_lengths = kv_lengths.to(torch.int32)
        view.mha_query_lengths[:padded] = query_lengths
        view.mha_kv_seq_lengths[:padded] = kv_lengths
        view.mha_cu_query_seq_lengths[0] = 0
        view.mha_cu_kv_seq_lengths[0] = 0
        view.mha_cu_query_seq_lengths[1 : padded + 1] = torch.cumsum(query_lengths, 0)
        view.mha_cu_kv_seq_lengths[1 : padded + 1] = torch.cumsum(kv_lengths, 0)
        table = block_table[:padded].to(torch.int32)
        view.mha_block_table[:padded] = torch.where(real[:, None] & (table >= 0), table, dummy)

    @pytest.mark.parametrize("active_request_count, padded_count", [(5, 8), (64, 64)])
    @pytest.mark.parametrize("num_slots", [1, 3, 12])
    def test_vectorized_reference_matches_reference(
        self, active_request_count, padded_count, num_slots
    ):
        # The large-shape test trusts the vectorized reference; pin it to the explicit one.
        block_size, num_cols = 16, 33
        torch.manual_seed(active_request_count + num_slots)
        # At most S - 1 = num_speculative_tokens accepted drafts.
        accepted = torch.randint(
            0, num_slots, (self.MAX_REQUESTS,), dtype=torch.int64, device=DEVICE
        )
        base = torch.randint(
            num_slots + 1,
            block_size * num_cols - num_slots,
            (self.MAX_REQUESTS,),
            dtype=torch.int64,
            device=DEVICE,
        )
        block_table = torch.randint(
            0, 500, (self.MAX_REQUESTS, num_cols), dtype=torch.int32, device=DEVICE
        )
        num_tokens = self.MAX_REQUESTS * num_slots
        ref_view = self._make_gpu_view(num_tokens, num_cols)
        vec_view = self._make_gpu_view(num_tokens, num_cols)
        args = (
            accepted,
            base,
            block_table,
            active_request_count,
            padded_count,
            num_slots,
            block_size,
        )
        self._reference(ref_view, *args)
        self._reference_vectorized(vec_view, *args, self.DUMMY_BLOCK)
        for name, ref in vars(ref_view).items():
            assert torch.equal(getattr(vec_view, name), ref), name

    @pytest.mark.parametrize(
        "active_request_count, padded_count, num_slots, num_cols",
        [
            # Many row tiles, a partial last column tile, and a scan over several chunks.
            (3001, 3072, 3, 130),
            # Padding fills whole row tiles and a whole scan chunk.
            (1000, 2048, 4, 33),
            # Two column tiles, padded count not a power of two, a non-power-of-two slot count.
            (37, 40, 12, 256),
            # Widest row tiles; the scan carries its total across eight chunks.
            (8192, 8192, 1, 8),
        ],
    )
    def test_matches_reference_large(self, active_request_count, padded_count, num_slots, num_cols):
        # Shapes the kernel splits across several programs (row and column tiles) and scans in
        # several steps.
        block_size = 16
        torch.manual_seed(padded_count + num_cols + num_slots)
        accepted = torch.randint(0, num_slots, (padded_count,), dtype=torch.int64, device=DEVICE)
        base = torch.randint(
            num_slots + 1,
            block_size * num_cols - num_slots,
            (padded_count,),
            dtype=torch.int64,
            device=DEVICE,
        )
        block_table = torch.randint(
            0, 50_000, (padded_count, num_cols), dtype=torch.int32, device=DEVICE
        )
        views = []
        for _ in range(2):
            view = self._make_gpu_view(padded_count * num_slots, num_cols)
            view.mha_query_lengths = torch.full(
                (padded_count,), self.SENTINEL, dtype=torch.int32, device=DEVICE
            )
            view.mha_kv_seq_lengths = torch.full(
                (padded_count,), self.SENTINEL, dtype=torch.int32, device=DEVICE
            )
            view.mha_cu_query_seq_lengths = torch.full(
                (padded_count + 1,), self.SENTINEL, dtype=torch.int32, device=DEVICE
            )
            view.mha_cu_kv_seq_lengths = torch.full(
                (padded_count + 1,), self.SENTINEL, dtype=torch.int32, device=DEVICE
            )
            view.mha_block_table = torch.full(
                (padded_count, num_cols), self.SENTINEL, dtype=torch.int32, device=DEVICE
            )
            views.append(view)
        ref_view, tri_view = views
        self._reference_vectorized(
            ref_view,
            accepted,
            base,
            block_table,
            active_request_count,
            padded_count,
            num_slots,
            block_size,
            self.DUMMY_BLOCK,
        )
        mtp_commit_step_metadata(
            gpu_view=tri_view,
            accepted_counts=accepted,
            base_positions=base,
            block_table=block_table,
            active_request_count=active_request_count,
            padded_count=padded_count,
            num_slots=num_slots,
            block_size_tokens=block_size,
            dummy_block_idx=self.DUMMY_BLOCK,
        )
        for name, ref in vars(ref_view).items():
            assert torch.equal(getattr(tri_view, name), ref), name

    @pytest.mark.parametrize("padded_rows", [0, 1, 2, 3])
    @pytest.mark.parametrize("acceptance", ["none", "partial", "all", "mixed"])
    def test_layout_invariants_over_padding_and_acceptance(self, padded_rows, acceptance):
        """Four request slots, `padded_rows` of them padding. The real requests cover a partial
        last page, a -1 hole mid-row, and a short request with unused (-1) columns; every
        invariant the decode kernel and the KV append rely on is checked directly."""
        slots, block_size, num_cols, padded = 3, 16, 6, 4
        n = padded - padded_rows
        dummy = self.DUMMY_BLOCK
        # 20: partial last page; 33: three pages with a hole in column 0; 5: short request.
        bases = [20, 33, 5, 47]
        accepted = {
            "none": [0, 0, 0, 0],
            "partial": [1, 2, 1, 2],
            "all": [slots - 1] * 4,
            "mixed": [0, slots - 1, 1, 2],
        }[acceptance]
        table = torch.full((self.MAX_REQUESTS, num_cols), -1, dtype=torch.int32)
        for r, base in enumerate(bases):
            pages = -(-(base + slots) // block_size)
            table[r, :pages] = torch.arange(pages, dtype=torch.int32) + 100 * (r + 1)
        table[1, 0] = -1
        table = table.to(DEVICE)
        accepted_t = torch.zeros(self.MAX_REQUESTS, dtype=torch.int64, device=DEVICE)
        accepted_t[:4] = torch.tensor(accepted)
        base_t = torch.ones(self.MAX_REQUESTS, dtype=torch.int64, device=DEVICE)
        base_t[:4] = torch.tensor(bases)
        num_tokens = self.MAX_REQUESTS * slots
        view = self._make_gpu_view(num_tokens, num_cols)
        mtp_commit_step_metadata(
            view, accepted_t, base_t, table, n, padded, slots, block_size, dummy
        )

        # Exactly the reference, and nothing written past the padded launch (static shapes).
        ref = self._make_gpu_view(num_tokens, num_cols)
        self._reference(ref, accepted_t, base_t, table, n, padded, slots, block_size)
        for name, expected in vars(ref).items():
            assert torch.equal(getattr(view, name), expected), name
        assert view.token_to_block_idx[padded * slots :].eq(self.SENTINEL).all()
        assert view.mha_kv_seq_lengths[padded:].eq(self.SENTINEL).all()
        assert view.mha_block_table[padded:].eq(self.SENTINEL).all()

        bt = view.mha_block_table[:padded].cpu()
        assert (bt >= 0).all(), "a negative page index reaches the decode kernel"
        assert bt[n:].eq(dummy).all()
        src = table[:n].cpu()
        assert torch.equal(bt[:n], torch.where(src >= 0, src, dummy))
        kv = view.mha_kv_seq_lengths[:padded].cpu().long()
        q = view.mha_query_lengths[:padded].cpu()
        blocks = view.token_to_block_idx[: padded * slots].cpu().view(padded, slots)
        local = view.token_to_local_position_within_kv_block[: padded * slots].cpu()
        local = local.view(padded, slots)
        assert q[:n].eq(slots).all() and q[n:].eq(0).all() and kv[n:].eq(0).all()
        assert blocks[n:].eq(dummy).all() and local[n:].eq(0).all()
        for r in range(n):
            a, start = accepted[r], bases[r] - 1 - accepted[r]
            assert kv[r] == start + slots
            for j in range(slots):
                if j <= a:
                    pos = start + j
                    assert blocks[r, j] == src[r, pos // block_size] >= 0
                    assert local[r, j] == pos % block_size
                else:
                    assert blocks[r, j] == dummy and local[r, j] == 0
        cu_kv = view.mha_cu_kv_seq_lengths[: padded + 1].cpu().long()
        assert torch.equal(cu_kv[1:], torch.cumsum(kv, 0)) and cu_kv[0] == 0

    def test_short_request_in_a_larger_graph_reads_no_negative_pages(self):
        """One short request in a four-request graph: its unused block-table columns and the
        three padding rows must read the dummy block, never a -1 page index."""
        slots, block_size, num_cols = 3, 16, 8
        block_table = torch.full(
            (self.MAX_REQUESTS, num_cols), -1, dtype=torch.int32, device=DEVICE
        )
        block_table[0, :2] = torch.tensor([7, 11], dtype=torch.int32)  # 20 tokens: 2 blocks
        accepted = torch.zeros(self.MAX_REQUESTS, dtype=torch.int64, device=DEVICE)
        accepted[0] = 2
        base = torch.full((self.MAX_REQUESTS,), 20, dtype=torch.int64, device=DEVICE)
        view = self._make_gpu_view(self.MAX_REQUESTS * slots, num_cols)
        mtp_commit_step_metadata(
            view, accepted, base, block_table, 1, 4, slots, block_size, self.DUMMY_BLOCK
        )
        dummy = self.DUMMY_BLOCK
        expected = torch.full((4, num_cols), dummy, dtype=torch.int32, device=DEVICE)
        expected[0, :2] = torch.tensor([7, 11], dtype=torch.int32)
        assert torch.equal(view.mha_block_table[:4], expected)
        # Accepted positions 17 and 18 and the draft-0 position 19 land in the request's second
        # block.
        assert view.token_to_block_idx[:slots].tolist() == [11, 11, 11]
        assert view.token_to_block_idx[slots : 4 * slots].eq(dummy).all()

    def test_request_without_accepted_drafts_writes_its_draft_row(self):
        """A request that accepted nothing still writes its draft-0 row at base - 1 and attends
        over its whole (here 128K-token) context, like the one-row draft depth 0; its other
        slots write the dummy block."""
        slots, block_size = 3, 64
        num_cols = 131072 // block_size + 1
        block_table = torch.arange(2 * num_cols, dtype=torch.int32, device=DEVICE).view(2, -1)
        accepted = torch.tensor([0, 1], dtype=torch.int64, device=DEVICE)
        base = torch.full((2,), 131072, dtype=torch.int64, device=DEVICE)
        view = self._make_gpu_view(self.MAX_REQUESTS * slots, num_cols)
        mtp_commit_step_metadata(
            view, accepted, base, block_table, 2, 2, slots, block_size, self.DUMMY_BLOCK
        )
        kv_none = 131072 - 1 + slots
        kv_one = 131072 - 1 - 1 + slots
        assert view.mha_kv_seq_lengths[:2].tolist() == [kv_none, kv_one]
        assert view.mha_cu_kv_seq_lengths[:3].tolist() == [0, kv_none, kv_none + kv_one]
        draft_block = int(block_table[0, (131072 - 1) // block_size])
        assert view.token_to_block_idx[:slots].tolist() == [draft_block] + [self.DUMMY_BLOCK] * 2

    def test_padding_count_zero_is_noop(self):
        view = self._make_gpu_view(self.MAX_REQUESTS, 8)
        before = {k: v.clone() for k, v in vars(view).items()}
        zeros = torch.zeros(self.MAX_REQUESTS, dtype=torch.int64, device=DEVICE)
        block_table = torch.zeros((self.MAX_REQUESTS, 8), dtype=torch.int32, device=DEVICE)
        mtp_commit_step_metadata(view, zeros, zeros + 1, block_table, 0, 0, 12, 16, 0)
        for name, ref in before.items():
            assert torch.equal(getattr(view, name), ref), name


class TestMainDecodeStepMetadata:
    """`mtp_commit_step_metadata(main_decode=True)`: the main decode forward's metadata.

    The GPU-side decode prepare publishes the step's bookkeeping from the host (block table,
    padding rows, every field that does not follow the verified lengths) and then derives the
    length-dependent fields here from each request's verified base position. The reference is
    the CPU prepare's layout: request r adds S = num_speculative_tokens + 1 rows at positions
    base_r + j, all written, attending over base_r + S keys.
    """

    SENTINEL = -7
    DUMMY_BLOCK = 999

    def _published_view(self, padded, slots, num_cols, table):
        s = self.SENTINEL

        def full(n, dtype):
            return torch.full((n,), s, dtype=dtype, device=DEVICE)

        r = padded + 3  # slack past the launch, which must stay untouched
        view = SimpleNamespace(
            token_to_block_idx=full(r * slots, torch.int64),
            token_to_local_position_within_kv_block=full(r * slots, torch.int32),
            token_to_request_idx=full(r * slots, torch.int32),
            token_to_position_in_request=full(r * slots, torch.int32),
            token_to_pos_ids=full(r * slots, torch.int64),
            mha_query_lengths=full(r, torch.int32),
            mha_cu_query_seq_lengths=full(r + 1, torch.int32),
            mha_kv_seq_lengths=full(r, torch.int32),
            mha_cu_kv_seq_lengths=full(r + 1, torch.int32),
            mha_block_table=torch.full((r, num_cols), s, dtype=torch.int32, device=DEVICE),
        )
        view.mha_block_table[: table.shape[0]] = table
        return view

    @pytest.mark.parametrize("slots", [2, 3, 4])
    @pytest.mark.parametrize("n,padded", [(1, 1), (1, 4), (3, 4), (5, 8), (37, 40), (130, 136)])
    def test_matches_cpu_prepare_layout(self, slots, n, padded):
        torch.manual_seed(1000 * slots + 10 * n + padded)
        block_size, num_cols = 16, 12
        # Base positions around block boundaries (the rows then span two blocks), at 0, and
        # deep into the table.
        base = torch.randint(0, num_cols * block_size - slots, (padded,), dtype=torch.int64)
        base[: min(n, 4)] = torch.tensor([15, 16, 0, block_size * 3 - 1][: min(n, 4)])
        # Published table: real rows own every block their rows touch, unused columns read the
        # dummy block (as `initialize_attention_state` publishes them), padding rows the dummy.
        table = torch.full((padded, num_cols), self.DUMMY_BLOCK, dtype=torch.int32)
        for r in range(n):
            owned = (int(base[r]) + slots - 1) // block_size + 1
            table[r, :owned] = torch.randperm(500)[:owned].to(torch.int32)
        view = self._published_view(padded, slots, num_cols, table.to(DEVICE))
        before = {k: v.clone() for k, v in vars(view).items()}
        offsets = torch.full((padded + 3,), self.SENTINEL, dtype=torch.int32, device=DEVICE)
        dsa = torch.full(((padded + 3) * slots,), self.SENTINEL, dtype=torch.int32, device=DEVICE)
        mtp_commit_step_metadata(
            gpu_view=view,
            accepted_counts=None,
            base_positions=base.to(DEVICE),
            block_table=view.mha_block_table,
            active_request_count=n,
            padded_count=padded,
            num_slots=slots,
            block_size_tokens=block_size,
            dummy_block_idx=self.DUMMY_BLOCK,
            main_decode=True,
            request_kv_offsets=offsets,
            dsa_decode_lengths=dsa,
        )

        real = n * slots
        rows = torch.arange(n).repeat_interleave(slots)
        pos = base[:n, None] + torch.arange(slots)[None, :]
        pos = pos.flatten()
        cpu = lambda t: t.cpu()
        assert torch.equal(cpu(view.token_to_pos_ids[:real]), pos)
        assert torch.equal(cpu(view.token_to_position_in_request[:real]), pos.to(torch.int32))
        assert torch.equal(
            cpu(view.token_to_local_position_within_kv_block[:real]),
            (pos % block_size).to(torch.int32),
        )
        expected_blocks = table[rows, pos // block_size].to(torch.int64)
        assert (expected_blocks != self.DUMMY_BLOCK).all()
        assert torch.equal(cpu(view.token_to_block_idx[:real]), expected_blocks)
        assert torch.equal(cpu(view.token_to_request_idx[:real]), rows.to(torch.int32))
        # Padding tokens and everything past the launch keep their published values.
        for name in (
            "token_to_pos_ids",
            "token_to_position_in_request",
            "token_to_local_position_within_kv_block",
            "token_to_block_idx",
            "token_to_request_idx",
        ):
            assert torch.equal(getattr(view, name)[real:], before[name][real:]), name
        # The table is read, never written.
        assert torch.equal(view.mha_block_table, before["mha_block_table"])

        kv = torch.zeros(padded, dtype=torch.int64)
        kv[:n] = base[:n] + slots
        q = torch.zeros(padded, dtype=torch.int64)
        q[:n] = slots
        assert torch.equal(cpu(view.mha_kv_seq_lengths[:padded]).long(), kv)
        assert torch.equal(cpu(view.mha_query_lengths[:padded]).long(), q)
        assert torch.equal(
            cpu(view.mha_cu_kv_seq_lengths[: padded + 1]).long(),
            torch.cat([torch.zeros(1, dtype=torch.int64), torch.cumsum(kv, 0)]),
        )
        assert torch.equal(
            cpu(view.mha_cu_query_seq_lengths[: padded + 1]).long(),
            torch.cat([torch.zeros(1, dtype=torch.int64), torch.cumsum(q, 0)]),
        )
        assert view.mha_kv_seq_lengths[padded:].eq(self.SENTINEL).all()
        assert view.mha_cu_kv_seq_lengths[padded + 1 :].eq(self.SENTINEL).all()
        # KV offsets and DSA decode-row key counts: real entries only.
        assert torch.equal(cpu(offsets[:n]).long(), base[:n])
        assert offsets[n:].eq(self.SENTINEL).all()
        assert torch.equal(cpu(dsa[:real]).long(), pos + 1)
        assert dsa[real:].eq(self.SENTINEL).all()

    def test_dsa_lengths_are_optional(self):
        slots, block_size, num_cols, n, padded = 3, 16, 4, 2, 4
        table = torch.zeros((padded, num_cols), dtype=torch.int32)
        view = self._published_view(padded, slots, num_cols, table.to(DEVICE))
        offsets = torch.zeros(padded, dtype=torch.int32, device=DEVICE)
        base = torch.tensor([3, 20, 0, 0], dtype=torch.int64, device=DEVICE)
        mtp_commit_step_metadata(
            view,
            None,
            base,
            view.mha_block_table,
            n,
            padded,
            slots,
            block_size,
            self.DUMMY_BLOCK,
            main_decode=True,
            request_kv_offsets=offsets,
        )
        assert offsets[:n].tolist() == [3, 20]
        assert view.mha_kv_seq_lengths[:padded].tolist() == [6, 23, 0, 0]


class TestStressRandom:
    """Randomized stress tests running all four kernels with varied inputs."""

    @pytest.mark.parametrize("trial", range(5))
    def test_rewind_random(self, trial):
        torch.manual_seed(42 + trial)
        N = torch.randint(1, 32, (1,)).item()
        num_spec = torch.randint(1, 6, (1,)).item()
        block_size = 2 ** torch.randint(3, 7, (1,)).item()
        max_blocks = torch.randint(4, 16, (1,)).item()

        accepted_counts = torch.randint(0, num_spec + 1, (N,), device=DEVICE)
        prefill_status = (torch.rand(N, device=DEVICE) > 0.7).to(torch.int32)
        last_kv_block_offset = torch.randint(0, block_size, (N,), device=DEVICE)
        kv_length_offsets = torch.randint(block_size, block_size * 4, (N,), device=DEVICE)
        kv_block_counts = torch.randint(2, max_blocks, (N,), device=DEVICE)
        last_kv_block_id = torch.randint(0, 200, (N,), device=DEVICE)
        kv_block_ids = torch.randint(0, 200, (N, max_blocks), device=DEVICE)

        ref_args = _clone_tensors(
            last_kv_block_offset, kv_length_offsets, kv_block_counts, last_kv_block_id, kv_block_ids
        )
        tri_args = _clone_tensors(
            last_kv_block_offset, kv_length_offsets, kv_block_counts, last_kv_block_id, kv_block_ids
        )

        ref_release, ref_mask = rewind_kv_cache_pytorch(
            accepted_counts.clone(), prefill_status.clone(), *ref_args, num_spec, block_size
        )
        tri_release, tri_mask = rewind_kv_cache(
            accepted_counts.clone(), prefill_status.clone(), *tri_args, num_spec, block_size
        )

        for r, t in zip(ref_args, tri_args):
            torch.testing.assert_close(t, r)
        torch.testing.assert_close(tri_release, ref_release)
        torch.testing.assert_close(tri_mask, ref_mask)

    @pytest.mark.parametrize("trial", range(5))
    def test_verify_random(self, trial):
        torch.manual_seed(42 + trial)
        num_decode = torch.randint(0, 16, (1,)).item()
        num_prefill = torch.randint(0, 8, (1,)).item()
        if num_decode == 0 and num_prefill == 0:
            num_prefill = 1
        num_spec = torch.randint(1, 6, (1,)).item()

        stride = num_spec + 1
        total_len = num_decode * stride + num_prefill

        input_tokens = torch.randint(1, 500, (total_len,), device=DEVICE)
        output_tokens = torch.randint(1, 500, (total_len,), device=DEVICE)

        # Randomly make some speculative tokens match.
        for req in range(num_decode):
            base = req * stride
            num_match = torch.randint(0, num_spec + 1, (1,)).item()
            for s in range(num_match):
                output_tokens[base + s] = input_tokens[base + s + 1]

        ref_last, ref_mask, _ = verify_speculative_tokens_pytorch(
            input_tokens.clone(), output_tokens.clone(), num_decode, num_prefill, num_spec
        )
        tri_last, tri_mask, _ = verify_speculative_tokens(
            input_tokens.clone(), output_tokens.clone(), num_decode, num_prefill, num_spec
        )

        torch.testing.assert_close(tri_mask, ref_mask)
        torch.testing.assert_close(tri_last, ref_last)


class TestMtpFusedStaging:
    """The MTP staging folded into Triton: the DSA decode-rows plan staged by the commit and
    draft metadata kernels (reference: `FlashInferDSAMetadata.stage_decode_rows` over the real
    rows), the fixed-shape forward's input staging and the greedy draft tail (references: the
    per-row rules, written out)."""

    DUMMY_BLOCK = 999
    BLOCK_SIZE = 256

    def _dsa_metadata(self, max_requests, num_cols, num_slots):
        return FlashInferDSAMetadata(
            max_requests=max_requests,
            max_tokens=max_requests * num_slots,
            max_kv_blocks=num_cols,
            block_size_tokens=self.BLOCK_SIZE,
            max_sequence_length=num_cols * self.BLOCK_SIZE,
            query_heads=16,
            index_topk=512,
            decode_tokens=num_slots,
        )

    @staticmethod
    def _plan(metadata):
        plan = metadata.plan()
        return plan.decode_rows, plan.decode_requests, plan.decode_lengths, plan.page_table

    def _assert_same_plan(self, ref, out):
        ref_rows, ref_requests, ref_lengths, ref_pages = self._plan(ref)
        rows, requests, lengths, pages = self._plan(out)
        assert rows == ref_rows
        assert torch.equal(requests, ref_requests)
        assert torch.equal(lengths, ref_lengths)
        assert torch.equal(pages, ref_pages)

    @pytest.mark.parametrize("num_slots", [2, 3, 4])
    @pytest.mark.parametrize(
        "active, padded",
        [(1, 1), (1, 4), (5, 8), (16, 16), (0, 4), (61, 64), (100, 128), (255, 256), (256, 256)],
    )
    @pytest.mark.parametrize("count_on_gpu", [False, True])
    def test_commit_kernel_stages_dsa_plan(self, num_slots, active, padded, count_on_gpu):
        """Only each real request's draft-0 row (slot a_r) reads keys: its causal bound, the
        `base_r` keys of a one-row draft depth 0. The commit rows, the rows past a_r and every
        padding row read none (their outputs are discarded)."""
        torch.manual_seed(active * 100 + padded * 10 + num_slots)
        max_requests, num_cols = max(16, padded), 6
        accepted = torch.randint(0, num_slots, (max_requests,), device=DEVICE)
        base = torch.randint(
            num_slots + 1, num_cols * self.BLOCK_SIZE - num_slots, (max_requests,), device=DEVICE
        )
        block_table = torch.randint(0, 50, (max_requests, num_cols), dtype=torch.int32).cuda()
        block_table[:, -2:] = -1
        views, plans = [], []
        for with_plan in (False, True):
            # Token buffers for every row; request buffers past max_requests stay unused.
            view = TestMtpDraftStepMetadata()._make_gpu_view(num_cols, max_requests * num_slots)
            metadata = self._dsa_metadata(max_requests, num_cols, num_slots)
            mtp_commit_step_metadata(
                gpu_view=view,
                accepted_counts=accepted,
                base_positions=base,
                block_table=block_table,
                active_request_count=padded if count_on_gpu else active,
                padded_count=padded,
                num_slots=num_slots,
                block_size_tokens=self.BLOCK_SIZE,
                dummy_block_idx=self.DUMMY_BLOCK,
                active_count_gpu=(torch.tensor([active], device=DEVICE) if count_on_gpu else None),
                dsa_plan=(
                    metadata.decode_rows_targets(padded * num_slots, padded) if with_plan else None
                ),
            )
            if with_plan:
                metadata._set_decode_rows_plan(padded * num_slots, padded)
            else:
                kv = view.mha_kv_seq_lengths[:active]
                slot = torch.arange(num_slots, device=DEVICE, dtype=kv.dtype)
                draft_slot = slot == accepted[:active, None]
                lengths = (kv[:, None] - num_slots + 1 + slot).clamp_(min=0)
                metadata.stage_decode_rows(
                    row_requests=torch.arange(active, device=DEVICE).repeat_interleave(num_slots),
                    row_lengths=torch.where(draft_slot, lengths, 0).flatten(),
                    padded_rows=padded * num_slots,
                    padded_requests=padded,
                    block_table=view.mha_block_table[:padded],
                    dummy_block=self.DUMMY_BLOCK,
                )
            views.append(view)
            plans.append(metadata)
        for name, ref in vars(views[0]).items():
            assert torch.equal(getattr(views[1], name), ref), name
        self._assert_same_plan(plans[0], plans[1])
        # The draft-0 row of a real request reads `base` keys; every other row reads none.
        _, _, lengths, _ = self._plan(plans[1])
        lengths = lengths.view(padded, num_slots).long()
        assert torch.equal(lengths[:active].sum(1), base[:active])
        assert torch.equal(
            lengths[:active].gather(1, accepted[:active, None]).squeeze(1), base[:active]
        )
        assert lengths[active:].eq(0).all()

    @pytest.mark.parametrize("active, padded", [(1, 1), (3, 4), (16, 16), (0, 4), (9, 12)])
    @pytest.mark.parametrize("count_on_gpu", [False, True])
    def test_draft_kernel_stages_dsa_plan(self, active, padded, count_on_gpu):
        torch.manual_seed(active * 10 + padded)
        max_requests, num_cols = 16, 6
        helper = TestMtpDraftStepMetadata()
        block_table = torch.randint(0, 50, (max_requests, num_cols), dtype=torch.int32).cuda()
        block_table[:, -2:] = -1
        starts = torch.randint(0, 4 * self.BLOCK_SIZE, (max_requests,), dtype=torch.int32).cuda()
        views, plans = [], []
        for with_plan in (False, True):
            meta = helper._make_metadata(self.BLOCK_SIZE, num_cols, max_requests)
            meta.begin_decode(active, padded, starts, block_table, graphed=True)
            view = helper._make_gpu_view(num_cols, max_requests)
            metadata = self._dsa_metadata(max_requests, num_cols, 1)
            kv_len = meta.write_draft_step_metadata(
                view,
                active_count_gpu=(torch.tensor([active], device=DEVICE) if count_on_gpu else None),
                dsa_plan=metadata.decode_rows_targets(padded, padded) if with_plan else None,
            )
            if with_plan:
                metadata._set_decode_rows_plan(padded, padded)
            else:
                metadata.stage_decode_rows(
                    row_requests=meta.row_ids[:active],
                    row_lengths=kv_len,
                    padded_rows=padded,
                    padded_requests=padded,
                    block_table=view.mha_block_table[:padded],
                    dummy_block=self.DUMMY_BLOCK,
                )
            views.append(view)
            plans.append(metadata)
        for name, ref in vars(views[0]).items():
            assert torch.equal(getattr(views[1], name), ref), name
        self._assert_same_plan(plans[0], plans[1])

    @pytest.mark.parametrize("num_slots", [2, 3, 4])
    @pytest.mark.parametrize("padded, active", [(1, 1), (4, 3), (8, 8), (12, 0), (33, 30)])
    @pytest.mark.parametrize("tp", [1, 4])
    @pytest.mark.parametrize("remap", [False, True])
    def test_stage_fixed_inputs_matches_rules(self, num_slots, padded, active, tp, remap):
        torch.manual_seed(padded * 100 + active * 10 + num_slots + tp)
        if padded % tp:
            padded += tp - padded % tp
        rows = padded * num_slots
        main_rows, hidden_size = rows + 5, 72
        main_hidden = torch.randn(main_rows, 1, hidden_size, device=DEVICE).to(torch.bfloat16)
        main_hidden.view(-1)[::37] = float("nan")
        token_map = torch.arange(rows + 8, device=DEVICE)
        map_len = rows + 1
        if remap:
            # A compacted async-scheduling map, shorter than the forward's rows (reads clamp).
            token_map[:main_rows] = torch.randperm(main_rows, device=DEVICE)
            map_len = max(rows - 2, 1)
        counts = torch.tensor([active, map_len], device=DEVICE)
        accepted = torch.randint(0, num_slots, (padded,), device=DEVICE)
        last_accepted = torch.randint(-2, main_rows + 2, (padded,), device=DEVICE)
        input_ids = torch.randint(0, 1000, (main_rows,), device=DEVICE)
        sampled = torch.randint(1000, 2000, (padded,), device=DEVICE)

        # The rules, row by row.
        def clamp(x, lo, hi):
            return min(max(x, lo), hi)

        m, acc, last_acc = token_map.tolist(), accepted.tolist(), last_accepted.tolist()
        exp_hidden = torch.zeros(rows, 1, hidden_size, dtype=torch.bfloat16, device=DEVICE)
        exp_tokens = [0] * rows
        for row in range(active * num_slots):
            request, slot = divmod(row, num_slots)
            if slot == acc[request]:
                src, token = last_acc[request], int(sampled[request])
            else:
                src = m[min(row, map_len - 1)]
                token = int(input_ids[min(m[min(row + 1, map_len - 1)], main_rows - 1)])
            exp_hidden[row] = main_hidden[clamp(src, 0, main_rows - 1)]
            exp_tokens[row] = token
        exp_draft_rows = [
            r * num_slots + (clamp(acc[r], 0, num_slots - 1) if r < active else 0)
            for r in range(padded)
        ]

        shard = rows // tp
        for rank in range(tp):
            hidden = torch.full((shard, 1, hidden_size), 5.0, dtype=torch.bfloat16, device=DEVICE)
            token_ids = torch.full((rows,), -1, device=DEVICE)
            draft_rows = torch.full((padded,), -1, device=DEVICE)
            real_tokens = torch.full((1,), -1, dtype=torch.int32, device=DEVICE)
            mtp_stage_fixed_inputs(
                main_hidden=main_hidden,
                token_row_map=token_map,
                counts=counts,
                accepted_counts=accepted,
                last_accepted=last_accepted,
                input_ids=input_ids,
                sampled_tokens=sampled,
                hidden=hidden,
                token_ids=token_ids,
                draft_rows=draft_rows,
                real_token_count=real_tokens,
                num_slots=num_slots,
                first_row=rank * shard,
            )
            expected = exp_hidden[rank * shard : (rank + 1) * shard]
            assert torch.equal(hidden.view(torch.int16), expected.view(torch.int16))
            assert token_ids.tolist() == exp_tokens
            assert draft_rows.tolist() == exp_draft_rows
            assert real_tokens.item() == active * num_slots

    @pytest.mark.parametrize("padded, active", [(1, 1), (5, 3), (64, 64), (1500, 1100), (4, 0)])
    @pytest.mark.parametrize("last_depth", [False, True])
    def test_draft_tail_matches_rules(self, padded, active, last_depth):
        torch.manual_seed(padded + active)
        argmax = torch.randint(0, 1000, (padded,), device=DEVICE)
        counts = torch.tensor([active, 0], device=DEVICE)
        drafts = torch.randint(5000, 6000, (padded,), device=DEVICE)
        token_ids = torch.full((padded,), -1, device=DEVICE)
        position_ids = torch.full((padded,), -1, device=DEVICE)
        base = torch.randint(1, 100, (padded,), device=DEVICE)
        exp_drafts = torch.cat([argmax[:active], drafts[active:]])
        if last_depth:
            mtp_draft_tail(argmax, counts, drafts)
            assert token_ids.eq(-1).all() and position_ids.eq(-1).all()
        else:
            mtp_draft_tail(
                argmax,
                counts,
                drafts,
                token_ids=token_ids,
                position_ids=position_ids,
                base_positions=base,
                depth=2,
            )
            zeros = torch.zeros(padded - active, dtype=torch.int64, device=DEVICE)
            assert torch.equal(token_ids, torch.cat([argmax[:active], zeros]))
            assert torch.equal(position_ids, torch.cat([base[:active] + 2, zeros]))
        assert torch.equal(drafts, exp_drafts)
