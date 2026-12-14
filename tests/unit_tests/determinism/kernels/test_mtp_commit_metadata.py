# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the fused MTP forward's metadata kernel (`mtp_commit_step_metadata`), and
of the MTP staging kernels folded around it (`mtp_stage_fixed_inputs`, `mtp_draft_tail`, and the
DSA decode-rows plan the commit and draft metadata kernels stage).

Correctness against a torch reference is covered in
`tests/unit_tests/inference/text_generation_controllers/test_mtp_utils.py`. Here the same inputs
are launched repeatedly into freshly reset outputs, and every output byte must match.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.inference.text_generation_controllers.mtp_utils_triton import (
    HAVE_TRITON,
    _commit_step_metadata_launch_config,
    mtp_commit_step_metadata,
    mtp_draft_step_metadata,
    mtp_draft_tail,
    mtp_stage_fixed_inputs,
)
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAVE_TRITON), reason="needs a GPU and Triton"
)

SENTINEL = -7
DUMMY_BLOCK = 999


def _sentinel_gpu_view(num_requests, num_slots, num_cols):
    """The `ContextGPUView` buffers the kernel writes, every element set to SENTINEL."""

    def full(*shape, dtype):
        return torch.full(shape, SENTINEL, dtype=dtype, device="cuda")

    num_tokens = num_requests * num_slots
    return SimpleNamespace(
        token_to_block_idx=full(num_tokens, dtype=torch.int64),
        token_to_local_position_within_kv_block=full(num_tokens, dtype=torch.int32),
        token_to_request_idx=full(num_tokens, dtype=torch.int32),
        token_to_position_in_request=full(num_tokens, dtype=torch.int32),
        token_to_pos_ids=full(num_tokens, dtype=torch.int64),
        mha_query_lengths=full(num_requests, dtype=torch.int32),
        mha_cu_query_seq_lengths=full(num_requests + 1, dtype=torch.int32),
        mha_kv_seq_lengths=full(num_requests, dtype=torch.int32),
        mha_cu_kv_seq_lengths=full(num_requests + 1, dtype=torch.int32),
        mha_block_table=full(num_requests, num_cols, dtype=torch.int32),
    )


@pytest.mark.parametrize("count_on_gpu", [False, True], ids=["host-count", "gpu-count"])
def test_mtp_commit_step_metadata_replays_bit_exact(count_on_gpu):
    # Padding past the real requests; more request slots than one scan chunk (so the
    # cumulative lengths cross chunk boundaries) and more block-table columns than one tile.
    active_request_count, padded_count, num_slots, num_cols, block_size = 2400, 2500, 3, 300, 16
    grid, _, _, _, scan_block = _commit_step_metadata_launch_config(
        padded_count, num_cols, num_slots
    )
    assert grid[0] > 1 and grid[1] > 1 and padded_count > scan_block

    seeded()
    # At most num_slots - 1 = num_speculative_tokens accepted drafts.
    accepted = torch.randint(0, num_slots, (padded_count,), dtype=torch.int64, device="cuda")
    # Keeps base - 1 - accepted >= 0 and base + num_slots inside the block table.
    base = torch.randint(
        num_slots + 1,
        num_cols * block_size - num_slots,
        (padded_count,),
        dtype=torch.int64,
        device="cuda",
    )
    block_table = torch.randint(
        0, 1 << 20, (padded_count, num_cols), dtype=torch.int32, device="cuda"
    )

    # The count read on the GPU (graph-captured forwards) makes the host count a placeholder.
    active_count_gpu = torch.tensor([active_request_count], dtype=torch.int64, device="cuda")

    def launch():
        view = _sentinel_gpu_view(padded_count, num_slots, num_cols)
        mtp_commit_step_metadata(
            gpu_view=view,
            accepted_counts=accepted,
            base_positions=base,
            block_table=block_table,
            active_request_count=padded_count if count_on_gpu else active_request_count,
            padded_count=padded_count,
            num_slots=num_slots,
            block_size_tokens=block_size,
            dummy_block_idx=DUMMY_BLOCK,
            active_count_gpu=active_count_gpu if count_on_gpu else None,
        )
        return vars(view)

    reference, _ = assert_replays_bit_exact(
        launch, (), replays=10, backward=False, contention=True, what="mtp_commit_step_metadata"
    )
    # Every output was written (no SENTINEL survives), so the comparison covers real values.
    for name, out in reference.items():
        assert not (out == SENTINEL).any(), name


def test_mtp_commit_step_metadata_main_decode_replays_bit_exact():
    # The main decode forward's layout (`main_decode=True`): positions from the verified base,
    # only real requests written, plus the KV offsets and DSA decode-row lengths.
    active_request_count, padded_count, num_slots, num_cols, block_size = 2400, 2500, 3, 300, 16
    seeded()
    base = torch.randint(
        0, num_cols * block_size - num_slots, (padded_count,), dtype=torch.int64, device="cuda"
    )
    block_table = torch.randint(
        0, 1 << 20, (padded_count, num_cols), dtype=torch.int32, device="cuda"
    )

    def launch():
        view = _sentinel_gpu_view(padded_count, num_slots, num_cols)
        view.mha_block_table.copy_(block_table)
        offsets = torch.full((padded_count,), SENTINEL, dtype=torch.int32, device="cuda")
        dsa_lengths = torch.full(
            (padded_count * num_slots,), SENTINEL, dtype=torch.int32, device="cuda"
        )
        mtp_commit_step_metadata(
            gpu_view=view,
            accepted_counts=None,
            base_positions=base,
            block_table=view.mha_block_table,
            active_request_count=active_request_count,
            padded_count=padded_count,
            num_slots=num_slots,
            block_size_tokens=block_size,
            dummy_block_idx=DUMMY_BLOCK,
            main_decode=True,
            request_kv_offsets=offsets,
            dsa_decode_lengths=dsa_lengths,
        )
        return {**vars(view), "offsets": offsets, "dsa_lengths": dsa_lengths}

    reference, _ = assert_replays_bit_exact(
        launch,
        (),
        replays=10,
        backward=False,
        contention=True,
        what="mtp_commit_step_metadata(main_decode)",
    )
    real_tokens = active_request_count * num_slots
    assert not (reference["out.token_to_pos_ids"][:real_tokens] == SENTINEL).any()
    assert not (reference["out.dsa_lengths"][:real_tokens] == SENTINEL).any()
    assert not (reference["out.offsets"][:active_request_count] == SENTINEL).any()


def _sentinel_dsa_plan(rows, requests, columns, pages_per_block):
    requests_out = torch.full((rows,), SENTINEL, dtype=torch.int32, device="cuda")
    lengths_out = torch.full((rows,), SENTINEL, dtype=torch.int32, device="cuda")
    pages = torch.full(
        (requests, columns * pages_per_block), SENTINEL, dtype=torch.int32, device="cuda"
    )
    return requests_out, lengths_out, pages, pages_per_block


def test_mtp_metadata_dsa_plan_replays_bit_exact():
    # The commit and draft metadata kernels with the DSA decode-rows plan, GPU-counted.
    active, padded, num_slots, num_cols, block_size = 1100, 1200, 3, 140, 256
    seeded()
    accepted = torch.randint(0, num_slots, (padded,), dtype=torch.int64, device="cuda")
    base = torch.randint(num_slots + 1, num_cols * block_size - num_slots, (padded,), device="cuda")
    block_table = torch.randint(-1, 1 << 20, (padded, num_cols), dtype=torch.int32, device="cuda")
    offsets = (base - 1).to(torch.int32)
    count = torch.tensor([active], dtype=torch.int64, device="cuda")

    def launch():
        view = _sentinel_gpu_view(padded, num_slots, num_cols)
        commit_plan = _sentinel_dsa_plan(padded * num_slots, padded, num_cols, 4)
        mtp_commit_step_metadata(
            gpu_view=view,
            accepted_counts=accepted,
            base_positions=base,
            block_table=block_table,
            active_request_count=padded,
            padded_count=padded,
            num_slots=num_slots,
            block_size_tokens=block_size,
            dummy_block_idx=DUMMY_BLOCK,
            active_count_gpu=count,
            dsa_plan=commit_plan,
        )
        draft_view = _sentinel_gpu_view(padded, 1, num_cols)
        draft_plan = _sentinel_dsa_plan(padded, padded, num_cols, 4)
        staged = torch.full((2, padded), SENTINEL, dtype=torch.int32, device="cuda")
        mtp_draft_step_metadata(
            gpu_view=draft_view,
            offsets=offsets,
            block_table=block_table,
            staged_query_lengths=staged[0],
            staged_kv_lengths=staged[1],
            active_request_count=padded,
            padded_count=padded,
            block_size_tokens=block_size,
            dummy_block_idx=DUMMY_BLOCK,
            active_count_gpu=count,
            dsa_plan=draft_plan,
        )
        return {
            "commit": vars(view),
            "commit_plan": commit_plan[:3],
            "draft": vars(draft_view),
            "draft_plan": draft_plan[:3],
        }

    assert_replays_bit_exact(
        launch, (), replays=10, backward=False, contention=True, what="MTP metadata + DSA plan"
    )


def test_mtp_stage_fixed_inputs_and_draft_tail_replay_bit_exact():
    padded, active, num_slots, hidden_size = 256, 250, 3, 4096
    rows = padded * num_slots
    seeded()
    main_hidden = torch.randn(rows + 8, 1, hidden_size, device="cuda").to(torch.bfloat16)
    token_map = torch.randperm(rows + 8, device="cuda")
    counts = torch.tensor([active, rows], dtype=torch.int64, device="cuda")
    accepted = torch.randint(0, num_slots, (padded,), device="cuda")
    last_accepted = torch.randint(0, rows + 8, (padded,), device="cuda")
    input_ids = torch.randint(0, 1 << 17, (rows + 8,), device="cuda")
    sampled = torch.randint(0, 1 << 17, (padded,), device="cuda")
    argmax = torch.randint(0, 1 << 17, (padded,), device="cuda")
    base = torch.randint(1, 1 << 16, (padded,), device="cuda")

    def launch():
        hidden = torch.empty(rows // 4, 1, hidden_size, dtype=torch.bfloat16, device="cuda")
        token_ids = torch.full((rows,), SENTINEL, device="cuda")
        draft_rows = torch.full((padded,), SENTINEL, device="cuda")
        real_tokens = torch.full((1,), SENTINEL, dtype=torch.int32, device="cuda")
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
            first_row=2 * (rows // 4),
        )
        drafts = torch.full((padded,), SENTINEL, device="cuda")
        tail = torch.full((2, padded), SENTINEL, device="cuda")
        mtp_draft_tail(
            argmax,
            counts,
            drafts,
            token_ids=tail[0],
            position_ids=tail[1],
            base_positions=base,
            depth=1,
        )
        return {
            "hidden": hidden,
            "token_ids": token_ids,
            "draft_rows": draft_rows,
            "real_tokens": real_tokens,
            "drafts": drafts,
            "tail": tail,
        }

    assert_replays_bit_exact(
        launch, (), replays=10, backward=False, contention=True, what="MTP staging + draft tail"
    )
