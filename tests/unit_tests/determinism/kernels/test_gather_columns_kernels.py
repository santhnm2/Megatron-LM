# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the gathered-column copy (ops/collectives/gather_columns.py).

The kernel is a pure copy, so it must equal slicing the full last-dimension concatenation,
and replays (also beside a racing side-stream GEMM) must match byte for byte.
"""

import pytest
import torch

from megatron.core.ops.collectives.gather_columns import (
    can_copy_gathered_columns,
    copy_gathered_columns,
)
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _reference(gathered, world_size, column_ranges):
    full = torch.cat(gathered.chunk(world_size, dim=0), dim=-1)
    return torch.cat([full[..., start:end] for start, end in column_ranges], dim=-1)


@pytest.mark.parametrize(
    "dtype,world_size,cols,rows,column_ranges",
    [
        # Rank 1 of 4 with one KV group of 32 heads of 256: its query heads straddle two
        # ranks' columns, then the shared key and value heads.
        (torch.bfloat16, 4, 2176, 48, [(2048, 4096), (8192, 8704)]),
        # Query, gate, key and value ranges; one row, not a multiple of the block.
        (torch.bfloat16, 2, 160, 1, [(32, 64), (96, 128), (256, 288), (288, 320)]),
        (torch.float32, 2, 12, 7, [(4, 20)]),
    ],
)
def test_copy_gathered_columns_replays_bit_exact(dtype, world_size, cols, rows, column_ranges):
    seeded(1234)
    gathered = torch.randn(world_size * rows, 1, cols, device="cuda").to(dtype)
    assert can_copy_gathered_columns(gathered, column_ranges)
    ref_out, _ = assert_replays_bit_exact(
        copy_gathered_columns,
        (gathered, world_size, column_ranges),
        backward=False,
        contention=True,
        what="copy_gathered_columns",
    )
    expected = _reference(gathered, world_size, column_ranges)
    assert torch.equal(ref_out["out"], expected)


def test_unaligned_ranges_are_not_taken():
    gathered = torch.zeros(4, 1, 16, device="cuda", dtype=torch.bfloat16)
    assert not can_copy_gathered_columns(gathered, [(3, 8)])
    assert not can_copy_gathered_columns(gathered[..., :12], [(0, 8)])  # not contiguous
    assert not can_copy_gathered_columns(gathered, [(0, 8)] * 5)  # too many ranges
