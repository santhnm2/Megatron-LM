# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Column ranges of a last-dimension all-gather, copied out of a first-dimension one.

A rank-major first-dimension all-gather of per-rank ``[rows, c]`` tensors holds rank ``r``'s
tensor at rows ``[r * rows, (r + 1) * rows)``. The last-dimension all-gather of the same
tensors holds it at columns ``[r * c, (r + 1) * c)``. `copy_gathered_columns` writes the
requested columns of the latter, side by side, reading the former directly, in one small
kernel of a few large blocks: it never materializes the full concatenation. A pure copy,
so the result is bitwise that of slicing the full concatenation.
"""

from unittest.mock import MagicMock

import torch

from megatron.core.utils import null_decorator

try:
    import triton
    import triton.language as tl

    from megatron.core.inference.communication.torch_symm_triton.multimem_asm import ld_128, st_128

    HAVE_TRITON = True
except ImportError:
    triton = MagicMock()
    triton.jit = null_decorator
    tl = MagicMock()
    HAVE_TRITON = False

# At most this many column ranges per call (the attention QKV selection needs three: query
# heads, gate heads, key and value).
MAX_RANGES = 4
# 128-bit packs per block (32 KiB): 16 warps, 4 packs per thread. A few large blocks start
# sooner than many small ones when other streams' kernels hold most SMs, and match the many
# small blocks of torch.cat when the GPU is idle.
_BLOCK = 2048
_NUM_WARPS = 16


@triton.jit
def _copy_gathered_columns_kernel(
    src_ptr,
    dst_ptr,
    rows,
    src_cols,
    dst_cols,
    start_0,
    start_1,
    start_2,
    start_3,
    dst_end_0,
    dst_end_1,
    dst_end_2,
    NUM_RANGES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """dst[r, j] = src[rank(c), r, c % src_cols] for the gathered column c of dst column j.

    All sizes are in 128-bit packs. Range k covers dst columns [dst_end_{k-1}, dst_end_k)
    and starts at gathered column start_k."""
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < rows * dst_cols
    row = offsets // dst_cols
    col = offsets - row * dst_cols
    gathered_col = col + start_0
    if NUM_RANGES > 1:
        gathered_col = tl.where(col >= dst_end_0, col - dst_end_0 + start_1, gathered_col)
    if NUM_RANGES > 2:
        gathered_col = tl.where(col >= dst_end_1, col - dst_end_1 + start_2, gathered_col)
    if NUM_RANGES > 3:
        gathered_col = tl.where(col >= dst_end_2, col - dst_end_2 + start_3, gathered_col)
    rank = gathered_col // src_cols
    src = (rank * rows + row) * src_cols + (gathered_col - rank * src_cols)
    # Each pack is two uint64 words.
    x, y, z, w = ld_128(
        src_ptr.to(tl.pointer_type(tl.uint64)) + src.to(tl.int64) * 2, mask=mask, multicast_op=False
    )
    st_128(
        dst_ptr.to(tl.pointer_type(tl.uint64)) + offsets.to(tl.int64) * 2,
        x,
        y,
        z,
        w,
        mask=mask,
        multicast_op=False,
    )


def can_copy_gathered_columns(gathered: torch.Tensor, column_ranges) -> bool:
    """Whether `copy_gathered_columns` handles this input: a contiguous CUDA tensor whose
    rows and every range start and end are whole 128-bit packs, at most `MAX_RANGES` ranges."""
    pack = 16 // gathered.element_size() if 16 % gathered.element_size() == 0 else 0
    return (
        HAVE_TRITON
        and gathered.is_cuda
        and gathered.is_contiguous()
        and pack > 0
        and gathered.data_ptr() % 16 == 0
        and gathered.size(-1) % pack == 0
        and 0 < len(column_ranges) <= MAX_RANGES
        and all(start % pack == 0 and end % pack == 0 for start, end in column_ranges)
    )


def copy_gathered_columns(
    gathered: torch.Tensor, world_size: int, column_ranges: list[tuple[int, int]]
) -> torch.Tensor:
    """``torch.cat([g[..., s:e] for s, e in column_ranges], dim=-1)`` for the last-dimension
    all-gather ``g`` of the tensors whose rank-major first-dimension all-gather is
    ``gathered``. Requires `can_copy_gathered_columns`. Returns a new contiguous tensor."""
    pack = 16 // gathered.element_size()
    cols = gathered.size(-1)
    rows = gathered.numel() // (cols * world_size)
    width = sum(end - start for start, end in column_ranges)
    out = torch.empty(
        (gathered.size(0) // world_size, *gathered.shape[1:-1], width),
        dtype=gathered.dtype,
        device=gathered.device,
    )
    starts, dst_ends, end = [], [], 0
    for start, stop in column_ranges:
        assert 0 <= start < stop <= world_size * cols, f"column range {(start, stop)} out of bounds"
        starts.append(start // pack)
        end += (stop - start) // pack
        dst_ends.append(end)
    starts += [0] * (MAX_RANGES - len(starts))
    dst_ends += [0] * (MAX_RANGES - len(dst_ends))
    total = rows * (width // pack)
    if total == 0:
        return out
    grid = (triton.cdiv(total, _BLOCK),)
    _copy_gathered_columns_kernel[grid](
        gathered,
        out,
        rows,
        cols // pack,
        width // pack,
        *starts,
        *dst_ends[:3],
        NUM_RANGES=len(column_ranges),
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
    )
    return out
