# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Launch limits shared by the symmetric-memory Triton collectives.

The collectives synchronize ranks through the once-per-rank barriers in barrier.py
(symm_mem_sync_start / symm_mem_sync_end), whose state does not depend on the grid. Kernels
that still call symm_mem_sync give each (block, peer) pair one int32 slot in the
symmetric-memory signal pad, at block_id * world_size + rank; SymmetricMemoryBuffer sizes the
pad from max_num_blocks when each buffer is allocated, so those kernels may not launch more
than max_num_blocks blocks.

Do not autotune the number of blocks (the grid size, or BLOCK_SIZE where the grid is
derived from it) with triton.autotune or any other per-rank tuning:

  1. For symm_mem_sync, a grid larger than max_num_blocks writes barrier slots past the end
     of the signal pad, and ranks that pick different grids wait on barrier slots that their
     peers never signal.
  2. The autotune benchmark launches the kernel a timing-dependent number of times on
     each rank, so barrier calls no longer pair up across ranks and the collective hangs.

Grid sizes must be a deterministic function of values that are identical on every rank.
"""

from dataclasses import dataclass

# See ep_collectives_max_num_blocks.
_SMALL_EP_MAX_SIZE = 8
_SMALL_EP_BLOCKS_PER_SM = 4


def ep_collectives_max_num_blocks(num_sms: int, ep_size: int) -> int:
    """Grid cap for the EP collectives that process one token per block.

    These are the NVLS all-gather-v and reduce-scatter-v of the MoE dispatcher. Each block has
    one token in flight, so the bytes in flight per GPU are about num_blocks x (ranks the token
    reaches) x row size. At small EP a token reaches few ranks, so one block per SM leaves
    NVLink underused and large batches become latency-bound; from EP=16 on, one block per SM
    already keeps the links busy. The barriers' cost does not depend on the grid.

    Depends only on values that are identical on every rank.

    Args:
        num_sms: streaming multiprocessors per GPU.
        ep_size: size of the group the collectives run over.
    """
    blocks_per_sm = _SMALL_EP_BLOCKS_PER_SM if ep_size <= _SMALL_EP_MAX_SIZE else 1
    return blocks_per_sm * num_sms


@dataclass(frozen=True)
class SymmMemKernelConfig:
    """Launch limits for the symmetric-memory collectives.

    Frozen because the signal pads are sized from max_num_blocks at allocation time;
    raising it afterwards would let symm_mem_sync launches overflow pads that already exist.
    """

    max_num_blocks: int = 128
    """Default grid cap of the collectives, and the cap of every kernel that synchronizes
    through symm_mem_sync."""

    max_block_size: int = 1024
    """Threads per block cap; each thread moves one 64- or 128-bit chunk."""

    warp_size: int = 32

    def signal_pad_bytes(self, world_size: int) -> int:
        """Signal pad bytes symm_mem_sync needs for a group of world_size ranks."""
        # One int32 slot per (block, peer), at block_id * world_size + rank.
        return self.max_num_blocks * world_size * 4

    def check_num_blocks(self, num_blocks: int) -> None:
        """Assert a symm_mem_sync launch fits in the signal pads sized from max_num_blocks."""
        assert num_blocks <= self.max_num_blocks, (
            f"Launching {num_blocks} blocks, but symmetric-memory signal pads are sized for "
            f"at most max_num_blocks={self.max_num_blocks}."
        )


SYMM_MEM_KERNEL_CONFIG = SymmMemKernelConfig()
