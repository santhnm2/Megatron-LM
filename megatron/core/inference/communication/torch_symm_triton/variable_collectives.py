# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Variable-count NVLS collectives (AllGatherV / ReduceScatterV).

Unlike the uniform collectives in collectives.py, each rank may contribute
a different number of tokens. The caller provides:
  - rank_token_offset: prefix sum of token counts for all lower-ranked ranks.
  - local_tokens: this rank's token count.

One CTA processes one token; the outer loop is persistent over local_tokens.

Do not autotune the number of blocks with Triton; see kernel_config.py.
"""

from typing import Optional
from unittest.mock import MagicMock

import torch

from megatron.core.utils import null_decorator

try:
    import triton
    import triton.language as tl

    from megatron.core.inference.triton_pdl import gdc_wait, pdl_kwargs

    HAVE_TRITON = True
except ImportError:
    triton = MagicMock()
    triton.jit = null_decorator
    tl = MagicMock()
    HAVE_TRITON = False

try:
    from torch._C._distributed_c10d import _SymmetricMemory
except ImportError:
    _SymmetricMemory = MagicMock()

from .barrier import barrier_ptrs, symm_mem_sync_end, symm_mem_sync_start
from .kernel_config import SYMM_MEM_KERNEL_CONFIG
from .multimem_asm import ld_64, ld_128, st_64, st_128
from .utils import is_device_nvls_capable, sync_threads


@triton.jit
def _multimem_all_gather_v_kernel(
    local_ptr,
    multicast_ptr,
    barrier_mc_ptr,
    barrier_local_ptr,
    local_tokens,
    rank_token_offset_ptr,
    ep_max_tokens_ptr,
    output_byte_offset,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUMEL_PER_THREAD: tl.constexpr,
    BITS: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
):
    """Variable-count multicast all-gather kernel. One CTA processes one token.

    Each rank contributes local_tokens tokens starting at rank_token_offset in
    the global output. Ranks may have different local_tokens values.

    Args:
        local_ptr: pointer to this rank's local input, shape [local_tokens, hidden_size].
        multicast_ptr: multicast pointer to the output symmetric memory buffer.
        barrier_mc_ptr, barrier_local_ptr: the buffer's barrier state (barrier_ptrs).
        local_tokens: number of tokens this rank contributes.
        rank_token_offset_ptr: pointer to a scalar int32 CUDA tensor holding the index
            of the first token this rank writes in the global output (prefix sum of
            local_tokens for all lower-ranked ranks). Fixed address; value set each step.
        ep_max_tokens_ptr: pointer to a scalar int32 CUDA tensor holding the
            maximum local_tokens across all EP ranks for this iteration. Fixed address;
            value set each step. CTAs with pid >= this value exit immediately. Safe
            because the value is identical on all ranks, so paired CTAs on every rank
            exit together — the barrier for those CTAs is never entered on any rank.
        output_byte_offset: byte offset of this tensor within the symmetric memory buffer.
        HIDDEN_SIZE: hidden dimension, i.e. number of elements per token row (constexpr).
        BLOCK_SIZE: threads per block (constexpr, capped at 1024).
        NUMEL_PER_THREAD: elements per thread per load/store, i.e. BITS / element_bits (constexpr).
        BITS: width of each load/store in bits — 128 for activations (bf16) and expert
            indices (int64, always 16-byte aligned for any topk); 64 for routing probs
            (fp32 with topk=6 or topk=22 yields 24/88-byte rows, not 16-byte aligned
            but 8-byte aligned) (constexpr).
        RANK: this rank's index (constexpr).
        WORLD_SIZE: total number of ranks (constexpr).
    """
    pid = tl.program_id(axis=0)

    # Exit before the barrier if this CTA's pid exceeds the iteration maximum.
    # ep_max_tokens is the max over all EP ranks, so all ranks agree on
    # which CTAs exit — the barrier slots for those CTAs are never touched on any rank.
    ep_max_tokens = tl.load(ep_max_tokens_ptr)
    if pid >= ep_max_tokens:
        return

    tid = tl.arange(0, BLOCK_SIZE)
    rank_token_offset = tl.load(rank_token_offset_ptr)

    numel_per_token = tl.cdiv(HIDDEN_SIZE, NUMEL_PER_THREAD)

    for token_offset in range(pid, local_tokens, tl.num_programs(axis=0)):
        for channel_offset in range(0, numel_per_token, BLOCK_SIZE):
            local_offsets = token_offset * numel_per_token + channel_offset + tid

            # BLOCK_SIZE is the next power of 2 >= numel_per_token, capped at 1024.
            #   if BLOCK_SIZE > numel_per_token -   deactivates the extra threads.
            #   if BLOCK_SIZE < numel_per_token -   deactivates threads of the last window
            #                                       [channel_offset, channel_offset + BLOCK_SIZE)
            #                                       that fall past the end of the row
            mask = channel_offset + tid < numel_per_token

            # This rank's tokens start at rank_token_offset in the global output.
            global_offsets = rank_token_offset * numel_per_token + local_offsets

            if BITS == 128:
                # Each 128-bit pack occupies 2 uint64 units; output_byte_offset // 8 converts
                # the tensor's byte offset within the symm-mem buffer to uint64 units.
                # The global offset is multiplied by 2 to convert from 128-bit
                # units to uint64 units.
                multicast_ptrs = (
                    multicast_ptr.to(tl.pointer_type(tl.uint64))
                    + output_byte_offset // 8
                    + global_offsets * 2
                )
                local_ptrs = local_ptr.to(tl.pointer_type(tl.uint64)) + local_offsets * 2
                x, y, z, w = ld_128(local_ptrs, mask=mask, multicast_op=False)
                st_128(multicast_ptrs, x, y, z, w, mask=mask, multicast_op=True)
            else:
                # Each 64-bit pack is exactly 1 uint64, so offsets index directly (no * 2 stride).
                multicast_ptrs = (
                    multicast_ptr.to(tl.pointer_type(tl.uint64))
                    + output_byte_offset // 8
                    + global_offsets
                )
                local_ptrs = local_ptr.to(tl.pointer_type(tl.uint64)) + local_offsets
                x, y = ld_64(local_ptrs, mask=mask)
                st_64(multicast_ptrs, x, y, mask=mask, multicast_op=True)

    # Blocks with pid >= ep_max_tokens returned above without reaching the barrier.
    symm_mem_sync_end(
        barrier_mc_ptr,
        barrier_local_ptr,
        tl.minimum(tl.num_programs(axis=0), ep_max_tokens),
        RANK,
        WORLD_SIZE,
    )


@triton.jit
def _multimem_reduce_scatter_v_kernel(
    local_ptr,
    multicast_ptr,
    barrier_mc_ptr,
    barrier_local_ptr,
    local_tokens,
    rank_token_offset_ptr,
    ep_max_tokens_ptr,
    input_byte_offset,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUMEL_PER_THREAD: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    REDUCE_F32: tl.constexpr = False,
    USE_PDL: tl.constexpr = False,
    sp_local_ptr=None,
    sp_multicast_ptr=None,
    sp_row_offset=0,
    SP_NUMEL_PER_TOKEN: tl.constexpr = 0,
):
    """Variable-count multicast reduce-scatter kernel. One CTA processes one token.

    Reads this rank's token shard from the symmetric buffer via multimem.ld_reduce
    (which atomically sums contributions from all EP ranks) and writes the result
    to local memory.

    The barrier runs first — it waits for all ranks to have written their expert
    GEMM outputs into the symmetric buffer before any rank starts reading.

    Args:
        local_ptr: output pointer to this rank's local buffer, shape [local_tokens, hidden_size].
        multicast_ptr: multicast pointer to the symmetric memory buffer holding all expert outputs.
        barrier_mc_ptr, barrier_local_ptr: the buffer's barrier state (barrier_ptrs).
        local_tokens: number of tokens this rank owns.
        rank_token_offset_ptr: pointer to a scalar int32 CUDA tensor holding the index of the
            first token this rank owns in the global token sequence. Fixed address; set each step.
        ep_max_tokens_ptr: pointer to a scalar int32 CUDA tensor holding the maximum local_tokens
            across all EP ranks. Fixed address; set each step. CTAs with pid >= this value exit
            immediately — safe because the value is identical on all ranks.
        input_byte_offset: byte offset of the input tensor within the symmetric memory buffer.
        HIDDEN_SIZE: number of elements per token row (constexpr).
        BLOCK_SIZE: threads per block (constexpr, capped at 1024).
        NUMEL_PER_THREAD: elements per thread per load/store, i.e. 128 / element_bits (constexpr).
        RANK: this rank's index (constexpr).
        WORLD_SIZE: total number of ranks (constexpr).
        sp_local_ptr, sp_multicast_ptr, sp_row_offset, SP_NUMEL_PER_TOKEN: optional second,
            uniform bf16 reduce-scatter sharing this kernel's barrier (see
            multimem_reduce_scatter_v). Token t's row is reduced from row sp_row_offset + t of the
            multicast buffer into row t of sp_local_ptr, SP_NUMEL_PER_TOKEN 128-bit packs per row.
            SP_NUMEL_PER_TOKEN == 0 disables it.
    """
    if USE_PDL:
        gdc_wait()
    pid = tl.program_id(axis=0)

    # Exit before the barrier if this CTA's pid exceeds the iteration maximum.
    # ep_max_tokens is the max over all EP ranks, so all ranks agree on which
    # CTAs exit — the barrier slots for those CTAs are never touched on any rank.
    ep_max_tokens = tl.load(ep_max_tokens_ptr)
    if pid >= ep_max_tokens:
        return

    # Wait for all ranks to have written their expert GEMM outputs to symm_mem
    # before any rank starts the reduce-load.
    # Blocks with pid >= ep_max_tokens returned above without reaching the barrier.
    symm_mem_sync_start(
        barrier_mc_ptr,
        barrier_local_ptr,
        tl.minimum(tl.num_programs(axis=0), ep_max_tokens),
        RANK,
        WORLD_SIZE,
    )
    sync_threads()

    tid = tl.arange(0, BLOCK_SIZE)
    rank_token_offset = tl.load(rank_token_offset_ptr)

    numel_per_token = tl.cdiv(HIDDEN_SIZE, NUMEL_PER_THREAD)

    for token_offset in range(pid, local_tokens, tl.num_programs(axis=0)):
        program_offset = token_offset * numel_per_token

        for channel_offset in range(0, numel_per_token, BLOCK_SIZE):
            local_offsets = program_offset + channel_offset + tid

            # BLOCK_SIZE is the next power of 2 >= numel_per_token, capped at 1024.
            #   if BLOCK_SIZE > numel_per_token -   deactivates the extra threads.
            #   if BLOCK_SIZE < numel_per_token -   deactivates threads of the last window
            #                                       [channel_offset, channel_offset + BLOCK_SIZE)
            #                                       that fall past the end of the row
            mask = channel_offset + tid < numel_per_token

            # This rank's tokens start at rank_token_offset in the global input.
            global_offsets = rank_token_offset * numel_per_token + local_offsets

            # Each 128-bit pack occupies 2 uint64 units; input_byte_offset // 8 converts
            # the tensor's byte offset within the symm-mem buffer to uint64 units.
            multicast_ptrs = (
                multicast_ptr.to(tl.pointer_type(tl.uint64))
                + input_byte_offset // 8
                + global_offsets * 2
            )
            local_ptrs = local_ptr.to(tl.pointer_type(tl.uint64)) + local_offsets * 2

            x, y, z, w = ld_128(multicast_ptrs, mask=mask, multicast_op=True, reduce_f32=REDUCE_F32)
            st_128(local_ptrs, x, y, z, w, mask=mask, multicast_op=False)

        if SP_NUMEL_PER_TOKEN > 0:
            # The uniform reduce-scatter's row: the same bf16x2 (f32-accumulated) reduction as
            # _multimem_reduce_scatter_kernel applies to it.
            for channel_offset in range(0, SP_NUMEL_PER_TOKEN, BLOCK_SIZE):
                local_offsets = token_offset * SP_NUMEL_PER_TOKEN + channel_offset + tid
                mask = channel_offset + tid < SP_NUMEL_PER_TOKEN
                global_offsets = sp_row_offset * SP_NUMEL_PER_TOKEN + local_offsets
                multicast_ptrs = (
                    sp_multicast_ptr.to(tl.pointer_type(tl.uint64)) + global_offsets * 2
                )
                local_ptrs = sp_local_ptr.to(tl.pointer_type(tl.uint64)) + local_offsets * 2
                x, y, z, w = ld_128(multicast_ptrs, mask=mask, multicast_op=True, reduce_f32=False)
                st_128(local_ptrs, x, y, z, w, mask=mask, multicast_op=False)


def _check_sp_reduce_scatter(sp_output, sp_input, sp_symm_mem_hdl, local_tokens, ep_hdl):
    """Validate the uniform reduce-scatter fused into the RS-V and return its kernel arguments."""
    assert (
        sp_output.dtype == sp_input.dtype == torch.bfloat16
    ), "the fused SP reduce-scatter is bf16"
    assert sp_output.is_contiguous() and sp_input.is_contiguous()
    hidden_size = sp_output.shape[-1]
    assert sp_input.shape[-1] == hidden_size and (hidden_size * 2) % 16 == 0
    rows = sp_output.numel() // hidden_size
    assert (
        rows == local_tokens
    ), f"the SP reduce-scatter has {rows} rows per rank, the RS-V {local_tokens}"
    assert (
        sp_input.numel() == sp_output.numel() * sp_symm_mem_hdl.world_size
    ), "SP reduce-scatter input numel must be exactly world_size * output numel"
    assert (
        sp_input.data_ptr() == sp_symm_mem_hdl.buffer_ptrs[sp_symm_mem_hdl.rank]
    ), "the SP reduce-scatter input must start its symmetric buffer"
    # The RS-V's barrier spans the expert group; it covers the SP writes only if every SP
    # rank is in it.
    assert sp_symm_mem_hdl.world_size <= ep_hdl.world_size
    return dict(
        sp_local_ptr=sp_output,
        sp_multicast_ptr=sp_symm_mem_hdl.multicast_ptr,
        sp_row_offset=sp_symm_mem_hdl.rank * rows,
        SP_NUMEL_PER_TOKEN=hidden_size // 8,
    )


def multimem_reduce_scatter_v(
    output_tensor: torch.Tensor,
    input_tensor: torch.Tensor,
    symm_mem_hdl: _SymmetricMemory,
    rank_token_offset: torch.Tensor,
    ep_max_tokens: torch.Tensor,
    per_rank_max_tokens: int,
    input_byte_offset: int = 0,
    sp_output: Optional[torch.Tensor] = None,
    sp_input: Optional[torch.Tensor] = None,
    sp_symm_mem_hdl: Optional[_SymmetricMemory] = None,
    **kwargs,
) -> torch.Tensor:
    """Variable-count multicast reduce-scatter for a single 2-D tensor.

    Reduces expert GEMM outputs across all EP ranks. Each rank reads its owned
    token shard [rank_token_offset : rank_token_offset + local_tokens] from the
    symmetric buffer using multimem.ld_reduce (which atomically sums all ranks'
    contributions), and writes the result to output_tensor.

    Both tensors must be 2-D and 16-byte row-aligned (128-bit path only).
    hidden_size is inferred from output_tensor.shape[1].

    Args:
        output_tensor: local output, shape [local_tokens, hidden_size].
        input_tensor: symmetric memory buffer holding all expert outputs,
            shape [global_tokens, hidden_size].
        symm_mem_hdl: symmetric memory handle for input_tensor.
        rank_token_offset: pre-allocated scalar int32 CUDA tensor. The dispatcher
            writes this rank's token offset into it each step before kernel launch.
        ep_max_tokens: pre-allocated scalar int32 CUDA tensor. The dispatcher writes
            the maximum local_tokens across all EP ranks each step. CTAs with
            pid >= ep_max_tokens exit immediately without entering the barrier.
        per_rank_max_tokens: static int set at model init. Determines the CTA grid size
            as min(per_rank_max_tokens, MAX_NUM_BLOCKS).
        input_byte_offset: byte offset of input_tensor within the symmetric memory
            buffer (for packing multiple tensors into one buffer; 0 otherwise).
        sp_output, sp_input, sp_symm_mem_hdl: optionally, a sequence-parallel bf16
            reduce-scatter to run in the same kernel, behind the same single barrier:
            sp_input (a symmetric buffer of sp_symm_mem_hdl's group, at the start of the buffer)
            holds world_size * local_tokens rows and sp_output receives this rank's local_tokens
            rows, exactly as multimem_reduce_scatter(sp_output, sp_input, sp_symm_mem_hdl) would
            compute them (the same multimem reduction per element, so the same bits). Every rank
            of sp_symm_mem_hdl's group must also be in symm_mem_hdl's group, whose barrier then
            orders both buffers.

    Returns:
        output_tensor populated with this rank's reduced token outputs.
    """
    assert HAVE_TRITON, "Triton is required for multimem reduce-scatter-v."
    assert (
        output_tensor.ndim == 2 and input_tensor.ndim == 2
    ), "output_tensor and input_tensor must be 2-D [tokens, hidden_size]."
    assert is_device_nvls_capable(
        output_tensor.device
    ), "multimem_reduce_scatter_v requires a Hopper+ GPU with NVLink (SM >= 9)."
    assert (
        rank_token_offset.numel() == 1
        and rank_token_offset.dtype == torch.int32
        and rank_token_offset.is_cuda
    ), "rank_token_offset must be a scalar int32 CUDA tensor."
    assert output_tensor.dtype in (
        torch.bfloat16,
        torch.float32,
    ), f"Only bfloat16 and float32 are supported, got {output_tensor.dtype}"
    assert (
        output_tensor.dtype == input_tensor.dtype
    ), f"output and input dtype mismatch: {output_tensor.dtype} vs {input_tensor.dtype}"

    hidden_size = output_tensor.shape[1]
    assert (
        input_tensor.shape[1] == hidden_size
    ), f"input and output hidden_size mismatch: {input_tensor.shape[1]} vs {hidden_size}"
    row_bytes = hidden_size * output_tensor.element_size()
    assert row_bytes % 16 == 0, (
        f"Row size ({hidden_size} elements × {output_tensor.element_size()} bytes) = "
        f"{row_bytes} bytes is not 16-byte aligned; RSV requires 128-bit alignment."
    )

    MAX_NUM_BLOCKS = kwargs.get("max_num_blocks", SYMM_MEM_KERNEL_CONFIG.max_num_blocks)
    MAX_BLOCK_SIZE = SYMM_MEM_KERNEL_CONFIG.max_block_size
    WARP_SIZE = SYMM_MEM_KERNEL_CONFIG.warp_size

    local_tokens = output_tensor.shape[0]
    numel_per_thread = 128 // (output_tensor.element_size() * 8)
    numel_per_token = (hidden_size + numel_per_thread - 1) // numel_per_thread

    block_size = min(triton.next_power_of_2(numel_per_token), MAX_BLOCK_SIZE)
    sp_kwargs = {}
    if sp_output is not None:
        sp_kwargs = _check_sp_reduce_scatter(
            sp_output, sp_input, sp_symm_mem_hdl, local_tokens, symm_mem_hdl
        )
        block_size = max(
            block_size, min(triton.next_power_of_2(sp_kwargs["SP_NUMEL_PER_TOKEN"]), MAX_BLOCK_SIZE)
        )
    num_warps = max(1, block_size // WARP_SIZE)
    num_blocks = min(per_rank_max_tokens, MAX_NUM_BLOCKS)

    reduce_f32 = output_tensor.dtype == torch.float32
    _multimem_reduce_scatter_v_kernel[(num_blocks, 1, 1)](
        output_tensor,
        symm_mem_hdl.multicast_ptr,
        *barrier_ptrs(symm_mem_hdl),
        local_tokens=local_tokens,
        rank_token_offset_ptr=rank_token_offset,
        ep_max_tokens_ptr=ep_max_tokens,
        input_byte_offset=input_byte_offset,
        HIDDEN_SIZE=hidden_size,
        BLOCK_SIZE=block_size,
        NUMEL_PER_THREAD=numel_per_thread,
        RANK=symm_mem_hdl.rank,
        WORLD_SIZE=symm_mem_hdl.world_size,
        REDUCE_F32=reduce_f32,
        num_warps=num_warps,
        **sp_kwargs,
        **pdl_kwargs(),
    )

    return output_tensor


@triton.jit
def _multimem_all_gatherv_3tensor_kernel(
    local_ptr_0,
    multicast_ptr_0,
    output_byte_offset_0,
    local_ptr_1,
    multicast_ptr_1,
    output_byte_offset_1,
    local_ptr_2,
    multicast_ptr_2,
    output_byte_offset_2,
    barrier_mc_ptr,
    barrier_local_ptr,
    local_tokens,
    rank_token_offset_ptr,
    ep_max_tokens_ptr,
    HIDDEN_SIZE_0: tl.constexpr,
    HIDDEN_SIZE_1: tl.constexpr,
    HIDDEN_SIZE_2: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUMEL_PER_THREAD_0: tl.constexpr,
    NUMEL_PER_THREAD_1: tl.constexpr,
    NUMEL_PER_THREAD_2: tl.constexpr,
    BITS_0: tl.constexpr,
    BITS_1: tl.constexpr,
    BITS_2: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    sp_local_ptr=None,
    sp_multicast_ptr=None,
    sp_row_offset=0,
    SP_NUMEL_PER_TOKEN: tl.constexpr = 0,
):
    """Variable-count multicast all-gather for three tensors in a single kernel.

    Identical semantics to _multimem_all_gather_v_kernel but processes three
    tensors per CTA iteration, sharing a single barrier. This avoids launching
    three separate kernels (and three separate barriers) for the common case
    of gathering hidden states, routing probabilities, and expert indices together.

    The outer token loop is shared across all three tensors; each tensor has its
    own inner channel loop with independent masking. BLOCK_SIZE is the maximum
    of the three per-tensor block sizes — smaller tensors mask out the extra threads
    via a mask.

    The barrier state of the first output buffer's symmetric memory handle is used
    for the single end-of-kernel barrier. Since all three writes complete before the
    barrier, a single sync suffices for all three tensors.

    Args:
        local_ptr_0/1/2: pointers to each rank's local input for tensors 0/1/2.
        multicast_ptr_0/1/2: multicast pointers to the output symmetric memory buffers.
        output_byte_offset_0/1/2: byte offsets of each tensor within its symmetric
            memory buffer (0 when the buffer holds only that tensor).
        barrier_mc_ptr, barrier_local_ptr: barrier state of symm_mem_hdl_0, used for the
            single barrier.
        local_tokens: number of tokens this rank contributes (shared across tensors).
        rank_token_offset_ptr: pointer to a scalar int32 CUDA tensor holding this rank's
            write offset in the global output (prefix sum over lower-ranked EP ranks).
        ep_max_tokens_ptr: pointer to a scalar int32 CUDA tensor holding the maximum
            local_tokens across all EP ranks. CTAs with pid >= this value exit immediately.
        HIDDEN_SIZE_0/1/2: hidden dimension (elements per token row) for each tensor (constexpr).
        BLOCK_SIZE: threads per block — max of the three per-tensor block sizes (constexpr).
        NUMEL_PER_THREAD_0/1/2: elements per thread per load/store for each tensor (constexpr).
        BITS_0/1/2: load/store width in bits (128 or 64) for each tensor (constexpr).
        RANK: this rank's index (constexpr).
        WORLD_SIZE: total number of ranks (constexpr).
        sp_local_ptr, sp_multicast_ptr, sp_row_offset, SP_NUMEL_PER_TOKEN: optional fourth,
            uniform 128-bit all-gather sharing the barrier (see multimem_all_gatherv_3tensor):
            local row t goes to row sp_row_offset + t of the multicast buffer, at the buffer's
            start, SP_NUMEL_PER_TOKEN 128-bit packs per row. 0 disables it.
    """
    if USE_PDL:
        gdc_wait()
    pid = tl.program_id(axis=0)

    ep_max_tokens = tl.load(ep_max_tokens_ptr)
    if pid >= ep_max_tokens:
        return

    tid = tl.arange(0, BLOCK_SIZE)
    rank_token_offset = tl.load(rank_token_offset_ptr)

    numel_per_token_0 = tl.cdiv(HIDDEN_SIZE_0, NUMEL_PER_THREAD_0)
    numel_per_token_1 = tl.cdiv(HIDDEN_SIZE_1, NUMEL_PER_THREAD_1)
    numel_per_token_2 = tl.cdiv(HIDDEN_SIZE_2, NUMEL_PER_THREAD_2)

    for token_offset in range(pid, local_tokens, tl.num_programs(axis=0)):
        # --- Tensor 0 ---
        for channel_offset in range(0, numel_per_token_0, BLOCK_SIZE):
            local_offsets = token_offset * numel_per_token_0 + channel_offset + tid

            # BLOCK_SIZE is the max of the three per-tensor block sizes, capped at 1024.
            #   if BLOCK_SIZE > numel_per_token_i -   deactivates the extra threads.
            #   if BLOCK_SIZE < numel_per_token_i -   deactivates threads of the last window
            #                                       [channel_offset, channel_offset + BLOCK_SIZE)
            #                                       that fall past the end of the row
            mask = channel_offset + tid < numel_per_token_0
            global_offsets = rank_token_offset * numel_per_token_0 + local_offsets
            if BITS_0 == 128:
                multicast_ptrs = (
                    multicast_ptr_0.to(tl.pointer_type(tl.uint64))
                    + output_byte_offset_0 // 8
                    + global_offsets * 2
                )
                local_ptrs = local_ptr_0.to(tl.pointer_type(tl.uint64)) + local_offsets * 2
                x, y, z, w = ld_128(local_ptrs, mask=mask, multicast_op=False)
                st_128(multicast_ptrs, x, y, z, w, mask=mask, multicast_op=True)
            else:
                multicast_ptrs = (
                    multicast_ptr_0.to(tl.pointer_type(tl.uint64))
                    + output_byte_offset_0 // 8
                    + global_offsets
                )
                local_ptrs = local_ptr_0.to(tl.pointer_type(tl.uint64)) + local_offsets
                x, y = ld_64(local_ptrs, mask=mask)
                st_64(multicast_ptrs, x, y, mask=mask, multicast_op=True)

        # --- Tensor 1 ---
        for channel_offset in range(0, numel_per_token_1, BLOCK_SIZE):
            local_offsets = token_offset * numel_per_token_1 + channel_offset + tid
            mask = channel_offset + tid < numel_per_token_1
            global_offsets = rank_token_offset * numel_per_token_1 + local_offsets
            if BITS_1 == 128:
                multicast_ptrs = (
                    multicast_ptr_1.to(tl.pointer_type(tl.uint64))
                    + output_byte_offset_1 // 8
                    + global_offsets * 2
                )
                local_ptrs = local_ptr_1.to(tl.pointer_type(tl.uint64)) + local_offsets * 2
                x, y, z, w = ld_128(local_ptrs, mask=mask, multicast_op=False)
                st_128(multicast_ptrs, x, y, z, w, mask=mask, multicast_op=True)
            else:
                multicast_ptrs = (
                    multicast_ptr_1.to(tl.pointer_type(tl.uint64))
                    + output_byte_offset_1 // 8
                    + global_offsets
                )
                local_ptrs = local_ptr_1.to(tl.pointer_type(tl.uint64)) + local_offsets
                x, y = ld_64(local_ptrs, mask=mask)
                st_64(multicast_ptrs, x, y, mask=mask, multicast_op=True)

        # --- Tensor 2 ---
        for channel_offset in range(0, numel_per_token_2, BLOCK_SIZE):
            local_offsets = token_offset * numel_per_token_2 + channel_offset + tid
            mask = channel_offset + tid < numel_per_token_2
            global_offsets = rank_token_offset * numel_per_token_2 + local_offsets
            if BITS_2 == 128:
                multicast_ptrs = (
                    multicast_ptr_2.to(tl.pointer_type(tl.uint64))
                    + output_byte_offset_2 // 8
                    + global_offsets * 2
                )
                local_ptrs = local_ptr_2.to(tl.pointer_type(tl.uint64)) + local_offsets * 2
                x, y, z, w = ld_128(local_ptrs, mask=mask, multicast_op=False)
                st_128(multicast_ptrs, x, y, z, w, mask=mask, multicast_op=True)
            else:
                multicast_ptrs = (
                    multicast_ptr_2.to(tl.pointer_type(tl.uint64))
                    + output_byte_offset_2 // 8
                    + global_offsets
                )
                local_ptrs = local_ptr_2.to(tl.pointer_type(tl.uint64)) + local_offsets
                x, y = ld_64(local_ptrs, mask=mask)
                st_64(multicast_ptrs, x, y, mask=mask, multicast_op=True)

        # --- Optional uniform (sequence-parallel) tensor, at a fixed row offset ---
        if SP_NUMEL_PER_TOKEN > 0:
            for channel_offset in range(0, SP_NUMEL_PER_TOKEN, BLOCK_SIZE):
                local_offsets = token_offset * SP_NUMEL_PER_TOKEN + channel_offset + tid
                mask = channel_offset + tid < SP_NUMEL_PER_TOKEN
                global_offsets = sp_row_offset * SP_NUMEL_PER_TOKEN + local_offsets
                multicast_ptrs = (
                    sp_multicast_ptr.to(tl.pointer_type(tl.uint64)) + global_offsets * 2
                )
                local_ptrs = sp_local_ptr.to(tl.pointer_type(tl.uint64)) + local_offsets * 2
                x, y, z, w = ld_128(local_ptrs, mask=mask, multicast_op=False)
                st_128(multicast_ptrs, x, y, z, w, mask=mask, multicast_op=True)

    # Blocks with pid >= ep_max_tokens returned above without reaching the barrier.
    symm_mem_sync_end(
        barrier_mc_ptr,
        barrier_local_ptr,
        tl.minimum(tl.num_programs(axis=0), ep_max_tokens),
        RANK,
        WORLD_SIZE,
    )


def multimem_all_gather_v(
    output_tensor: torch.Tensor,
    input_tensor: torch.Tensor,
    symm_mem_hdl: _SymmetricMemory,
    rank_token_offset: torch.Tensor,
    ep_max_tokens: torch.Tensor,
    per_rank_max_tokens: int,
    output_byte_offset: int = 0,
    **kwargs,
) -> torch.Tensor:
    """Variable-count multicast all-gather for a single 2-D tensor.

    Gathers [local_tokens, hidden_size] from each EP rank into a shared
    output_tensor of shape [global_tokens, hidden_size], where global_tokens is
    the sum of all ranks' local_tokens. Each rank writes its slice starting at
    rank_token_offset in the output.

    Both tensors must be 2-D; hidden_size is inferred from input_tensor.shape[1].
    The 128-bit or 64-bit NVLS path is selected automatically based on row alignment.

    Args:
        output_tensor: symmetric memory buffer, shape [global_tokens, hidden_size].
        input_tensor: this rank's local input, shape [local_tokens, hidden_size].
        symm_mem_hdl: symmetric memory handle for output_tensor.
        rank_token_offset: pre-allocated scalar int32 CUDA tensor. The dispatcher
            writes this rank's token offset (prefix sum over lower-ranked EP ranks)
            into it each step before kernel launch.
        ep_max_tokens: pre-allocated scalar int32 CUDA tensor. The dispatcher writes
            the maximum local_tokens across all EP ranks into it each step. CTAs with
            pid >= ep_max_tokens exit immediately — safe because all ranks agree on
            this value, so the corresponding CTAs exit on every rank simultaneously.
        per_rank_max_tokens: static int set at model init. Determines the CTA grid size
            as min(per_rank_max_tokens, MAX_NUM_BLOCKS). Typically > MAX_NUM_BLOCKS so
            we always launch MAX_NUM_BLOCKS CTAs.
        output_byte_offset: byte offset of this tensor within the symmetric memory buffer
            (for packing multiple tensors into one buffer; 0 if the buffer holds only
            this tensor).

    Returns:
        output_tensor with all ranks' data written.
    """
    assert HAVE_TRITON, "Triton is required for multimem all-gather-v."
    assert input_tensor.ndim == 2 and output_tensor.ndim == 2, (
        f"input_tensor and output_tensor must be 2-D [tokens, hidden_size], "
        f"got input_tensor.shape={input_tensor.shape}, output_tensor.shape={output_tensor.shape}."
    )
    assert is_device_nvls_capable(
        input_tensor.device
    ), "multimem_all_gather_v requires a Hopper+ GPU with NVLink (SM >= 9)."
    assert (
        rank_token_offset.numel() == 1
        and rank_token_offset.dtype == torch.int32
        and rank_token_offset.is_cuda
    ), "rank_token_offset must be a scalar int32 CUDA tensor."

    hidden_size = input_tensor.shape[1]
    assert (
        input_tensor.shape[1] == output_tensor.shape[1]
    ), f"input and output hidden_size mismatch: {input_tensor.shape[1]} vs {output_tensor.shape[1]}"

    row_bytes = hidden_size * input_tensor.element_size()
    assert row_bytes % 8 == 0, (
        f"Row size ({hidden_size} elements × {input_tensor.element_size()} bytes) = "
        f"{row_bytes} bytes is not 8-byte aligned; cannot use NVLS."
    )
    bits = 128 if row_bytes % 16 == 0 else 64

    MAX_NUM_BLOCKS = kwargs.get("max_num_blocks", SYMM_MEM_KERNEL_CONFIG.max_num_blocks)
    MAX_BLOCK_SIZE = SYMM_MEM_KERNEL_CONFIG.max_block_size
    WARP_SIZE = SYMM_MEM_KERNEL_CONFIG.warp_size

    local_tokens = input_tensor.shape[0]
    numel_per_thread = bits // (input_tensor.element_size() * 8)
    numel_per_token = (hidden_size + numel_per_thread - 1) // numel_per_thread

    # BLOCK_SIZE must be a constexpr and >= numel_per_token; round up to next power of 2.
    block_size = min(triton.next_power_of_2(numel_per_token), MAX_BLOCK_SIZE)
    num_warps = max(1, block_size // WARP_SIZE)

    # All ranks launch the same fixed number of CTAs. CTAs with
    # pid >= ep_max_tokens exit immediately at kernel entry.
    num_blocks = min(per_rank_max_tokens, MAX_NUM_BLOCKS)

    _multimem_all_gather_v_kernel[(num_blocks, 1, 1)](
        input_tensor.data_ptr(),
        symm_mem_hdl.multicast_ptr,
        *barrier_ptrs(symm_mem_hdl),
        local_tokens=local_tokens,
        rank_token_offset_ptr=rank_token_offset,
        ep_max_tokens_ptr=ep_max_tokens,
        output_byte_offset=output_byte_offset,
        HIDDEN_SIZE=hidden_size,
        BLOCK_SIZE=block_size,
        NUMEL_PER_THREAD=numel_per_thread,
        BITS=bits,
        RANK=symm_mem_hdl.rank,
        WORLD_SIZE=symm_mem_hdl.world_size,
        num_warps=num_warps,
    )

    return output_tensor


def multimem_all_gatherv_3tensor(
    output_tensor_0: torch.Tensor,
    output_tensor_1: torch.Tensor,
    output_tensor_2: torch.Tensor,
    input_tensor_0: torch.Tensor,
    input_tensor_1: torch.Tensor,
    input_tensor_2: torch.Tensor,
    symm_mem_hdl_0: _SymmetricMemory,
    symm_mem_hdl_1: _SymmetricMemory,
    symm_mem_hdl_2: _SymmetricMemory,
    rank_token_offset: torch.Tensor,
    ep_max_tokens: torch.Tensor,
    per_rank_max_tokens: int,
    output_byte_offset_0: int = 0,
    output_byte_offset_1: int = 0,
    output_byte_offset_2: int = 0,
    sp_output: Optional[torch.Tensor] = None,
    sp_input: Optional[torch.Tensor] = None,
    sp_symm_mem_hdl: Optional[_SymmetricMemory] = None,
    **kwargs,
) -> tuple:
    """Variable-count multicast all-gather for three tensors in a single kernel launch.

    Gathers three independent [local_tokens, hidden_size_i] tensors from every EP rank
    into their respective output symmetric memory buffers in one fused kernel, sharing a
    single end-of-kernel barrier. This is more efficient than calling multimem_all_gather_v
    three times because the barrier cost (one per kernel) is paid only once.

    All three input tensors must share the same local_tokens dimension (i.e. the same
    number of token rows per rank). Each tensor may have a different hidden_size and dtype.
    The 128-bit or 64-bit NVLS path is selected independently per tensor based on row
    alignment.

    The barrier at the end of the kernel uses the barrier state of symm_mem_hdl_0. Since
    all three multicast stores complete before the barrier, a single sync covers all three
    tensors. All three handles must belong to the same EP group (identical rank/world_size).

    Args:
        output_tensor_0/1/2: symmetric memory buffers for each tensor,
            shape [global_tokens, hidden_size_i].
        input_tensor_0/1/2: this rank's local inputs, shape [local_tokens, hidden_size_i].
        symm_mem_hdl_0/1/2: symmetric memory handles for each output buffer.
            hdl_0's barrier state is used for the single end-of-kernel barrier.
        rank_token_offset: pre-allocated scalar int32 CUDA tensor. The dispatcher writes
            this rank's token offset (prefix sum over lower-ranked EP ranks) each step.
        ep_max_tokens: pre-allocated scalar int32 CUDA tensor. The dispatcher writes the
            maximum local_tokens across all EP ranks each step. CTAs with
            pid >= ep_max_tokens exit immediately — safe because all ranks agree.
        per_rank_max_tokens: static int set at model init. Determines the CTA grid size as
            min(per_rank_max_tokens, MAX_NUM_BLOCKS).
        output_byte_offset_0/1/2: byte offset of each tensor within its symmetric memory
            buffer (for packing multiple tensors into one buffer; 0 otherwise).
        sp_output, sp_input, sp_symm_mem_hdl: optionally, a sequence-parallel all-gather in
            the same kernel, behind the same single barrier: sp_input (local_tokens rows,
            16-byte rows) is written at row sp_symm_mem_hdl.rank * local_tokens of sp_output,
            the start of sp_symm_mem_hdl's symmetric buffer, on every rank of its group: what
            multimem_all_gather(sp_output, sp_input, sp_symm_mem_hdl) writes. Every rank of
            that group must also be in symm_mem_hdl_0's group, whose barrier then covers the
            writes.

    Returns:
        Tuple of (output_tensor_0, output_tensor_1, output_tensor_2) with all ranks'
        data written.
    """
    assert HAVE_TRITON, "Triton is required for multimem all-gather-v3."
    for i, (inp, out) in enumerate(
        zip(
            (input_tensor_0, input_tensor_1, input_tensor_2),
            (output_tensor_0, output_tensor_1, output_tensor_2),
        )
    ):
        assert inp.ndim == 2 and out.ndim == 2, (
            f"input_tensor_{i} and output_tensor_{i} must be 2-D [tokens, hidden_size], "
            f"got input_tensor_{i}.shape={inp.shape}, output_tensor_{i}.shape={out.shape}."
        )
        assert inp.shape[1] == out.shape[1], (
            f"input_tensor_{i} and output_tensor_{i} hidden_size mismatch: "
            f"{inp.shape[1]} vs {out.shape[1]}."
        )
    assert (
        input_tensor_0.shape[0] == input_tensor_1.shape[0] == input_tensor_2.shape[0]
    ), "All three input tensors must have the same local_tokens (first dimension)."
    assert is_device_nvls_capable(
        input_tensor_0.device
    ), "multimem_all_gatherv_3tensor requires a Hopper+ GPU with NVLink (SM >= 9)."
    assert (
        rank_token_offset.numel() == 1
        and rank_token_offset.dtype == torch.int32
        and rank_token_offset.is_cuda
    ), "rank_token_offset must be a scalar int32 CUDA tensor."
    assert (
        symm_mem_hdl_0.rank == symm_mem_hdl_1.rank == symm_mem_hdl_2.rank
    ), "All three symmetric memory handles must belong to the same EP group (rank mismatch)."
    assert (
        symm_mem_hdl_0.world_size == symm_mem_hdl_1.world_size == symm_mem_hdl_2.world_size
    ), "All three symmetric memory handles must belong to the same EP group (world_size mismatch)."

    MAX_NUM_BLOCKS = kwargs.get("max_num_blocks", SYMM_MEM_KERNEL_CONFIG.max_num_blocks)
    MAX_BLOCK_SIZE = SYMM_MEM_KERNEL_CONFIG.max_block_size
    WARP_SIZE = SYMM_MEM_KERNEL_CONFIG.warp_size

    local_tokens = input_tensor_0.shape[0]

    def _tensor_params(inp):
        hidden_size = inp.shape[1]
        row_bytes = hidden_size * inp.element_size()
        assert row_bytes % 8 == 0, (
            f"Row size ({hidden_size} elements × {inp.element_size()} bytes) = "
            f"{row_bytes} bytes is not 8-byte aligned; cannot use NVLS."
        )
        bits = 128 if row_bytes % 16 == 0 else 64
        numel_per_thread = bits // (inp.element_size() * 8)
        numel_per_token = (hidden_size + numel_per_thread - 1) // numel_per_thread
        block_size = min(triton.next_power_of_2(numel_per_token), MAX_BLOCK_SIZE)
        return hidden_size, bits, numel_per_thread, block_size

    hidden_size_0, bits_0, numel_per_thread_0, block_size_0 = _tensor_params(input_tensor_0)
    hidden_size_1, bits_1, numel_per_thread_1, block_size_1 = _tensor_params(input_tensor_1)
    hidden_size_2, bits_2, numel_per_thread_2, block_size_2 = _tensor_params(input_tensor_2)

    # Use the largest block size so all threads are occupied for at least one tensor;
    # smaller tensors mask out excess threads via a mask inside the kernel.
    block_size = max(block_size_0, block_size_1, block_size_2)
    sp_kwargs = {}
    if sp_input is not None:
        assert sp_input.is_contiguous() and sp_output.is_contiguous()
        assert sp_input.dtype == sp_output.dtype
        row_bytes = sp_input.numel() * sp_input.element_size() // local_tokens
        assert (
            sp_input.numel() % local_tokens == 0 and row_bytes % 16 == 0
        ), "the fused SP all-gather needs local_tokens rows of a 16-byte multiple"
        assert (
            sp_output.numel() == sp_input.numel() * sp_symm_mem_hdl.world_size
        ), "SP all-gather output numel must be exactly world_size * input numel"
        assert (
            sp_output.data_ptr() == sp_symm_mem_hdl.buffer_ptrs[sp_symm_mem_hdl.rank]
        ), "the SP all-gather output must start its symmetric buffer"
        assert sp_symm_mem_hdl.world_size <= symm_mem_hdl_0.world_size
        sp_kwargs = dict(
            sp_local_ptr=sp_input,
            sp_multicast_ptr=sp_symm_mem_hdl.multicast_ptr,
            sp_row_offset=sp_symm_mem_hdl.rank * local_tokens,
            SP_NUMEL_PER_TOKEN=row_bytes // 16,
        )
        block_size = max(block_size, min(triton.next_power_of_2(row_bytes // 16), MAX_BLOCK_SIZE))
    num_warps = max(1, block_size // WARP_SIZE)
    num_blocks = min(per_rank_max_tokens, MAX_NUM_BLOCKS)

    _multimem_all_gatherv_3tensor_kernel[(num_blocks, 1, 1)](
        input_tensor_0,
        symm_mem_hdl_0.multicast_ptr,
        output_byte_offset_0,
        input_tensor_1,
        symm_mem_hdl_1.multicast_ptr,
        output_byte_offset_1,
        input_tensor_2,
        symm_mem_hdl_2.multicast_ptr,
        output_byte_offset_2,
        *barrier_ptrs(symm_mem_hdl_0),
        local_tokens=local_tokens,
        rank_token_offset_ptr=rank_token_offset,
        ep_max_tokens_ptr=ep_max_tokens,
        HIDDEN_SIZE_0=hidden_size_0,
        HIDDEN_SIZE_1=hidden_size_1,
        HIDDEN_SIZE_2=hidden_size_2,
        BLOCK_SIZE=block_size,
        NUMEL_PER_THREAD_0=numel_per_thread_0,
        NUMEL_PER_THREAD_1=numel_per_thread_1,
        NUMEL_PER_THREAD_2=numel_per_thread_2,
        BITS_0=bits_0,
        BITS_1=bits_1,
        BITS_2=bits_2,
        RANK=symm_mem_hdl_0.rank,
        WORLD_SIZE=symm_mem_hdl_0.world_size,
        num_warps=num_warps,
        **sp_kwargs,
        **pdl_kwargs(),
    )

    return output_tensor_0, output_tensor_1, output_tensor_2
