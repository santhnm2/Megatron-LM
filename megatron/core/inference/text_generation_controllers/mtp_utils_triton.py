# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import functools
import math

import torch

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    from unittest.mock import MagicMock

    from megatron.core.utils import null_decorator

    triton = MagicMock()
    triton.jit = null_decorator
    tl = MagicMock()
    HAVE_TRITON = False


# ---------------------------------------------------------------------------
# Kernel 1: KV-cache rewind for speculative decoding
# ---------------------------------------------------------------------------
@triton.jit
def _rewind_kv_cache_kernel(
    # Per-request input (read-only)
    ACCEPTED_COUNTS_PTR,
    PREFILL_STATUS_PTR,
    # Per-request state (read-write, updated in-place)
    LAST_KV_BLOCK_OFFSET_PTR,
    KV_LENGTH_OFFSETS_PTR,
    KV_BLOCK_COUNTS_PTR,
    LAST_KV_BLOCK_ID_PTR,
    # 2-D table [N, max_blocks] (read-write)
    KV_BLOCK_IDS_PTR,
    # Per-request outputs
    BLOCKS_TO_RELEASE_PTR,
    REMOVE_MASK_PTR,
    # Strides / limits
    kv_block_ids_stride,
    max_blocks_minus_1,
    num_active_requests,
    # Compile-time constants
    NUM_SPEC_TOKENS: tl.constexpr,
    BLOCK_SIZE_TOKENS: tl.constexpr,
):
    """Rewind KV-cache bookkeeping for one request after speculative verification.

    Grid: may be padded beyond active requests for CUDA-graph compatibility.
    Each program handles exactly one request.  Programs with
    `pid >= num_active_requests` are padding and produce safe no-op outputs.
    """
    pid = tl.program_id(0)

    # Padding programs: write safe defaults and skip all state mutation.
    if pid >= num_active_requests:
        tl.store(BLOCKS_TO_RELEASE_PTR + pid, 0)
        tl.store(REMOVE_MASK_PTR + pid, False)
        return

    # --- Load per-request scalars ---
    accepted = tl.load(ACCEPTED_COUNTS_PTR + pid)
    prefill = tl.load(PREFILL_STATUS_PTR + pid)
    last_offset = tl.load(LAST_KV_BLOCK_OFFSET_PTR + pid)
    kv_length = tl.load(KV_LENGTH_OFFSETS_PTR + pid)
    block_count = tl.load(KV_BLOCK_COUNTS_PTR + pid)
    last_block_id = tl.load(LAST_KV_BLOCK_ID_PTR + pid)

    # --- Compute rewind (zero for prefill requests) ---
    num_to_rewind = tl.where(prefill == 1, 0, NUM_SPEC_TOKENS - accepted)
    diff = last_offset - num_to_rewind
    remove = diff < 0

    # Python-style modulo: ((diff % M) + M) % M  to handle negative diff
    new_offset = ((diff % BLOCK_SIZE_TOKENS) + BLOCK_SIZE_TOKENS) % BLOCK_SIZE_TOKENS
    tl.store(LAST_KV_BLOCK_OFFSET_PTR + pid, new_offset)
    tl.store(KV_LENGTH_OFFSETS_PTR + pid, kv_length - num_to_rewind)

    # Save current last block id (will be released by caller if remove is True)
    tl.store(BLOCKS_TO_RELEASE_PTR + pid, last_block_id)

    # Decrement block count when a block boundary was crossed
    new_block_count = tl.where(remove, block_count - 1, block_count)
    tl.store(KV_BLOCK_COUNTS_PTR + pid, new_block_count)

    # Gather previous block id from the 2-D table
    kv_row_base = pid.to(tl.int64) * kv_block_ids_stride
    prev_idx = tl.maximum(new_block_count - 1, 0)
    prev_block_id = tl.load(KV_BLOCK_IDS_PTR + kv_row_base + prev_idx)

    # Conditionally update last block id
    tl.store(LAST_KV_BLOCK_ID_PTR + pid, tl.where(remove, prev_block_id, last_block_id))

    # Clear released block entry via scatter
    scatter_idx = tl.minimum(new_block_count, max_blocks_minus_1)
    current_val = tl.load(KV_BLOCK_IDS_PTR + kv_row_base + scatter_idx)
    tl.store(KV_BLOCK_IDS_PTR + kv_row_base + scatter_idx, tl.where(remove, -1, current_val))

    # Output remove mask for the caller (to release blocks outside this kernel)
    tl.store(REMOVE_MASK_PTR + pid, remove)


def rewind_kv_cache(
    accepted_counts,
    prefill_status,
    last_kv_block_offset,
    kv_length_offsets,
    kv_block_counts,
    last_kv_block_id,
    kv_block_ids,
    num_speculative_tokens,
    block_size_tokens,
    num_active_requests=None,
):
    """Launch the KV-cache rewind Triton kernel.

    Args:
        num_active_requests: Number of real (non-padding) requests. When the
            grid is padded beyond this count, the kernel skips padding
            programs so stale data in padding slots cannot corrupt
            bookkeeping.  Defaults to `accepted_counts.shape[0]` (no
            padding).

    Returns:
        (blocks_to_release, remove_mask) — same semantics as the original
        torch.compile'd `_rewind_kv_cache` (KV-cache portion only; Mamba
        state updates are handled separately by the caller).
    """
    N = accepted_counts.shape[0]
    if num_active_requests is None:
        num_active_requests = N
    if N == 0:
        return (
            torch.empty(0, device=accepted_counts.device, dtype=last_kv_block_id.dtype),
            torch.empty(0, device=accepted_counts.device, dtype=torch.bool),
        )

    blocks_to_release = torch.empty_like(last_kv_block_id)
    remove_mask = torch.empty(N, device=accepted_counts.device, dtype=torch.bool)

    _rewind_kv_cache_kernel[(N,)](
        accepted_counts,
        prefill_status,
        last_kv_block_offset,
        kv_length_offsets,
        kv_block_counts,
        last_kv_block_id,
        kv_block_ids,
        blocks_to_release,
        remove_mask,
        kv_block_ids_stride=kv_block_ids.stride(0),
        max_blocks_minus_1=kv_block_ids.shape[1] - 1,
        num_active_requests=num_active_requests,
        NUM_SPEC_TOKENS=num_speculative_tokens,
        BLOCK_SIZE_TOKENS=block_size_tokens,
    )
    return blocks_to_release, remove_mask


# ---------------------------------------------------------------------------
# Kernel 2: Verify speculative tokens
# ---------------------------------------------------------------------------
@triton.jit
def _verify_speculative_tokens_kernel(
    INPUT_TOKENS_PTR,
    OUTPUT_TOKENS_PTR,
    # Outputs
    ACCEPTED_MASK_PTR,
    LAST_ONE_INDICES_PTR,
    # Runtime scalars
    num_decode_requests,
    decode_len,
    # Compile-time constants
    STRIDE: tl.constexpr,  # num_speculative_tokens + 1
    BLOCK_SIZE: tl.constexpr,  # next_power_of_2(STRIDE)
):
    """Verify speculative tokens for one request.

    Grid: (active_request_count,)
    Programs 0..num_decode_requests-1 handle decode requests.
    Programs num_decode_requests..end handle prefill requests.
    """
    pid = tl.program_id(0)

    if pid < num_decode_requests:
        base = pid * STRIDE
        offsets = tl.arange(0, BLOCK_SIZE)
        valid = offsets < STRIDE

        input_toks = tl.load(INPUT_TOKENS_PTR + base + offsets, mask=valid, other=0)

        # Build shifted output: shifted[i] = output[i-1].
        # Position 0 uses a dummy load (always accepted regardless).
        safe_shifted = tl.where(offsets > 0, offsets - 1, 0)
        shifted_output = tl.load(OUTPUT_TOKENS_PTR + base + safe_shifted, mask=valid, other=0)

        # First token is always accepted; rest must match shifted output.
        match = tl.where(offsets == 0, 1, (input_toks == shifted_output).to(tl.int32))
        match = tl.where(valid, match, 0)

        # Consecutive acceptance via cumulative-sum trick:
        # accepted[i] iff cumsum(match)[i] == i + 1
        cumsum = tl.cumsum(match, axis=0)
        accepted = (cumsum == (offsets + 1)) & valid

        tl.store(ACCEPTED_MASK_PTR + base + offsets, accepted, mask=valid)

        accepted_count = tl.sum(accepted.to(tl.int32))
        tl.store(LAST_ONE_INDICES_PTR + pid, (base + accepted_count - 1).to(tl.int64))
    else:
        # Prefill request — single token, always accepted
        prefill_idx = decode_len + (pid - num_decode_requests)
        tl.store(ACCEPTED_MASK_PTR + prefill_idx, 1)
        tl.store(LAST_ONE_INDICES_PTR + pid, prefill_idx.to(tl.int64))


def verify_speculative_tokens(
    input_tokens, output_tokens, num_decode_requests, num_prefill_requests, num_speculative_tokens
):
    """Launch the speculative-token verification Triton kernel.

    Returns:
        (last_one_indices, accepted_tokens_mask, input_tokens)
        matching the original `_verify_speculative_tokens` signature.
    """
    if input_tokens.ndim == 2:
        input_tokens = input_tokens.squeeze(0)

    device = input_tokens.device
    active_request_count = num_decode_requests + num_prefill_requests
    stride = num_speculative_tokens + 1
    decode_len = num_decode_requests * stride

    accepted_tokens_mask = torch.zeros_like(input_tokens, dtype=torch.bool)
    last_one_indices = torch.full((active_request_count,), -1, device=device, dtype=torch.long)

    if active_request_count > 0:
        block_size = triton.next_power_of_2(stride)
        _verify_speculative_tokens_kernel[(active_request_count,)](
            input_tokens,
            output_tokens,
            accepted_tokens_mask,
            last_one_indices,
            num_decode_requests=num_decode_requests,
            decode_len=decode_len,
            STRIDE=stride,
            BLOCK_SIZE=block_size,
        )

    return last_one_indices, accepted_tokens_mask, input_tokens


# ---------------------------------------------------------------------------
# Kernel 3: Prepare speculative tokens for next forward pass
# ---------------------------------------------------------------------------
@triton.jit
def _prepare_next_forward_pass_kernel(
    OUTPUT_TOKENS_PTR,
    REQUIRED_LOGIT_INDICES_PTR,
    LAST_ONE_INDICES_PTR,
    INPUT_TOKENS_PTR,
    ACCEPTED_MASK_PTR,
    # Outputs
    SAMPLED_TOKENS_OUT_PTR,
    LAST_ACCEPTED_SEQ_OUT_PTR,
    ACCEPTED_TOKENS_OUT_PTR,
    ACCEPTED_COUNTS_OUT_PTR,
    # Strides
    accepted_tokens_out_stride,
    # Runtime scalars
    num_decode_requests,
    # Compile-time constants
    STRIDE: tl.constexpr,  # num_speculative_tokens + 1
    NUM_SPEC_TOKENS: tl.constexpr,
    SPEC_BLOCK_SIZE: tl.constexpr,  # next_power_of_2(NUM_SPEC_TOKENS)
):
    """Gather final tokens and extract accepted speculative tokens per request.

    Grid: (active_request_count,)
    """
    pid = tl.program_id(0)

    # --- Gather final sampled token and sequence index for every request ---
    idx = tl.load(LAST_ONE_INDICES_PTR + pid)
    tl.store(SAMPLED_TOKENS_OUT_PTR + pid, tl.load(OUTPUT_TOKENS_PTR + idx))
    tl.store(LAST_ACCEPTED_SEQ_OUT_PTR + pid, tl.load(REQUIRED_LOGIT_INDICES_PTR + idx))

    # --- For decode requests: extract accepted tokens and count ---
    if pid < num_decode_requests:
        base = pid * STRIDE
        spec_offsets = tl.arange(0, SPEC_BLOCK_SIZE)
        spec_valid = spec_offsets < NUM_SPEC_TOKENS
        token_positions = base + 1 + spec_offsets  # skip first (base) token

        tokens = tl.load(INPUT_TOKENS_PTR + token_positions, mask=spec_valid, other=0)
        mask_val = tl.load(ACCEPTED_MASK_PTR + token_positions, mask=spec_valid, other=0)
        accepted = mask_val != 0

        result = tl.where(accepted & spec_valid, tokens, -1)

        out_base = pid.to(tl.int64) * accepted_tokens_out_stride
        tl.store(ACCEPTED_TOKENS_OUT_PTR + out_base + spec_offsets, result, mask=spec_valid)

        count = tl.sum((accepted & spec_valid).to(tl.int64))
        tl.store(ACCEPTED_COUNTS_OUT_PTR + pid, count)
    else:
        spec_offsets = tl.arange(0, SPEC_BLOCK_SIZE)
        spec_valid = spec_offsets < NUM_SPEC_TOKENS
        out_base = pid.to(tl.int64) * accepted_tokens_out_stride
        tl.store(ACCEPTED_TOKENS_OUT_PTR + out_base + spec_offsets, -1, mask=spec_valid)
        tl.store(ACCEPTED_COUNTS_OUT_PTR + pid, 0)


def prepare_next_forward_pass(
    num_decode_requests,
    output_tokens,
    required_logit_indices,
    last_one_indices,
    accepted_tokens_mask,
    input_tokens,
    sampled_tokens_buf,
    last_accepted_seq_buf,
    accepted_tokens_per_request,
    accepted_token_counts,
    num_speculative_tokens,
):
    """Launch the prepare-next-forward-pass Triton kernel.

    Writes results into the pre-allocated buffers provided by the caller.
    """
    active_request_count = last_one_indices.shape[0]
    if active_request_count == 0:
        return

    stride = num_speculative_tokens + 1
    spec_block_size = triton.next_power_of_2(num_speculative_tokens)

    _prepare_next_forward_pass_kernel[(active_request_count,)](
        output_tokens,
        required_logit_indices,
        last_one_indices,
        input_tokens,
        accepted_tokens_mask,
        sampled_tokens_buf,
        last_accepted_seq_buf,
        accepted_tokens_per_request,
        accepted_token_counts,
        accepted_tokens_out_stride=accepted_tokens_per_request.stride(0),
        num_decode_requests=num_decode_requests,
        STRIDE=stride,
        NUM_SPEC_TOKENS=num_speculative_tokens,
        SPEC_BLOCK_SIZE=spec_block_size,
    )


# ---------------------------------------------------------------------------
# Kernel 4: Mamba state selective copy (eliminates temporary allocations)
# ---------------------------------------------------------------------------
@triton.jit
def _mamba_state_selective_copy_kernel(
    # Source: intermediate states  [L, M, S+1, *state_shape]
    SRC_PTR,
    # Destination: current states  [L, M, *state_shape]
    DST_PTR,
    # Per-request index arrays
    PREFILL_STATUS_PTR,  # [N] 0=decode, 1=prefill
    STATE_IDX_PTR,  # [N] maps request → mamba state slot
    ACCEPTED_PTR,  # [N] accepted token index per request
    # Strides (in elements)
    src_stride_layer,
    src_stride_slot,
    src_stride_spec,
    dst_stride_layer,
    dst_stride_slot,
    # Data size
    STATE_SIZE,
    # Compile-time
    BLOCK_SIZE: tl.constexpr,
):
    """Copy intermediate Mamba state to current state for decode requests.

    Grid: (N, L, num_chunks)
      - dim 0: active request index
      - dim 1: mamba layer index
      - dim 2: chunk of the flattened state vector

    No-op for prefill requests.
    """
    pid_req = tl.program_id(0)
    pid_layer = tl.program_id(1)
    pid_chunk = tl.program_id(2)

    # Skip prefill requests immediately.
    prefill = tl.load(PREFILL_STATUS_PTR + pid_req)
    if prefill == 1:
        return

    state_idx = tl.load(STATE_IDX_PTR + pid_req).to(tl.int64)
    accepted = tl.load(ACCEPTED_PTR + pid_req).to(tl.int64)

    chunk_start = pid_chunk * BLOCK_SIZE
    offsets = tl.arange(0, BLOCK_SIZE)
    elem_offsets = chunk_start + offsets
    mask = elem_offsets < STATE_SIZE

    src_base = (
        pid_layer.to(tl.int64) * src_stride_layer
        + state_idx * src_stride_slot
        + accepted * src_stride_spec
    )
    dst_base = pid_layer.to(tl.int64) * dst_stride_layer + state_idx * dst_stride_slot

    data = tl.load(SRC_PTR + src_base + elem_offsets, mask=mask)
    tl.store(DST_PTR + dst_base + elem_offsets, data, mask=mask)


def mamba_state_selective_copy(
    intermediate_states, current_states, prefill_status, state_idx, accepted_counts, num_layers
):
    """Copy accepted intermediate Mamba states to current states in-place.

    For each decode request, copies
    `intermediate[layer, slot, accepted_count, ...]` →
    `current[layer, slot, ...]` for every Mamba layer.

    Args:
        intermediate_states: `(L, M, S+1, *state_shape)` — intermediate buffer.
        current_states: `(L, M, *state_shape)` — current state buffer (updated in-place).
        prefill_status: `(N,)` int tensor — 0 for decode, 1 for prefill.
        state_idx: `(N,)` int tensor — mamba state slot index per request.
        accepted_counts: `(N,)` int tensor — accepted token index per request.
        num_layers: number of Mamba layers (first dim of the state tensors).
    """
    N = prefill_status.shape[0]
    if N == 0:
        return

    # The state vector to copy per (layer, request) is the product of all
    # trailing dimensions after the speculative-token axis.
    # intermediate shape: (L, M, S+1, *state_shape) → state_size = prod(state_shape)
    state_size = math.prod(intermediate_states.shape[3:])

    BLOCK_SIZE = 1024
    num_chunks = triton.cdiv(state_size, BLOCK_SIZE)
    grid = (N, num_layers, num_chunks)

    _mamba_state_selective_copy_kernel[grid](
        intermediate_states,
        current_states,
        prefill_status,
        state_idx,
        accepted_counts,
        src_stride_layer=intermediate_states.stride(0),
        src_stride_slot=intermediate_states.stride(1),
        src_stride_spec=intermediate_states.stride(2),
        dst_stride_layer=current_states.stride(0),
        dst_stride_slot=current_states.stride(1),
        STATE_SIZE=state_size,
        BLOCK_SIZE=BLOCK_SIZE,
    )


# ---------------------------------------------------------------------------
# Kernel 5: Per-depth attention metadata for the MTP draft loop
# ---------------------------------------------------------------------------
@triton.jit
def _mtp_draft_step_metadata_kernel(
    # Draft-loop state (read-only)
    OFFSETS_PTR,
    SRC_BLOCK_TABLE_PTR,
    # Per-token KV write maps
    TOKEN_TO_BLOCK_IDX_PTR,
    TOKEN_TO_LOCAL_POS_PTR,
    TOKEN_TO_REQUEST_IDX_PTR,
    TOKEN_TO_POS_IN_REQUEST_PTR,
    TOKEN_TO_POS_IDS_PTR,
    # Per-request length staging
    STAGED_QUERY_LENGTHS_PTR,
    STAGED_KV_LENGTHS_PTR,
    # Per-request MHA read metadata
    MHA_QUERY_LENGTHS_PTR,
    MHA_CU_QUERY_PTR,
    MHA_KV_LENGTHS_PTR,
    MHA_CU_KV_PTR,
    MHA_BLOCK_TABLE_PTR,
    # Active request count on the GPU (read when ACTIVE_FROM_PTR)
    ACTIVE_COUNT_PTR,
    # FlashInfer DSA decode-rows plan (written when WRITE_DSA_PLAN)
    DSA_DECODE_REQUESTS_PTR,
    DSA_DECODE_LENGTHS_PTR,
    DSA_PAGE_TABLE_PTR,
    # Strides / limits
    src_block_table_stride,
    mha_block_table_stride,
    dsa_page_table_stride,
    num_block_columns,
    active_request_count,
    padded_count,
    dummy_block_idx,
    # Compile-time constants
    ACTIVE_FROM_PTR: tl.constexpr,  # read the active request count from ACTIVE_COUNT_PTR
    BLOCK_SIZE_TOKENS: tl.constexpr,
    BLOCK_R: tl.constexpr,  # request slots per program
    BLOCK_C: tl.constexpr,  # block-table columns per program
    SCAN_BLOCK: tl.constexpr,  # request slots per step of the cumulative-length scan
    WRITE_DSA_PLAN: tl.constexpr,  # also stage the FlashInfer DSA decode-rows plan
    DSA_PAGES_PER_BLOCK: tl.constexpr,  # FlashInfer 64-key pages per KV block
):
    """Write one draft depth's KV write maps and MHA read metadata.

    Grid: (cdiv(padded_count, BLOCK_R), cdiv(num_block_columns, BLOCK_C)), so the work per
    program is bounded by BLOCK_R x BLOCK_C whatever the batch and table width.
    - Program (r, c) copies its tile of the block table.
    - Programs (r, 0) also write the per-token maps and per-request lengths of their slots.
    - Program (0, 0) also writes the cumulative lengths, which span every slot, scanning them
      SCAN_BLOCK at a time with a running total.

    Each of the first `active_request_count` slots writes one token at its MTP position P (from
    OFFSETS) and attends over P + 1 keys. Slots in [active_request_count, padded_count) are
    padding: their tokens go to the dummy block and their requests get zero lengths and a -1
    block table.

    With WRITE_DSA_PLAN, also stage the FlashInfer DSA all-decode-path plan of the depth (what
    `FlashInferDSAMetadata.stage_decode_rows` stages for the real slots): row r reads the first
    P + 1 keys of block-table row r, padding rows read none, and the page table maps every
    block of a real request (unused -1 entries and padding requests: the dummy block) to its
    DSA_PAGES_PER_BLOCK 64-key pages.
    """
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    if ACTIVE_FROM_PTR:
        n_active = tl.load(ACTIVE_COUNT_PTR).to(tl.int32)
    else:
        n_active = tl.full([], 0, tl.int32) + active_request_count
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    real = rows < n_active
    padded = rows < padded_count

    # --- Block table tile: real rows copy the draft loop's table, padding rows get -1 ---
    cols = (pid_c * BLOCK_C + tl.arange(0, BLOCK_C))[None, :]
    col_mask = cols < num_block_columns
    real_2d = real[:, None]
    values = tl.load(
        SRC_BLOCK_TABLE_PTR + rows.to(tl.int64)[:, None] * src_block_table_stride + cols,
        mask=real_2d & col_mask,
        other=0,
    )
    if WRITE_DSA_PLAN:
        # Pages of every block a real row reads; -1 entries and padding requests: the dummy
        # block's.
        blocks = tl.where(real_2d & (values >= 0), values, dummy_block_idx)
        page_ptrs = (
            DSA_PAGE_TABLE_PTR
            + rows.to(tl.int64)[:, None] * dsa_page_table_stride
            + cols * DSA_PAGES_PER_BLOCK
        )
        for page in tl.static_range(DSA_PAGES_PER_BLOCK):
            tl.store(
                page_ptrs + page,
                (blocks * DSA_PAGES_PER_BLOCK + page).to(DSA_PAGE_TABLE_PTR.dtype.element_ty),
                mask=padded[:, None] & col_mask,
            )
    values = tl.where(real_2d, values, -1)
    tl.store(
        MHA_BLOCK_TABLE_PTR + rows.to(tl.int64)[:, None] * mha_block_table_stride + cols,
        values.to(MHA_BLOCK_TABLE_PTR.dtype.element_ty),
        mask=padded[:, None] & col_mask,
    )

    if pid_c == 0:
        # --- Per-token KV write maps (one token per request) ---
        positions = tl.load(OFFSETS_PTR + rows, mask=real, other=0)
        block_col = positions // BLOCK_SIZE_TOKENS
        destinations = tl.load(
            SRC_BLOCK_TABLE_PTR + rows.to(tl.int64) * src_block_table_stride + block_col,
            mask=real,
            other=0,
        )
        block_idx = tl.where(real, destinations.to(tl.int64), dummy_block_idx)
        tl.store(TOKEN_TO_BLOCK_IDX_PTR + rows, block_idx, mask=padded)
        local_pos = tl.where(real, positions % BLOCK_SIZE_TOKENS, 0)
        tl.store(TOKEN_TO_LOCAL_POS_PTR + rows, local_pos, mask=padded)
        tl.store(TOKEN_TO_REQUEST_IDX_PTR + rows, rows, mask=real)
        tl.store(TOKEN_TO_POS_IN_REQUEST_PTR + rows, positions, mask=real)
        tl.store(TOKEN_TO_POS_IDS_PTR + rows, positions.to(tl.int64), mask=real)

        # --- Per-request lengths: query_length = 1, kv_length = P + 1 (write-then-attend) ---
        query_lengths = tl.where(real, 1, 0)
        kv_lengths = tl.where(real, positions + 1, 0)
        tl.store(STAGED_QUERY_LENGTHS_PTR + rows, query_lengths, mask=real)
        tl.store(STAGED_KV_LENGTHS_PTR + rows, kv_lengths, mask=real)
        tl.store(MHA_QUERY_LENGTHS_PTR + rows, query_lengths, mask=padded)
        tl.store(MHA_KV_LENGTHS_PTR + rows, kv_lengths, mask=padded)
        if WRITE_DSA_PLAN:
            # --- DSA decode rows: one per slot, reading its request's first P + 1 keys ---
            tl.store(DSA_DECODE_REQUESTS_PTR + rows, tl.where(real, rows, 0), mask=padded)
            tl.store(DSA_DECODE_LENGTHS_PTR + rows, kv_lengths, mask=padded)

    if (pid_r == 0) & (pid_c == 0):
        # --- Cumulative lengths: entry 0 is 0, entry r + 1 sums slots 0..r. Padding slots add
        # zero, so they repeat the last real total. ---
        tl.store(MHA_CU_QUERY_PTR, 0)
        tl.store(MHA_CU_KV_PTR, 0)
        query_total = 0
        kv_total = 0
        for scan_start in range(0, padded_count, SCAN_BLOCK):
            scan_rows = scan_start + tl.arange(0, SCAN_BLOCK)
            scan_real = scan_rows < n_active
            scan_padded = scan_rows < padded_count
            scan_positions = tl.load(OFFSETS_PTR + scan_rows, mask=scan_real, other=0)
            scan_query = tl.where(scan_real, 1, 0)
            scan_kv = tl.where(scan_real, scan_positions + 1, 0)
            tl.store(
                MHA_CU_QUERY_PTR + 1 + scan_rows,
                query_total + tl.cumsum(scan_query, axis=0),
                mask=scan_padded,
            )
            tl.store(
                MHA_CU_KV_PTR + 1 + scan_rows,
                kv_total + tl.cumsum(scan_kv, axis=0),
                mask=scan_padded,
            )
            query_total += tl.sum(scan_query, axis=0)
            kv_total += tl.sum(scan_kv, axis=0)


# Tile sizes of the draft-step metadata kernel. The block-table tile is at most
# _DRAFT_META_MAX_TILE elements, at most _DRAFT_META_MAX_COLS columns wide, so no program's work
# grows with the batch or the table width; the cumulative-length scan steps
# _DRAFT_META_SCAN_BLOCK slots at a time.
_DRAFT_META_MAX_COLS = 128
_DRAFT_META_MAX_TILE = 4096
_DRAFT_META_SCAN_BLOCK = 1024


@functools.lru_cache(maxsize=None)
def _draft_step_metadata_launch_config(padded_count, num_block_columns):
    """Return (grid, BLOCK_R, BLOCK_C, SCAN_BLOCK) for `_mtp_draft_step_metadata_kernel`.

    Cached: it depends only on the two sizes, and the launch sits on the host's critical path
    once per draft depth.
    """
    block_c = min(triton.next_power_of_2(max(num_block_columns, 1)), _DRAFT_META_MAX_COLS)
    block_r = min(triton.next_power_of_2(padded_count), _DRAFT_META_MAX_TILE // block_c)
    scan_block = min(triton.next_power_of_2(padded_count), _DRAFT_META_SCAN_BLOCK)
    grid = (triton.cdiv(padded_count, block_r), triton.cdiv(max(num_block_columns, 1), block_c))
    return grid, block_r, block_c, scan_block


def mtp_draft_step_metadata(
    gpu_view,
    offsets,
    block_table,
    staged_query_lengths,
    staged_kv_lengths,
    active_request_count,
    padded_count,
    block_size_tokens,
    dummy_block_idx,
    active_count_gpu=None,
    dsa_plan=None,
):
    """Launch the per-depth MTP draft metadata kernel.

    Writes exactly what `MTPMetadata.stage_decode_lengths`, `write_token_maps` and
    `write_mha_metadata` write for one draft depth, in a single launch and without host
    syncs. The grid depends only on `padded_count` and the block-table width, so a launch is
    graph-safe for a fixed padded batch.

    Args:
        gpu_view: `ContextGPUView` whose token maps and `mha_*` buffers are written.
        offsets: `(>=active_request_count,)` int32 MTP write position per request. Must be
            non-negative.
        block_table: `(>=active_request_count, num_block_columns)` draft-loop block table.
        staged_query_lengths, staged_kv_lengths: `(>=active_request_count,)` int32 staging
            buffers, written with the per-request query and KV lengths.
        active_request_count: Requests that draft this depth.
        padded_count: Request (and token) slots the forward launches over, including padding.
        block_size_tokens: KV block size, in tokens.
        dummy_block_idx: Scratch block that padding tokens write to.
        active_count_gpu: Optional `(1,)` int64 GPU tensor holding the active request count,
            read in place of `active_request_count` so one CUDA-graph capture serves every
            count.
        dsa_plan: Optional `(decode_requests, decode_lengths, page_table, pages_per_block)` of
            a FlashInfer DSA plan (`FlashInferDSAMetadata.decode_rows_targets`), staged with
            one decode row per slot (see the kernel).
    """
    if padded_count == 0:
        return
    assert active_request_count <= padded_count
    num_block_columns = gpu_view.mha_block_table.shape[1]
    assert block_table.shape[1] == num_block_columns

    grid, block_r, block_c, scan_block = _draft_step_metadata_launch_config(
        padded_count, num_block_columns
    )
    dsa_requests, dsa_lengths, dsa_page_table, dsa_pages_per_block = _dsa_plan_args(
        dsa_plan, padded_count, padded_count, num_block_columns, offsets
    )
    _mtp_draft_step_metadata_kernel[grid](
        offsets,
        block_table,
        gpu_view.token_to_block_idx,
        gpu_view.token_to_local_position_within_kv_block,
        gpu_view.token_to_request_idx,
        gpu_view.token_to_position_in_request,
        gpu_view.token_to_pos_ids,
        staged_query_lengths,
        staged_kv_lengths,
        gpu_view.mha_query_lengths,
        gpu_view.mha_cu_query_seq_lengths,
        gpu_view.mha_kv_seq_lengths,
        gpu_view.mha_cu_kv_seq_lengths,
        gpu_view.mha_block_table,
        active_count_gpu if active_count_gpu is not None else offsets,
        dsa_requests,
        dsa_lengths,
        dsa_page_table,
        src_block_table_stride=block_table.stride(0),
        mha_block_table_stride=gpu_view.mha_block_table.stride(0),
        dsa_page_table_stride=dsa_page_table.stride(0),
        num_block_columns=num_block_columns,
        active_request_count=active_request_count,
        padded_count=padded_count,
        dummy_block_idx=dummy_block_idx,
        ACTIVE_FROM_PTR=active_count_gpu is not None,
        BLOCK_SIZE_TOKENS=block_size_tokens,
        BLOCK_R=block_r,
        BLOCK_C=block_c,
        SCAN_BLOCK=scan_block,
        WRITE_DSA_PLAN=dsa_plan is not None,
        DSA_PAGES_PER_BLOCK=dsa_pages_per_block,
    )


def _dsa_plan_args(dsa_plan, padded_rows, padded_requests, num_block_columns, placeholder):
    """Kernel arguments of an optional FlashInfer DSA decode-rows plan: (decode_requests,
    decode_lengths, page_table, pages_per_block), with unread placeholders when there is none."""
    if dsa_plan is None:
        return placeholder, placeholder, placeholder.view(1, -1), 1
    requests, lengths, page_table, pages_per_block = dsa_plan
    assert padded_rows <= min(requests.numel(), lengths.numel())
    assert padded_requests <= page_table.shape[0]
    assert num_block_columns * pages_per_block <= page_table.shape[1]
    assert page_table.stride(1) == 1
    return requests, lengths, page_table, pages_per_block


# ---------------------------------------------------------------------------
# Kernel 6: Attention metadata for the fixed-shape fused MTP commit + draft-0 forward
# ---------------------------------------------------------------------------
@triton.jit
def _mtp_commit_step_metadata_kernel(
    # Per-request input (read-only)
    ACCEPTED_COUNTS_PTR,
    BASE_POSITIONS_PTR,
    SRC_BLOCK_TABLE_PTR,
    # Per-token KV write maps
    TOKEN_TO_BLOCK_IDX_PTR,
    TOKEN_TO_LOCAL_POS_PTR,
    TOKEN_TO_REQUEST_IDX_PTR,
    TOKEN_TO_POS_IN_REQUEST_PTR,
    TOKEN_TO_POS_IDS_PTR,
    # Per-request MHA read metadata
    MHA_QUERY_LENGTHS_PTR,
    MHA_CU_QUERY_PTR,
    MHA_KV_LENGTHS_PTR,
    MHA_CU_KV_PTR,
    MHA_BLOCK_TABLE_PTR,
    # Active request count on the GPU (read when ACTIVE_FROM_PTR)
    ACTIVE_COUNT_PTR,
    # Main-decode-only outputs (see MAIN_DECODE)
    REQUEST_KV_OFFSETS_PTR,
    # FlashInfer DSA plan (see WRITE_DSA_LENGTHS and WRITE_DSA_PLAN)
    DSA_DECODE_LENGTHS_PTR,
    DSA_DECODE_REQUESTS_PTR,
    DSA_PAGE_TABLE_PTR,
    # Strides / limits
    src_block_table_stride,
    mha_block_table_stride,
    dsa_page_table_stride,
    num_block_columns,
    active_request_count,
    padded_count,
    dummy_block_idx,
    # Compile-time constants
    ACTIVE_FROM_PTR: tl.constexpr,  # read the active request count from ACTIVE_COUNT_PTR
    SLOTS: tl.constexpr,  # num_speculative_tokens + 1: rows per request
    BLOCK_SIZE_TOKENS: tl.constexpr,
    BLOCK_R: tl.constexpr,  # request slots per program
    BLOCK_S: tl.constexpr,  # next_power_of_2(SLOTS)
    BLOCK_C: tl.constexpr,  # block-table columns per program
    SCAN_BLOCK: tl.constexpr,  # request slots per step of the cumulative-length scan
    MAIN_DECODE: tl.constexpr,  # lay out the main decode forward instead of the MTP commit pass
    WRITE_DSA_LENGTHS: tl.constexpr,  # MAIN_DECODE only: also write the DSA decode-row lengths
    WRITE_DSA_PLAN: tl.constexpr,  # MTP commit only: also stage the DSA decode-rows plan
    DSA_PAGES_PER_BLOCK: tl.constexpr,  # FlashInfer 64-key pages per KV block
):
    """Write the fixed-shape metadata of the fused commit + draft-0 MTP forward of a decode step.

    With MAIN_DECODE, write instead the metadata of the main model's decode forward that verifies
    the drafts: request r's SLOTS rows are its base token and drafts at positions base_r + j, all
    written, attending over base_r + SLOTS keys (ACCEPTED_COUNTS is not read). Only the real
    requests' token maps and lengths are written; padding tokens and the block table keep the
    values the step's bookkeeping transfer published (the table is read, not copied: the grid
    has one column of programs). Real requests also store base_r into REQUEST_KV_OFFSETS and,
    with WRITE_DSA_LENGTHS, the causal key count base_r + j + 1 of each row into the FlashInfer
    DSA plan's decode lengths.

    Request r owns token rows r*SLOTS .. r*SLOTS+SLOTS-1, with SLOTS = num_speculative_tokens + 1.
    Request r accepted a_r drafts (a_r < SLOTS), so its run starts at MTP position
    `start_r = base_r - 1 - a_r`. Slots j < a_r refresh the accepted drafts' positions
    start_r + j (the commit rows), slot a_r writes the depth-0 draft entry at start_r + a_r =
    base_r - 1, and slots past a_r write the dummy block. Every real request attends with SLOTS
    query rows over `start_r + SLOTS` keys, so causal (bottom-right aligned) masking lets slot j
    see keys up to start_r + j; slot a_r therefore sees exactly the `base_r` keys of a one-row
    draft depth 0. Requests at or past active_request_count are padding: dummy-block writes and
    zero lengths. Block-table entries that are padding or unused (-1) read the dummy block, as
    on the main path: the decode kernel treats -1 as a page index.

    With WRITE_DSA_PLAN, also stage the FlashInfer DSA all-decode-path plan of the forward (what
    `FlashInferDSAMetadata.stage_decode_rows` stages for the real requests' draft-0 rows): the
    draft-0 row (slot a_r) of a real request reads its first start_r + a_r + 1 = base_r keys
    (the MHA kernel's causal bound); every other row reads none, as padding rows do, so the
    indexer scores one row per request. Only the draft-0 rows' outputs are kept, and the commit
    rows' KV and indexer-key writes do not read the plan. The page table maps each request's
    (dummy-mapped) blocks to their DSA_PAGES_PER_BLOCK 64-key pages.

    Grid: (cdiv(padded_count, BLOCK_R), cdiv(num_block_columns, BLOCK_C)), so the work per
    program is bounded whatever the batch and table width.
    - Program (r, c) copies its tile of the block table.
    - Programs (r, 0) also write the per-token maps and per-request lengths of their requests.
    - Program (0, 0) also writes the cumulative lengths, which span every request, scanning them
      SCAN_BLOCK at a time with a running total.
    """
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    if ACTIVE_FROM_PTR:
        n_active = tl.load(ACTIVE_COUNT_PTR).to(tl.int32)
    else:
        n_active = tl.full([], 0, tl.int32) + active_request_count
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    real = rows < n_active
    padded = rows < padded_count

    if not MAIN_DECODE:
        # --- Block table tile: real rows copy the source table; padding rows and unused (-1)
        # entries point at the dummy block ---
        cols = (pid_c * BLOCK_C + tl.arange(0, BLOCK_C))[None, :]
        col_mask = cols < num_block_columns
        real_2d = real[:, None]
        values = tl.load(
            SRC_BLOCK_TABLE_PTR + rows.to(tl.int64)[:, None] * src_block_table_stride + cols,
            mask=real_2d & col_mask,
            other=0,
        )
        values = tl.where(real_2d & (values >= 0), values, dummy_block_idx)
        tl.store(
            MHA_BLOCK_TABLE_PTR + rows.to(tl.int64)[:, None] * mha_block_table_stride + cols,
            values.to(MHA_BLOCK_TABLE_PTR.dtype.element_ty),
            mask=padded[:, None] & col_mask,
        )
        if WRITE_DSA_PLAN:
            page_ptrs = (
                DSA_PAGE_TABLE_PTR
                + rows.to(tl.int64)[:, None] * dsa_page_table_stride
                + cols * DSA_PAGES_PER_BLOCK
            )
            for page in tl.static_range(DSA_PAGES_PER_BLOCK):
                tl.store(
                    page_ptrs + page,
                    (values * DSA_PAGES_PER_BLOCK + page).to(DSA_PAGE_TABLE_PTR.dtype.element_ty),
                    mask=padded[:, None] & col_mask,
                )

    if pid_c == 0:
        base = tl.load(BASE_POSITIONS_PTR + rows, mask=real, other=1).to(tl.int32)
        if MAIN_DECODE:
            starts = base
            tl.store(REQUEST_KV_OFFSETS_PTR + rows, starts, mask=real)
        else:
            accepted = tl.load(ACCEPTED_COUNTS_PTR + rows, mask=real, other=0).to(tl.int32)
            starts = base - 1 - accepted

        # --- Per-token KV write maps ---
        slots = tl.arange(0, BLOCK_S)
        slot_in_range = (slots < SLOTS)[None, :]
        tokens = rows[:, None] * SLOTS + slots[None, :]
        token_mask = padded[:, None] & slot_in_range
        positions = starts[:, None] + slots[None, :]
        if MAIN_DECODE:
            # Every row of a real request; padding tokens keep their published values.
            writes = real[:, None] & slot_in_range
            token_mask = writes
            if WRITE_DSA_LENGTHS:
                tl.store(DSA_DECODE_LENGTHS_PTR + tokens, positions + 1, mask=writes)
        else:
            # The accepted drafts' rows and the draft-0 row: slots 0 .. a_r.
            writes = real[:, None] & (slots[None, :] <= accepted[:, None]) & slot_in_range
        destinations = tl.load(
            SRC_BLOCK_TABLE_PTR
            + rows.to(tl.int64)[:, None] * src_block_table_stride
            + positions // BLOCK_SIZE_TOKENS,
            mask=writes,
            other=0,
        )
        block_idx = tl.where(writes, destinations.to(tl.int64), dummy_block_idx)
        local_pos = tl.where(writes, positions % BLOCK_SIZE_TOKENS, 0)
        request_positions = tl.where(real[:, None], positions, 0)
        tl.store(TOKEN_TO_BLOCK_IDX_PTR + tokens, block_idx, mask=token_mask)
        tl.store(TOKEN_TO_LOCAL_POS_PTR + tokens, local_pos, mask=token_mask)
        tl.store(
            TOKEN_TO_REQUEST_IDX_PTR + tokens,
            rows[:, None] + tl.zeros_like(tokens),
            mask=token_mask,
        )
        tl.store(TOKEN_TO_POS_IN_REQUEST_PTR + tokens, request_positions, mask=token_mask)
        tl.store(TOKEN_TO_POS_IDS_PTR + tokens, request_positions.to(tl.int64), mask=token_mask)

        if WRITE_DSA_PLAN:
            # --- DSA decode rows: only the draft-0 row (slot a_r) of a real request reads keys,
            # 0 .. start_r + a_r = base_r - 1. The other rows' outputs are discarded (their KV and
            # indexer-key writes do not depend on the plan), so they read none, like padding. The
            # slot is clamped as the input staging clamps each request's draft row. ---
            draft_slot = tl.minimum(tl.maximum(accepted, 0), SLOTS - 1)
            draft_row = real[:, None] & (slots[None, :] == draft_slot[:, None])
            tl.store(
                DSA_DECODE_REQUESTS_PTR + tokens,
                tl.where(real[:, None], rows[:, None] + tl.zeros_like(tokens), 0),
                mask=token_mask,
            )
            tl.store(
                DSA_DECODE_LENGTHS_PTR + tokens,
                tl.where(draft_row, tl.maximum(positions + 1, 0), 0),
                mask=token_mask,
            )

        # --- Per-request lengths ---
        tl.store(MHA_QUERY_LENGTHS_PTR + rows, tl.where(real, SLOTS, 0), mask=padded)
        tl.store(MHA_KV_LENGTHS_PTR + rows, tl.where(real, starts + SLOTS, 0), mask=padded)

    if (pid_r == 0) & (pid_c == 0):
        # --- Cumulative lengths: entry 0 is 0, entry r + 1 sums requests 0..r. Padding requests
        # add zero, so they repeat the last real total. ---
        tl.store(MHA_CU_QUERY_PTR, 0)
        tl.store(MHA_CU_KV_PTR, 0)
        query_total = 0
        kv_total = 0
        for scan_start in range(0, padded_count, SCAN_BLOCK):
            scan_rows = scan_start + tl.arange(0, SCAN_BLOCK)
            scan_real = scan_rows < n_active
            scan_padded = scan_rows < padded_count
            scan_base = tl.load(BASE_POSITIONS_PTR + scan_rows, mask=scan_real, other=1)
            scan_query = tl.where(scan_real, SLOTS, 0)
            if MAIN_DECODE:
                scan_kv = scan_base.to(tl.int32) + SLOTS
            else:
                scan_accepted = tl.load(ACCEPTED_COUNTS_PTR + scan_rows, mask=scan_real, other=0)
                scan_kv = scan_base.to(tl.int32) - 1 - scan_accepted.to(tl.int32) + SLOTS
            scan_kv = tl.where(scan_real, scan_kv, 0)
            tl.store(
                MHA_CU_QUERY_PTR + 1 + scan_rows,
                query_total + tl.cumsum(scan_query, axis=0),
                mask=scan_padded,
            )
            tl.store(
                MHA_CU_KV_PTR + 1 + scan_rows,
                kv_total + tl.cumsum(scan_kv, axis=0),
                mask=scan_padded,
            )
            query_total += tl.sum(scan_query, axis=0)
            kv_total += tl.sum(scan_kv, axis=0)


# Tile sizes of the commit-pass metadata kernel: the same bounds as the draft-step kernel's
# block-table tile, and at most _COMMIT_META_MAX_TOKEN_TILE per-token entries per program.
_COMMIT_META_MAX_TOKEN_TILE = 4096


@functools.lru_cache(maxsize=None)
def _commit_step_metadata_launch_config(padded_count, num_block_columns, num_slots):
    """Return (grid, BLOCK_R, BLOCK_S, BLOCK_C, SCAN_BLOCK) for `_mtp_commit_step_metadata_kernel`.

    Cached: it depends only on the three sizes, and the launch sits on the host's critical path
    once per graphed commit pass.
    """
    block_s = triton.next_power_of_2(num_slots)
    block_c = min(triton.next_power_of_2(max(num_block_columns, 1)), _DRAFT_META_MAX_COLS)
    block_r = min(
        triton.next_power_of_2(padded_count),
        _DRAFT_META_MAX_TILE // block_c,
        max(_COMMIT_META_MAX_TOKEN_TILE // block_s, 1),
    )
    scan_block = min(triton.next_power_of_2(padded_count), _DRAFT_META_SCAN_BLOCK)
    grid = (triton.cdiv(padded_count, block_r), triton.cdiv(max(num_block_columns, 1), block_c))
    return grid, block_r, block_s, block_c, scan_block


def mtp_commit_step_metadata(
    gpu_view,
    accepted_counts,
    base_positions,
    block_table,
    active_request_count,
    padded_count,
    num_slots,
    block_size_tokens,
    dummy_block_idx,
    active_count_gpu=None,
    main_decode=False,
    request_kv_offsets=None,
    dsa_decode_lengths=None,
    dsa_plan=None,
):
    """Launch the metadata kernel of the fixed-shape fused commit + draft-0 MTP forward.

    Lays the forward out as `num_slots` token rows per request (so its shape depends only on
    `padded_count`): request r's accepted drafts' commit rows, then its draft-0 row, then rows
    on the dummy block. Writes the token maps and MHA metadata for it, without host syncs.

    Args:
        gpu_view: `ContextGPUView` whose token maps and `mha_*` buffers are written.
        accepted_counts: `(>=active_request_count,)` drafts each request accepted this step.
        base_positions: `(>=active_request_count,)` position of each request's next draft
            (one past its last committed token).
        block_table: `(>=active_request_count, num_block_columns)` block ids per request.
        active_request_count: Real (decode) requests.
        padded_count: Request slots the forward launches over, including padding.
        num_slots: Rows per request (`num_speculative_tokens + 1`).
        block_size_tokens: KV block size, in tokens.
        dummy_block_idx: Scratch block that unused and padding rows write to, and that padding
            and unused block-table entries read.
        active_count_gpu: Optional `(1,)` int64 GPU tensor holding the active request count,
            read in place of `active_request_count` so one CUDA-graph capture serves every
            count.
        main_decode: Lay out the main model's decode forward over `num_slots` rows per request
            instead (see the kernel): positions `base_positions[r] + j`, all rows written, and
            only real requests' entries touched. `block_table` must then be the step's
            published `gpu_view.mha_block_table`, which is read but not rewritten, and
            `accepted_counts` is not read (may be None).
        request_kv_offsets: `main_decode` only: `(>=active_request_count,)` int32 written with
            each request's KV offset (`base_positions`).
        dsa_decode_lengths: `main_decode` only, optional: the FlashInfer DSA plan's int32
            decode-row lengths, written with each real row's causal key count.
        dsa_plan: Not `main_decode`, optional: `(decode_requests, decode_lengths, page_table,
            pages_per_block)` of a FlashInfer DSA plan
            (`FlashInferDSAMetadata.decode_rows_targets`), staged with the forward's
            `padded_count * num_slots` decode rows, of which only each real request's draft-0
            row reads keys (see the kernel).
    """
    if padded_count == 0:
        return
    assert active_request_count <= padded_count
    num_block_columns = gpu_view.mha_block_table.shape[1]
    assert block_table.shape[1] == num_block_columns

    grid, block_r, block_s, block_c, scan_block = _commit_step_metadata_launch_config(
        padded_count, num_block_columns, num_slots
    )
    if main_decode:
        assert request_kv_offsets is not None and dsa_plan is None
        # Only the first column of programs does work in this mode.
        grid = (grid[0], 1)
        if accepted_counts is None:
            accepted_counts = base_positions
    else:
        assert request_kv_offsets is None and dsa_decode_lengths is None
        # Unread placeholders.
        request_kv_offsets = gpu_view.mha_kv_seq_lengths
    write_dsa_lengths = dsa_decode_lengths is not None
    if not write_dsa_lengths:
        dsa_decode_lengths = request_kv_offsets
    dsa_requests, plan_lengths, dsa_page_table, dsa_pages_per_block = _dsa_plan_args(
        dsa_plan, padded_count * num_slots, padded_count, num_block_columns, request_kv_offsets
    )
    if dsa_plan is not None:
        dsa_decode_lengths = plan_lengths
    _mtp_commit_step_metadata_kernel[grid](
        accepted_counts,
        base_positions,
        block_table,
        gpu_view.token_to_block_idx,
        gpu_view.token_to_local_position_within_kv_block,
        gpu_view.token_to_request_idx,
        gpu_view.token_to_position_in_request,
        gpu_view.token_to_pos_ids,
        gpu_view.mha_query_lengths,
        gpu_view.mha_cu_query_seq_lengths,
        gpu_view.mha_kv_seq_lengths,
        gpu_view.mha_cu_kv_seq_lengths,
        gpu_view.mha_block_table,
        active_count_gpu if active_count_gpu is not None else accepted_counts,
        request_kv_offsets,
        dsa_decode_lengths,
        dsa_requests,
        dsa_page_table,
        src_block_table_stride=block_table.stride(0),
        mha_block_table_stride=gpu_view.mha_block_table.stride(0),
        dsa_page_table_stride=dsa_page_table.stride(0),
        num_block_columns=num_block_columns,
        active_request_count=active_request_count,
        padded_count=padded_count,
        dummy_block_idx=dummy_block_idx,
        ACTIVE_FROM_PTR=active_count_gpu is not None,
        SLOTS=num_slots,
        BLOCK_SIZE_TOKENS=block_size_tokens,
        BLOCK_R=block_r,
        BLOCK_S=block_s,
        BLOCK_C=block_c,
        SCAN_BLOCK=scan_block,
        MAIN_DECODE=main_decode,
        WRITE_DSA_LENGTHS=write_dsa_lengths,
        WRITE_DSA_PLAN=dsa_plan is not None,
        DSA_PAGES_PER_BLOCK=dsa_pages_per_block,
    )


# ---------------------------------------------------------------------------
# Kernel 7: Input staging of the fixed-shape fused MTP commit + draft-0 forward
# ---------------------------------------------------------------------------
@triton.jit
def _mtp_stage_fixed_inputs_kernel(
    # Inputs (read-only)
    MAIN_HIDDEN_PTR,
    TOKEN_ROW_MAP_PTR,
    COUNTS_PTR,
    ACCEPTED_COUNTS_PTR,
    LAST_ACCEPTED_PTR,
    INPUT_IDS_PTR,
    SAMPLED_TOKENS_PTR,
    # Outputs
    HIDDEN_PTR,
    TOKEN_IDS_PTR,
    DRAFT_ROWS_PTR,
    REAL_TOKEN_COUNT_PTR,
    # Strides / limits
    main_hidden_stride,
    hidden_stride,
    main_hidden_rows,
    num_input_ids,
    first_row,
    hidden_rows,
    padded_count,
    hidden_size,
    # Compile-time constants
    SLOTS: tl.constexpr,  # num_speculative_tokens + 1: rows per request
    TOKENS_PER_PROGRAM: tl.constexpr,
    REQUESTS_PER_PROGRAM: tl.constexpr,
    BLOCK_T: tl.constexpr,  # next_power_of_2(TOKENS_PER_PROGRAM)
    BLOCK_Q: tl.constexpr,  # next_power_of_2(REQUESTS_PER_PROGRAM)
    BLOCK_H: tl.constexpr,
):
    """Write the inputs of the fixed-shape fused commit + draft-0 MTP forward.

    Request r accepted a_r drafts. Its row r * SLOTS + j (j < a_r) pairs the main hidden of main
    row j with the input token of main row j + 1, both read through the token-row map; its
    draft-0 row (j == a_r) pairs the last accepted main hidden with the newly sampled token; rows
    of active requests at or past `active * SLOTS` (COUNTS[0] requests, COUNTS[1] map entries)
    are zero. Map reads clamp to its last entry, and every row index to its tensor.

    Grid: (max(hidden_rows, 1),). Program p copies hidden row `first_row + p` (this rank's shard
    under sequence parallelism), writes the token ids of rows
    [p * TOKENS_PER_PROGRAM, (p + 1) * TOKENS_PER_PROGRAM) and the draft-0 row of requests
    [p * REQUESTS_PER_PROGRAM, (p + 1) * REQUESTS_PER_PROGRAM). Program 0 also writes the real
    token count `active * SLOTS`.
    """
    pid = tl.program_id(0)
    active = tl.load(COUNTS_PTR)
    last_map_row = tl.load(COUNTS_PTR + 1) - 1
    real_rows = active * SLOTS
    num_rows = padded_count * SLOTS

    # --- Hidden state of this program's row ---
    if pid < hidden_rows:
        row = first_row + pid
        request = row // SLOTS
        real = row < real_rows
        if real:
            accepted = tl.load(ACCEPTED_COUNTS_PTR + request)
            if row - request * SLOTS == accepted:
                src = tl.load(LAST_ACCEPTED_PTR + request)
            else:
                src = tl.load(TOKEN_ROW_MAP_PTR + tl.minimum(row, last_map_row))
            src = tl.minimum(tl.maximum(src, 0), main_hidden_rows - 1)
        else:
            src = tl.zeros([], tl.int64)
        src_row = MAIN_HIDDEN_PTR + src.to(tl.int64) * main_hidden_stride
        dst_row = HIDDEN_PTR + pid.to(tl.int64) * hidden_stride
        for start in range(0, hidden_size, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            in_row = cols < hidden_size
            values = tl.load(src_row + cols, mask=in_row & real, other=0.0)
            tl.store(dst_row + cols, values, mask=in_row)

    # --- Input token ids ---
    rows = pid * TOKENS_PER_PROGRAM + tl.arange(0, BLOCK_T)
    in_range = (rows < (pid + 1) * TOKENS_PER_PROGRAM) & (rows < num_rows)
    real_tokens = in_range & (rows < real_rows)
    requests = rows // SLOTS
    accepted = tl.load(ACCEPTED_COUNTS_PTR + requests, mask=real_tokens, other=-1)
    draft_slot = (rows - requests * SLOTS) == accepted
    token_rows = tl.load(
        TOKEN_ROW_MAP_PTR + tl.minimum(rows + 1, last_map_row),
        mask=real_tokens & ~draft_slot,
        other=0,
    )
    token_rows = tl.minimum(token_rows, num_input_ids - 1)
    input_tokens = tl.load(INPUT_IDS_PTR + token_rows, mask=real_tokens & ~draft_slot, other=0)
    sampled = tl.load(SAMPLED_TOKENS_PTR + requests, mask=real_tokens & draft_slot, other=0)
    sampled = sampled.to(INPUT_IDS_PTR.dtype.element_ty)
    tokens = tl.where(draft_slot, sampled, input_tokens)
    tokens = tl.where(real_tokens, tokens, 0)
    tl.store(TOKEN_IDS_PTR + rows, tokens.to(TOKEN_IDS_PTR.dtype.element_ty), mask=in_range)

    # --- Draft-0 row of each request: first slot + a_r; padding requests: their first slot ---
    reqs = pid * REQUESTS_PER_PROGRAM + tl.arange(0, BLOCK_Q)
    req_in_range = (reqs < (pid + 1) * REQUESTS_PER_PROGRAM) & (reqs < padded_count)
    req_accepted = tl.load(ACCEPTED_COUNTS_PTR + reqs, mask=req_in_range, other=0)
    first_slot = reqs.to(tl.int64) * SLOTS
    draft_rows = first_slot + tl.minimum(tl.maximum(req_accepted, 0), SLOTS - 1)
    draft_rows = tl.where(reqs < active, draft_rows, first_slot)
    tl.store(
        DRAFT_ROWS_PTR + reqs, draft_rows.to(DRAFT_ROWS_PTR.dtype.element_ty), mask=req_in_range
    )

    if pid == 0:
        tl.store(REAL_TOKEN_COUNT_PTR, real_rows.to(REAL_TOKEN_COUNT_PTR.dtype.element_ty))


def mtp_stage_fixed_inputs(
    main_hidden,
    token_row_map,
    counts,
    accepted_counts,
    last_accepted,
    input_ids,
    sampled_tokens,
    hidden,
    token_ids,
    draft_rows,
    real_token_count,
    num_slots,
    first_row,
):
    """Launch the input staging of the fixed-shape fused commit + draft-0 MTP forward.

    One launch, no host syncs; the grid depends only on the output shapes, so it is graph-safe.

    Args:
        main_hidden: `[T, 1, H]` main-forward decoder hidden states (every row).
        token_row_map: int64 map from fused-forward row to main-forward row.
        counts: `(2,)` int64 GPU tensor: active request count, map length.
        accepted_counts: `(>=padded_count,)` int64 accepted drafts per request.
        last_accepted: `(>=padded_count,)` int64 main row of each request's last accepted token.
        input_ids: main-forward input token per row.
        sampled_tokens: `(>=padded_count,)` newly sampled base token per request.
        hidden: `[hidden_rows, 1, H]` output: this rank's rows, from `first_row`.
        token_ids: `(padded_count * num_slots,)` output input token ids.
        draft_rows: `(padded_count,)` output: each request's draft-0 row.
        real_token_count: `(1,)` output: `active * num_slots`.
        num_slots: Rows per request (`num_speculative_tokens + 1`).
        first_row: First fused-forward row of `hidden`.
    """
    padded_count = draft_rows.numel()
    num_rows = padded_count * num_slots
    assert token_ids.numel() == num_rows
    hidden_rows = hidden.shape[0]
    hidden_size = hidden.shape[-1]
    assert main_hidden.shape[-1] == hidden_size and main_hidden.stride(-1) == 1
    assert hidden.stride(-1) == 1 and hidden.dtype == main_hidden.dtype
    programs = max(hidden_rows, 1)
    tokens_per_program = triton.cdiv(num_rows, programs)
    requests_per_program = triton.cdiv(padded_count, programs)
    _mtp_stage_fixed_inputs_kernel[(programs,)](
        main_hidden,
        token_row_map,
        counts,
        accepted_counts,
        last_accepted,
        input_ids,
        sampled_tokens,
        hidden,
        token_ids,
        draft_rows,
        real_token_count,
        main_hidden_stride=main_hidden.stride(0),
        hidden_stride=hidden.stride(0),
        main_hidden_rows=main_hidden.shape[0],
        num_input_ids=input_ids.numel(),
        first_row=first_row,
        hidden_rows=hidden_rows,
        padded_count=padded_count,
        hidden_size=hidden_size,
        SLOTS=num_slots,
        TOKENS_PER_PROGRAM=tokens_per_program,
        REQUESTS_PER_PROGRAM=requests_per_program,
        BLOCK_T=triton.next_power_of_2(tokens_per_program),
        BLOCK_Q=triton.next_power_of_2(requests_per_program),
        BLOCK_H=min(triton.next_power_of_2(hidden_size), 2048),
    )


# ---------------------------------------------------------------------------
# Kernel 8: Draft tail of a greedy MTP draft depth
# ---------------------------------------------------------------------------
@triton.jit
def _mtp_draft_tail_kernel(
    ARGMAX_PTR,
    COUNTS_PTR,
    DRAFTS_PTR,
    TOKEN_IDS_PTR,
    POSITION_IDS_PTR,
    BASE_POSITIONS_PTR,
    padded_count,
    depth,
    WRITE_INPUTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Record a depth's greedy drafts and write the next depth's inputs, in one launch.

    Slots below the active request count (COUNTS[0]) record their argmax as the draft; padding
    slots keep their draft. With WRITE_INPUTS, every slot's next input token is its draft (0 for
    padding) at position base + depth (0 for padding).
    """
    active = tl.load(COUNTS_PTR)
    for start in range(0, padded_count, BLOCK):
        rows = start + tl.arange(0, BLOCK)
        in_range = rows < padded_count
        real = in_range & (rows < active)
        tokens = tl.load(ARGMAX_PTR + rows, mask=real, other=0)
        tl.store(DRAFTS_PTR + rows, tokens.to(DRAFTS_PTR.dtype.element_ty), mask=real)
        if WRITE_INPUTS:
            tl.store(TOKEN_IDS_PTR + rows, tokens.to(TOKEN_IDS_PTR.dtype.element_ty), mask=in_range)
            base = tl.load(BASE_POSITIONS_PTR + rows, mask=real, other=0)
            positions = tl.where(real, base + depth, 0)
            tl.store(
                POSITION_IDS_PTR + rows,
                positions.to(POSITION_IDS_PTR.dtype.element_ty),
                mask=in_range,
            )


def mtp_draft_tail(
    argmax, counts, drafts, token_ids=None, position_ids=None, base_positions=None, depth=0
):
    """Launch the draft tail of a greedy MTP draft depth (see `_mtp_draft_tail_kernel`).

    Args:
        argmax: `(padded_count,)` int64 argmax of each slot's logits.
        counts: `(>=1,)` int64 GPU tensor whose first entry is the active request count.
        drafts: `(padded_count,)` the depth's draft buffer.
        token_ids, position_ids: `(padded_count,)` the next depth's input buffers, or None at the
            last depth.
        base_positions: `(>=padded_count,)` base position per request (with `token_ids`).
        depth: Position offset of the next depth's inputs.
    """
    padded_count = argmax.numel()
    if padded_count == 0:
        return
    write_inputs = token_ids is not None
    if not write_inputs:
        token_ids = position_ids = base_positions = drafts
    _mtp_draft_tail_kernel[(1,)](
        argmax,
        counts,
        drafts,
        token_ids,
        position_ids,
        base_positions,
        padded_count,
        depth,
        WRITE_INPUTS=write_inputs,
        BLOCK=min(triton.next_power_of_2(padded_count), 1024),
    )
