# Copyright (c) Meta Platforms, Inc. and affiliates.

# Adapted from:
# https://github.com/meta-pytorch/kraken/blob/819d403b439c7fcb2ca15319dfb3ca9b63f5baee/kraken/_ptx_utils/symm_mem_barrier.py

from unittest.mock import MagicMock

from megatron.core.utils import null_decorator

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = MagicMock()
    tl = MagicMock()
    triton.jit = null_decorator

from .utils import get_flat_bid, get_flat_tid, sync_threads


@triton.jit
def _send_signal(addrs, sem: tl.constexpr):
    tl.inline_asm_elementwise(
        f"""
        {{
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            send_signal:
                atom.global.{sem}.sys.cas.b32 %tmp32_0, [$1], 0, 1;
                setp.eq.u32 %p0, %tmp32_0, 0;
                @!%p0 bra send_signal;
        }}
        """,
        "=r, l",
        [addrs],
        dtype=addrs.dtype,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_signal(addrs, sem: tl.constexpr):
    tl.inline_asm_elementwise(
        f"""
        {{
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            wait_signal:
                atom.global.sys.{sem}.cas.b32 %tmp32_0, [$1], 1, 0;
                setp.eq.u32 %p0, %tmp32_0, 1;
                @!%p0 bra wait_signal;
        }}
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def symm_mem_sync(
    signal_pad_ptrs,
    block_id,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    hasPreviousMemAccess: tl.constexpr = False,
    hasSubsequentMemAccess: tl.constexpr = False,
):
    """
    Synchronizes blocks with matching block_id across participating devices.

    Note: the function itself is not a system level barrier/fence. It is a
    building block for expressing different synchronization patterns.

    Pattern 0: Ensures that all writes to symm_mem buffers from previous
    kernels across all devices are visible to the current kernel:

        symm_mem_sync(..., hasPreviousMemAccess=False, hasSubsequentMemAccess=True)

    Pattern 1: Ensures that all writes to symm_mem buffers from the current
    block are visible to all remote blocks with matching blockIdx:

        symm_mem_sync(..., hasPreviousMemAccess=True, hasSubsequentMemAccess=True)

    Pattern 2: Ensures that symm_mem buffers read by the current kernel are safe
    for writing by subsequent kernels across all devices.

        symm_mem_sync(..., hasPreviousMemAccess=True, hasSubsequentMemAccess=False)

    CUDA graph friendliness:

        This barrier operates through atomic operations on a zero-filled signal
        pad, which resets to a zero-filled state after each successful
        synchronization. This design eliminates the need for incrementing a
        flag from host.
    """
    if block_id is None:
        block_id = get_flat_bid()
    flat_tid = get_flat_tid()

    # tl.arange needs a power-of-two length, so pad the rank vector for any other world size
    # (e.g. TP 3). Lane i is held by thread i and only threads below world_size signal (see
    # below), so the padded lanes never touch a signal pad; their loads are masked.
    remote_ranks = tl.arange(0, triton.next_power_of_2(world_size))
    signal_pad_ptrs = signal_pad_ptrs.to(tl.pointer_type(tl.uint64))
    remote_signal_pad_addrs = tl.load(
        signal_pad_ptrs + remote_ranks, mask=remote_ranks < world_size, other=0
    ).to(tl.pointer_type(tl.uint32))
    send_addrs = remote_signal_pad_addrs + block_id * world_size + rank

    local_signal_pad_addr = tl.load(signal_pad_ptrs + rank).to(tl.pointer_type(tl.uint32))
    wait_addrs = local_signal_pad_addr + block_id * world_size + remote_ranks

    if flat_tid < world_size:
        _send_signal(send_addrs, "release" if hasPreviousMemAccess else "relaxed")
        _wait_signal(wait_addrs, "acquire" if hasSubsequentMemAccess else "relaxed")


# ── Once-per-rank barriers with multicast arrivals ───────────────────────────────────────────
#
# symm_mem_sync runs in every block and sends one remote atomic per peer per block, so its cost
# grows with the grid. The barriers below synchronize each rank once per kernel: one
# multimem.red arrival per rank, waited on in local memory, so their cost stays flat in the
# number of blocks. Every collective kernel and the MoE metadata kernel use them.
#
# Every SymmetricMemoryBuffer reserves barrier_state_bytes(ws), zeroed, after its data;
# barrier_ptrs(hdl) gives the state's multicast address (a store or reduction there lands in
# every rank's copy) and this rank's local address. Layout as uint32 words, ws = world size:
#
#     [ end slot 0 .. end slot ws-1 | start slot 0 .. start slot ws-1 | start ctr | end ctr ]
#
# Slot q counts rank q's arrivals; only rank q adds to it (on every rank, by multicast) and only
# the owning rank takes arrivals out of its local copy. The two counters are local: the blocks
# of one kernel sign in on them.
#
# End barrier (symm_mem_sync_end), rank 1 of 3: every block signs in on the end counter and
# exits, except the last one to sign in, which
#   1. adds 1 to end slot 1 on ranks 0, 1 and 2 with one multimem.red (release), then
#   2. with threads 0..2, waits until each end slot of its local copy is nonzero and takes one
#      arrival from it (acquire).
#
#     rank 1's end slots [0, 1, 2]:  [0,0,0] -> [0,1,0] -> [1,1,0] -> [1,1,1] -> [0,0,0]
#                                     start   own add   rank 0    rank 2    consumed
#
# A rank cannot run more than one barrier ahead of a peer: passing the next barrier needs the
# peer's arrival for it, which the peer sends only after passing this one. So a slot holds 0,
# 1 or 2 (a fast rank's next arrival before this one is consumed), and every arrival is taken
# exactly once: the state returns to zero after each barrier, nothing is carried across
# barriers on the host, and CUDA graph replays and eager launches can be mixed freely.
#
# Start barrier (symm_mem_sync_start): block 0 adds 1 to this rank's start slot on every rank.
# Every block then waits, without consuming, until each peer's start slot is nonzero, skipping
# its own rank's slot, so no block ever waits on another block of its own rank and the grid
# needs no co-residency. The last block to sign in on the start counter then takes one arrival
# from every start slot, its own included.
#
# Start and end arrivals use separate slots because they are sent by different blocks (block 0
# vs the last block to finish), whose arrivals need not land in order; arrivals of one kind
# come from successive kernels on the stream. Kernels that share a buffer's barrier state must
# not run concurrently, as with symm_mem_sync's signal pads.
#
# The grid of a kernel only enters through num_blocks, the number of its blocks that reach the
# barrier (local to this rank), so ranks need not launch the same grid.


def barrier_state_bytes(world_size: int) -> int:
    """Bytes of barrier state a symmetric buffer reserves for a group of ``world_size`` ranks:
    2 * world_size slots and 2 counters, as uint32 words, rounded up to 128 bytes."""
    return (4 * (2 * world_size + 2) + 127) // 128 * 128


# id(handle) -> (handle, byte offset of its barrier state). The entry holds the handle, so its
# id cannot be reused by another handle while it is registered.
_BARRIER_STATE_OFFSETS: dict = {}


def register_barrier_state(symm_mem_hdl, offset: int) -> None:
    """Record that ``symm_mem_hdl``'s zeroed barrier state starts ``offset`` bytes into it."""
    _BARRIER_STATE_OFFSETS[id(symm_mem_hdl)] = (symm_mem_hdl, offset)


def unregister_barrier_state(symm_mem_hdl) -> None:
    """Forget a handle's barrier state (when its buffer is released)."""
    _BARRIER_STATE_OFFSETS.pop(id(symm_mem_hdl), None)


def barrier_ptrs(symm_mem_hdl) -> tuple:
    """(multicast, local) addresses of a symmetric buffer's barrier state, as passed to
    symm_mem_sync_start / symm_mem_sync_end."""
    entry = _BARRIER_STATE_OFFSETS.get(id(symm_mem_hdl))
    assert entry is not None, (
        "This symmetric memory handle has no barrier state; allocate it through "
        "SymmetricMemoryBuffer."
    )
    offset = entry[1]
    return (
        symm_mem_hdl.multicast_ptr + offset,
        symm_mem_hdl.buffer_ptrs[symm_mem_hdl.rank] + offset,
    )


@triton.jit
def _multicast_add_one(mc_addr, sem: tl.constexpr):
    """Atomically add 1 to this word on every rank with one multicast reduction."""
    tl.inline_asm_elementwise(
        f"""
        {{
            multimem.red.{sem}.sys.global.add.u32 [$1], 1;
            mov.u32 $0, 0;
        }}
        """,
        "=r, l",
        [mc_addr],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_nonzero(addrs, skip, sem: tl.constexpr):
    """Spin until this slot holds an arrival, without taking it, unless ``skip`` is nonzero."""
    tl.inline_asm_elementwise(
        f"""
        {{
            .reg .u32   %v;
            .reg .pred  %p, %s;

            setp.ne.u32 %s, $2, 0;
            @%s bra done_nonzero;
            wait_nonzero:
                ld.{sem}.sys.global.u32 %v, [$1];
                setp.eq.u32 %p, %v, 0;
                @%p bra wait_nonzero;
            done_nonzero:
            mov.u32 $0, 0;
        }}
        """,
        "=r, l, r",
        [addrs, skip],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_and_take_one(addrs, sem: tl.constexpr):
    """Spin until this slot holds an arrival, then take one (only this rank takes from it)."""
    tl.inline_asm_elementwise(
        f"""
        {{
            .reg .u32   %v, %minus_one;
            .reg .pred  %p;

            wait_arrival:
                ld.{sem}.sys.global.u32 %v, [$1];
                setp.eq.u32 %p, %v, 0;
                @%p bra wait_arrival;
            mov.u32 %minus_one, 0xFFFFFFFF;
            red.relaxed.sys.global.add.u32 [$1], %minus_one;
            mov.u32 $0, 0;
        }}
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def symm_mem_sync_start(
    barrier_mc_ptr,
    barrier_local_ptr,
    num_blocks,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    hasPreviousMemAccess: tl.constexpr = False,
    hasSubsequentMemAccess: tl.constexpr = False,
):
    """Start-of-kernel barrier: every block waits until every rank has entered the kernel.

    Replaces ``symm_mem_sync`` at the start of a kernel, with the same memory semantics:
    ``hasPreviousMemAccess`` makes the arrival a release, ``hasSubsequentMemAccess`` makes
    every block's wait an acquire. A rank arrives only after its previous kernel on the stream
    has finished, so its earlier reads of the buffer are complete.

    Block 0 arrives for the rank with one multicast add to its start slot. Every block then
    waits, in local memory and without consuming, until each peer's start slot holds an
    arrival; it skips this rank's own slot, so no block waits on another block of its own
    rank. The last of the ``num_blocks`` blocks to sign in afterwards takes one arrival from
    every start slot (its own included: block 0 arrived before it signed in).

    Args:
        barrier_mc_ptr, barrier_local_ptr: the buffer's barrier state (``barrier_ptrs``).
        num_blocks: number of this kernel's blocks on this rank that call the barrier.
        rank, world_size: this rank and the group size.
    """
    flat_tid = get_flat_tid()
    words = barrier_local_ptr.to(tl.pointer_type(tl.uint32))
    start_slots = words + world_size
    if get_flat_bid() == 0:
        if flat_tid == 0:
            _multicast_add_one(
                barrier_mc_ptr.to(tl.pointer_type(tl.uint32)) + world_size + rank,
                "release" if hasPreviousMemAccess else "relaxed",
            )
    # tl.arange needs a power-of-two length; lane i is held by thread i, and only threads
    # below world_size touch a slot.
    peers = tl.arange(0, triton.next_power_of_2(world_size))
    if flat_tid < world_size:
        _wait_nonzero(
            start_slots + peers,
            (peers == rank).to(tl.uint32),
            "acquire" if hasSubsequentMemAccess else "relaxed",
        )
    sync_threads()
    counter = (words + 2 * world_size).to(tl.pointer_type(tl.int32))
    arrived = tl.atomic_add(counter, 1, sem="acq_rel", scope="gpu")
    if arrived == num_blocks - 1:
        tl.store(counter, 0)
        if flat_tid < world_size:
            _wait_and_take_one(start_slots + peers, "relaxed")


@triton.jit
def symm_mem_sync_end(
    barrier_mc_ptr,
    barrier_local_ptr,
    num_blocks,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    hasPreviousMemAccess: tl.constexpr = True,
    hasSubsequentMemAccess: tl.constexpr = True,
):
    """End-of-kernel barrier: once every rank's kernel has passed it, the kernel's writes on
    every rank are visible and the buffers it read are free to reuse.

    Replaces ``symm_mem_sync(..., True, True)`` as the last statement of a kernel. Every block
    signs in on the local end counter (acq_rel, which publishes the block's writes to the last
    block); the last of the ``num_blocks`` blocks to sign in resets it, adds 1 to this rank's
    end slot on every rank with one multimem.red (release), then takes one arrival from each end
    slot of its local copy (acquire). The other blocks exit without waiting, so the grid needs
    no co-residency, and the kernel completes, ordering the next kernel on the stream, only
    once the last block has passed the barrier. A kernel that reads after the barrier must have
    one block and call ``sync_threads()`` after it, since only threads below world_size wait.

    Args:
        barrier_mc_ptr, barrier_local_ptr: the buffer's barrier state (``barrier_ptrs``).
        num_blocks: number of this kernel's blocks on this rank that call the barrier.
        rank, world_size: this rank and the group size.
    """
    sync_threads()
    words = barrier_local_ptr.to(tl.pointer_type(tl.uint32))
    counter = (words + 2 * world_size + 1).to(tl.pointer_type(tl.int32))
    arrived = tl.atomic_add(counter, 1, sem="acq_rel", scope="gpu")
    if arrived == num_blocks - 1:
        tl.store(counter, 0)
        flat_tid = get_flat_tid()
        if flat_tid == 0:
            _multicast_add_one(
                barrier_mc_ptr.to(tl.pointer_type(tl.uint32)) + rank,
                "release" if hasPreviousMemAccess else "relaxed",
            )
        peers = tl.arange(0, triton.next_power_of_2(world_size))
        if flat_tid < world_size:
            _wait_and_take_one(words + peers, "acquire" if hasSubsequentMemAccess else "relaxed")
