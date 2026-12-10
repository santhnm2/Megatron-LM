# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The symmetric-memory barriers on groups of any size, including 3.

``symm_mem_sync`` (one signal per block and peer) and the once-per-rank barriers
``symm_mem_sync_start`` / ``symm_mem_sync_end``; then the collectives that use the latter, run
back to back on shared buffers while one rank lags, in eager mode and in CUDA graph replays.
"""

import pytest
import torch
import torch.distributed as dist

from megatron.core.inference.communication.torch_symm_triton.barrier import (
    barrier_ptrs,
    symm_mem_sync,
    symm_mem_sync_end,
    symm_mem_sync_start,
)
from megatron.core.inference.communication.torch_symm_triton.multimem_asm import st_32
from megatron.core.inference.communication.torch_symm_triton.utils import sync_threads
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from tests.unit_tests.test_utilities import Utils

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False

if HAVE_TRITON:

    @triton.jit
    def _exchange_kernel(
        buffer_ptrs, signal_pad_ptrs, out_ptr, value, RANK: tl.constexpr, WORLD_SIZE: tl.constexpr
    ):
        """Publish ``value`` in this rank's buffer, barrier, read every rank's value, barrier."""
        bases = buffer_ptrs.to(tl.pointer_type(tl.uint64))
        own = tl.load(bases + RANK).to(tl.pointer_type(tl.int32))
        tl.store(own, value)
        sync_threads()
        symm_mem_sync(
            signal_pad_ptrs,
            None,
            RANK,
            WORLD_SIZE,
            hasPreviousMemAccess=True,
            hasSubsequentMemAccess=True,
        )
        sync_threads()
        for r in tl.static_range(WORLD_SIZE):
            peer = tl.load(bases + r).to(tl.pointer_type(tl.int32))
            tl.store(out_ptr + r, tl.load(peer, volatile=True))
        sync_threads()
        # Every rank has read the values before any rank overwrites its own next step.
        symm_mem_sync(
            signal_pad_ptrs,
            None,
            RANK,
            WORLD_SIZE,
            hasPreviousMemAccess=True,
            hasSubsequentMemAccess=False,
        )


@pytest.mark.skipif(
    not HAVE_TRITON
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 9
    or Utils.world_size < 4,
    reason="needs 4 GPUs with symmetric memory (sm90+) and triton",
)
@pytest.mark.parametrize("group_size", [2, 3, 4])
def test_barrier_orders_writes_across_the_group(group_size):
    """Each step every rank sees every other rank's value of that step: the barrier, including
    its rank vector padded to a power of two at group size 3, orders writes before reads.

    Every rank allocates the same world-group buffer (the rendezvous is collective over the
    whole world, so no rank's allocation sequence diverges); the first ``group_size`` ranks
    then run the barrier among themselves on its first ``group_size`` buffers and signal pads.
    """
    Utils.initialize_model_parallel(1, 1)
    try:
        buf = SymmetricMemoryManager.get_buffer(
            "barrier_test", process_group=dist.group.WORLD, size_mb=1
        )
        hdl = buf.symm_mem_hdl
        assert hdl is not None, buf.init_failure_reason
        rank = dist.get_rank()
        if rank < group_size:
            out = torch.full((group_size,), -1, dtype=torch.int32, device="cuda")
            for step in range(50):
                _exchange_kernel[(1,)](
                    hdl.buffer_ptrs_dev,
                    hdl.signal_pad_ptrs_dev,
                    out,
                    step * 16 + rank,
                    RANK=rank,
                    WORLD_SIZE=group_size,
                )
                expected = [step * 16 + r for r in range(group_size)]
                assert out.tolist() == expected, (step, out.tolist())
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        SymmetricMemoryManager.destroy()
        Utils.destroy_model_parallel()


_NEEDS_NVLS = pytest.mark.skipif(
    not HAVE_TRITON
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 9
    or Utils.world_size < 2,
    reason="needs 2+ GPUs with symmetric memory and multicast (sm90+) and triton",
)

_ROW = 1024  # uint32 words per (rank, block) row: one per thread


if HAVE_TRITON:

    @triton.jit
    def _stamp_kernel(
        mc_ptr, barrier_mc_ptr, barrier_local_ptr, step_ptr, RANK: tl.constexpr, WS: tl.constexpr
    ):
        """Multicast this rank's row for every block, between a start and an end barrier.

        The start barrier keeps a fast rank from overwriting rows a slow rank still checks;
        the end barrier publishes every block's row before any rank checks.
        """
        symm_mem_sync_start(
            barrier_mc_ptr,
            barrier_local_ptr,
            tl.num_programs(axis=0),
            RANK,
            WS,
            hasPreviousMemAccess=True,
            hasSubsequentMemAccess=True,
        )
        sync_threads()
        pid = tl.program_id(axis=0)
        offs = tl.arange(0, 1024)
        value = (tl.load(step_ptr) * 65536 + RANK * 1024 + offs).to(tl.uint32)
        row = mc_ptr.to(tl.pointer_type(tl.uint32)) + (RANK * tl.num_programs(axis=0) + pid) * 1024
        st_32(row + offs, value, offs < 1024, multicast_op=True)
        symm_mem_sync_end(barrier_mc_ptr, barrier_local_ptr, tl.num_programs(axis=0), RANK, WS)

    @triton.jit
    def _check_kernel(
        local_ptr,
        barrier_mc_ptr,
        barrier_local_ptr,
        step_ptr,
        mismatches_ptr,
        RANK: tl.constexpr,
        WS: tl.constexpr,
    ):
        """Count words of every rank's row for this block that differ from the stamp."""
        pid = tl.program_id(axis=0)
        offs = tl.arange(0, 1024)
        step = tl.load(step_ptr)
        bad = tl.zeros([1024], dtype=tl.int32)
        for r in tl.static_range(WS):
            row = (
                local_ptr.to(tl.pointer_type(tl.uint32))
                + (r * tl.num_programs(axis=0) + pid) * 1024
            )
            expected = (step * 65536 + r * 1024 + offs).to(tl.uint32)
            bad += (tl.load(row + offs) != expected).to(tl.int32)
        tl.atomic_add(mismatches_ptr, tl.sum(bad))
        symm_mem_sync_end(barrier_mc_ptr, barrier_local_ptr, tl.num_programs(axis=0), RANK, WS)


def _lag(cycles):
    """Keep this rank's stream busy for ``cycles`` GPU clock cycles (no host sync)."""
    if cycles:
        torch.cuda._sleep(cycles)


@_NEEDS_NVLS
@pytest.mark.parametrize("group_size", [2, 3, 4])
@pytest.mark.parametrize("blocks_per_sm", [0, 4])
def test_once_per_rank_barriers_publish_every_block(group_size, blocks_per_sm):
    """Every block's multicast row is visible on every rank after symm_mem_sync_end, and no
    rank overwrites rows a lagging rank still reads, with one block or with 4 blocks of 1024
    threads per SM (more than are co-resident), in eager launches and CUDA graph replays.

    As above, the buffer spans the world group and the first ``group_size`` ranks barrier
    among themselves (group size 3 pads the rank vector to a power of two).
    """
    if group_size > Utils.world_size:
        pytest.skip(f"needs {group_size} ranks")
    Utils.initialize_model_parallel(1, 1)
    try:
        sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        num_blocks = max(1, blocks_per_sm * sms)
        buf = SymmetricMemoryManager.get_buffer(
            "barrier_test_rows",
            process_group=dist.group.WORLD,
            size_mb=(Utils.world_size * num_blocks * _ROW * 4 + (1 << 20) - 1) >> 20,
        )
        hdl = buf.symm_mem_hdl
        assert hdl is not None, buf.init_failure_reason
        rank = dist.get_rank()
        # Every rank asserts on the group-wide count, so a failure cannot leave ranks waiting.
        bad = torch.zeros(1, dtype=torch.int64, device="cuda")
        if rank < group_size:
            step = torch.zeros(1, dtype=torch.int32, device="cuda")
            mismatches = torch.zeros(1, dtype=torch.int32, device="cuda")
            barrier = barrier_ptrs(hdl)
            launch = dict(RANK=rank, WS=group_size, num_warps=32)

            def one_step(lag_rank):
                _stamp_kernel[(num_blocks,)](hdl.multicast_ptr, *barrier, step, **launch)
                _lag(200_000 if rank == lag_rank else 0)
                _check_kernel[(num_blocks,)](
                    hdl.buffer_ptrs[rank], *barrier, step, mismatches, **launch
                )
                _lag(100_000 if rank == lag_rank else 0)
                step.add_(1)

            for i in range(30):
                one_step(lag_rank=i % group_size)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for i in range(group_size):
                    one_step(lag_rank=i)
            for i in range(20):
                graph.replay()
                one_step(lag_rank=(i + 1) % group_size)
            bad += mismatches + (step != 30 + 20 * (group_size + 1))
        dist.all_reduce(bad)
        assert bad.item() == 0
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        SymmetricMemoryManager.destroy()
        Utils.destroy_model_parallel()


class _CollectiveSequence:
    """One step of the collectives as the inference model chains them on shared buffers.

    TP part (one buffer, every tensor at offset 0): reduce-scatter of partial sums written
    into the buffer, all-gather of its result (an all-reduce), an all-gather with
    barrier_before of a differently shaped tensor over the same bytes, then the fused
    reduce-scatter + residual add + RMSNorm + all-gather. EP part: the MoE metadata kernel
    (with the routing buffer cleared first, as the dispatcher does), the 3-tensor
    all-gather-v and the reduce-scatter-v, with one rank contributing no tokens.

    Every value is a small integer, so the reductions are exact: each output is checked
    against its expected value on the device, and mismatches accumulate. The fused kernel's
    outputs are not integers; they go into a per-step checksum that must not depend on lag.
    """

    H, H2, TOPK = 1024, 1536, 8
    ROWS = (8, 64, 512)  # rows per rank of the TP tensors, per pattern
    TOKEN_SCALE = (1, 40, 160)  # EP tokens per rank, per pattern
    PER_RANK_MAX = 4 * 160

    def __init__(self, group, steps, lag_cycles):
        from megatron.core.inference.communication.torch_symm_triton.kernel_config import (
            ep_collectives_max_num_blocks,
        )

        self.rank, self.ws = dist.get_rank(group), dist.get_world_size(group)
        self.lag_cycles = lag_cycles
        self.step = torch.zeros(1, dtype=torch.int64, device="cuda")
        self.mismatches = torch.zeros(1, dtype=torch.int64, device="cuda")
        self.checksums = torch.zeros(steps, 2, dtype=torch.float64, device="cuda")
        self.ep_max_num_blocks = ep_collectives_max_num_blocks(
            torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count,
            self.ws,
        )
        rows = max(self.ROWS) * self.ws
        mb = lambda nbytes: (nbytes + (1 << 20) - 1) >> 20
        get = lambda key, nbytes: SymmetricMemoryManager.get_buffer(
            key, process_group=group, size_mb=mb(nbytes)
        )
        self.tp = get("seq_tp", rows * max(self.H, self.H2) * 2)
        global_max = self.PER_RANK_MAX * self.ws
        self.agv_h = get("seq_agv_h", global_max * self.H * 2)
        self.agv_r = get("seq_agv_r", global_max * self.TOPK * 8)
        self.agv_p = get("seq_agv_p", global_max * self.TOPK * 4)
        self.rsv = get("seq_rsv", global_max * self.H * 4)
        self.meta = get("seq_meta", self.ws * 4)
        self.step_metadata = torch.zeros(3, dtype=torch.int32, device="cuda")
        self.norm_weight = torch.ones(self.H, dtype=torch.bfloat16, device="cuda")
        # Host-built constants are made before capture (no host copies inside a graph).
        self.expected_metadata = {}
        for pattern in range(len(self.TOKEN_SCALE)):
            counts = self._counts(pattern)
            self.expected_metadata[pattern] = torch.tensor(
                [sum(counts), sum(counts[: self.rank]), max(counts)], device="cuda"
            )
        for b in (self.tp, self.agv_h, self.agv_r, self.agv_p, self.rsv, self.meta):
            assert b.symm_mem_hdl is not None, b.init_failure_reason

    def _counts(self, pattern):
        # Rank 1 is an idle EP rank: it joins every collective with no tokens.
        return [
            0 if r == 1 else ((r + pattern) % 4 + 1) * self.TOKEN_SCALE[pattern]
            for r in range(self.ws)
        ]

    def _pattern(self, rows, cols, rank, mod, row0=0, salt=0, dtype=torch.int64, div=1):
        """((rank * 3 + row + col + step + salt) % mod) / div on the device, rows row0..

        Built as a slice of one more row, so even zero rows have a valid data pointer.
        """
        i = torch.arange(row0, row0 + rows + 1, device="cuda").view(-1, 1)
        j = torch.arange(cols, device="cuda").view(1, -1)
        value = ((rank * 3 + i + j + self.step + salt) % mod).to(dtype)
        return (value / div if div != 1 else value)[:rows]

    def _check(self, out, expected):
        self.mismatches.add_((out != expected.to(out.dtype)).sum())

    def _lag(self, lag_rank, k):
        if self.rank == lag_rank:
            _lag(self.lag_cycles[k % len(self.lag_cycles)])

    def run(self, pattern, lag_rank):
        """Enqueue one step (no host synchronization; capturable)."""
        from megatron.core.inference.communication import torch_symm_triton as st
        from megatron.core.inference.moe.metadata import fused_metadata_update

        rank, ws, H, H2 = self.rank, self.ws, self.H, self.H2
        n = self.ROWS[pattern]
        hdl = self.tp.symm_mem_hdl
        full = sum(self._pattern(n * ws, H, r, 4) for r in range(ws))

        # Reduce-scatter of partials written straight into the buffer, then all-gather.
        x = self.tp.maybe_get_tensor([n * ws, H], torch.bfloat16)["tensor"]
        x.copy_(self._pattern(n * ws, H, rank, 4))
        rs_out = torch.empty(n, H, dtype=torch.bfloat16, device="cuda")
        st.multimem_reduce_scatter(rs_out, x, hdl)
        self._lag(lag_rank, 0)
        self._check(rs_out, full[rank * n : (rank + 1) * n])
        ag_out = self.tp.maybe_get_tensor([n * ws, H], torch.bfloat16)["tensor"]
        st.multimem_all_gather(ag_out, rs_out, hdl)
        self._lag(lag_rank, 1)
        self._check(ag_out, full)

        # Back-to-back all-gather over the bytes every rank just read.
        local2 = self._pattern(16, H2, rank, 16, salt=1).to(torch.bfloat16)
        ag2_out = self.tp.maybe_get_tensor([16 * ws, H2], torch.bfloat16)["tensor"]
        st.multimem_all_gather(ag2_out, local2, hdl, barrier_before=True)
        self._lag(lag_rank, 2)
        self._check(ag2_out, torch.cat([self._pattern(16, H2, r, 16, salt=1) for r in range(ws)]))

        # Fused reduce-scatter + residual add + RMSNorm + all-gather (in place).
        fx = self.tp.maybe_get_tensor([n * ws, H], torch.bfloat16)["tensor"]
        fx.copy_(self._pattern(n * ws, H, rank, 4, salt=2))
        residual = self._pattern(n, H, rank, 8, salt=3).to(torch.bfloat16)
        st.fused_multimem_rs_add_norm_ag(residual, fx, hdl, residual, self.norm_weight, 1e-5)
        self._lag(lag_rank, 3)
        weights = torch.arange(1, n * ws * H + 1, device="cuda", dtype=torch.float64)
        checksum = torch.stack(
            [
                (fx.double().flatten() * weights).sum(),
                (residual.double().flatten() * weights[: n * H]).sum(),
            ]
        )
        self.checksums.index_copy_(0, self.step, checksum.view(1, 2))

        # EP: metadata, all-gather-v (3 tensors), reduce-scatter-v.
        counts = self._counts(pattern)
        offsets = [sum(counts[:r]) for r in range(ws)]
        local, total = counts[rank], sum(counts)
        self.agv_r.maybe_get_tensor([self.PER_RANK_MAX * ws, self.TOPK], torch.int64)[
            "tensor"
        ].fill_(-1)
        meta = self.meta.maybe_get_tensor([ws], torch.int32)
        fused_metadata_update(local, meta["tensor"], meta["handle"], self.step_metadata)
        self._lag(lag_rank, 4)
        self._check(self.step_metadata, self.expected_metadata[pattern])
        hidden = self._pattern(local, H, rank, 8, salt=4, dtype=torch.bfloat16)
        routing = self._pattern(local, self.TOPK, rank, 1000, salt=5)
        probs = self._pattern(local, self.TOPK, rank, 64, salt=6, dtype=torch.float32, div=64)
        out = [
            b.maybe_get_tensor([self.PER_RANK_MAX * ws, w], dt)
            for b, w, dt in (
                (self.agv_h, H, torch.bfloat16),
                (self.agv_r, self.TOPK, torch.int64),
                (self.agv_p, self.TOPK, torch.float32),
            )
        ]
        st.multimem_all_gatherv_3tensor(
            out[0]["tensor"],
            out[1]["tensor"],
            out[2]["tensor"],
            hidden,
            routing,
            probs,
            out[0]["handle"],
            out[1]["handle"],
            out[2]["handle"],
            rank_token_offset=self.step_metadata[1:2],
            ep_max_tokens=self.step_metadata[2:3],
            per_rank_max_tokens=self.PER_RANK_MAX,
            max_num_blocks=self.ep_max_num_blocks,
        )
        self._lag(lag_rank, 5)
        for r in range(ws):
            rows = slice(offsets[r], offsets[r] + counts[r])
            self._check(out[0]["tensor"][rows], self._pattern(counts[r], H, r, 8, salt=4))
            self._check(
                out[1]["tensor"][rows], self._pattern(counts[r], self.TOPK, r, 1000, salt=5)
            )
            self._check(
                out[2]["tensor"][rows],
                self._pattern(counts[r], self.TOPK, r, 64, salt=6, dtype=torch.float32, div=64),
            )
        self._check(out[1]["tensor"][total:], torch.full((1,), -1, device="cuda"))

        partial = self.rsv.maybe_get_tensor([total, H], torch.float32)
        partial["tensor"].copy_(self._pattern(total, H, rank, 4, salt=7))
        rsv_out = torch.empty(local + 1, H, dtype=torch.float32, device="cuda")[:local]
        st.multimem_reduce_scatter_v(
            rsv_out,
            partial["tensor"],
            partial["handle"],
            self.step_metadata[1:2],
            self.step_metadata[2:3],
            self.PER_RANK_MAX,
            max_num_blocks=self.ep_max_num_blocks,
        )
        self._lag(lag_rank, 6)
        self._check(
            rsv_out,
            sum(self._pattern(local, H, r, 4, row0=offsets[rank], salt=7) for r in range(ws)),
        )
        self.step.add_(1)


@_NEEDS_NVLS
@pytest.mark.parametrize("cuda_graphs", [False, True])
@torch.inference_mode()
def test_collectives_with_a_lagging_rank(cuda_graphs):
    """The collectives chained on shared buffers stay exact, and the fused kernel's results do
    not change, when one rank sleeps after every collective (eager: the lagging rank rotates;
    graphs: the captured steps lag on rank 0, and eager steps run between replays)."""
    Utils.initialize_model_parallel(1, 1)
    group = dist.group.WORLD
    steps = 48
    try:
        checksums = {}
        for lag in (False, True):
            seq = _CollectiveSequence(group, steps, (60_000, 250_000, 0, 400_000) if lag else (0,))
            lag_rank = lambda i: i % seq.ws if lag else -1
            if not cuda_graphs:
                for i in range(steps):
                    seq.run(pattern=i % 3, lag_rank=lag_rank(i))
            else:
                for i in range(3):  # compile every pattern before capture
                    seq.run(pattern=i, lag_rank=lag_rank(i))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    seq.run(pattern=1, lag_rank=0 if lag else -1)
                    seq.run(pattern=2, lag_rank=0 if lag else -1)
                for k in range(3, steps - 2, 3):
                    graph.replay()
                    seq.run(pattern=k % 3, lag_rank=lag_rank(k))
            bad = seq.mismatches.clone()
            dist.all_reduce(bad)  # every rank fails together
            assert bad.item() == 0, (lag, bad.item())
            checksums[lag] = seq.checksums.clone()
            dist.barrier()
            SymmetricMemoryManager.destroy()
        changed = (checksums[True] != checksums[False]).sum().view(1)
        dist.all_reduce(changed)
        assert changed.item() == 0, f"{changed.item()} fused-kernel checksums changed under lag"
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        SymmetricMemoryManager.destroy()
        Utils.destroy_model_parallel()
