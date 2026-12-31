# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bounded host storage for the leftmost rows of the paused decode batch."""

import logging
from dataclasses import dataclass

import torch


@dataclass
class _Snapshot:
    request_id: int
    columns: torch.Tensor
    start: int


class RequestOffload:
    """Keep request metadata, shared pages, the write head and lookahead on device.

    Rows pause left to right and resume right to left. A packed stack thus needs
    neither a second block allocator nor a change to the normal request lifecycle.
    Only the existing KV allocator can publish or invalidate prefix hashes.
    """

    def __init__(self, context, budget_bytes: int):
        buffers = self._buffers(context)
        block_bytes = sum(buf[0].numel() * buf.element_size() for buf in buffers)
        self.capacity = budget_bytes // block_bytes
        if not self.capacity:
            raise ValueError("Request offload budget must fit at least one block")
        self.host = [
            torch.empty(
                (self.capacity, *buf.shape[1:]), dtype=buf.dtype, device="cpu", pin_memory=True
            )
            for buf in buffers
        ]
        self.chunk = max(1, (32 << 20) // block_bytes)
        self.records: list[_Snapshot] = []
        self.used = 0

    @staticmethod
    def _buffers(context):
        buffers = [context.memory_buffer.movedim(2, 0)]
        if context.cache_dsa_indexer_keys:
            buffers.append(context.dsa_memory_buffer.movedim(1, 0))
        return buffers

    def _copy(self, context, ids, start, *, restore):
        """Bound temporary GPU storage. Finish before either side can be reused."""
        device = context.memory_buffer.device
        indexes = ids.to(device=device, dtype=torch.long)
        for gpu, host in zip(self._buffers(context), self.host):
            offset = start
            for group in indexes.split(self.chunk):
                target = host[offset : offset + group.numel()]
                if restore:
                    gpu.index_copy_(0, group, target.to(device, non_blocking=True))
                else:
                    target.copy_(gpu.index_select(0, group), non_blocking=True)
                offset += group.numel()
        torch.cuda.current_stream(device).synchronize()

    def park_overflow(self, context, active_count: int, allowed_to_resume: int) -> int:
        """Keep enough rows on host for the remaining batch to make progress."""
        # Do not park a chunked recovery or the last runnable request. Host
        # exhaustion falls through to the existing minimal eviction planner.
        if context.chunked_prefill_request_id != -1:
            return len(self.records)
        count = context.paused_request_count
        limit = count - int(active_count == 0)
        while len(self.records) < limit:
            pending = slice(len(self.records), count)
            if (
                count - len(self.records) <= allowed_to_resume
                and context._next_decode_block_counts(pending).sum().item()
                <= context.kv_block_allocator.get_allocatable_count()
            ):
                break
            if not self.try_park(context):
                break
        return len(self.records)

    def try_park(self, context) -> bool:
        """Release only sole-owner pages after saving every plane, including draft KV."""
        row = len(self.records)
        allocator = context.kv_block_allocator
        end = max(0, int(context.get_committed_kv_block_counts(row)) - 1)
        blocks = context.request_to_kv_block_ids[row, :end]
        eligible = (blocks >= 0) & (blocks != context.request_last_kv_block_id[row])
        cols = torch.where(eligible)[0]
        if allocator.pc_state is not None:
            refs = allocator.pc_state.block_ref_counts[blocks[cols].long()]
            cols = cols[refs == 1]
        if not cols.numel() or self.used + cols.numel() > self.capacity:
            return False

        ids = blocks[cols]
        self._copy(context, ids, self.used, restore=False)
        self.records.append(_Snapshot(int(context.request_ids[row]), cols, self.used))
        self.used += ids.numel()
        blocks[cols] = -1
        # Under LRU a registered block can remain cached until allocation pressure.
        allocator.release_memory_blocks(ids)
        logging.info("Parked decode row=%d blocks=%d host_blocks=%d", row, ids.numel(), self.used)
        return True

    def restore_suffix(self, context, first: int):
        """Restore into fresh private pages without publishing duplicate prefix hashes."""
        while len(self.records) > first:
            row = len(self.records) - 1
            record = self.records[row]
            assert int(context.request_ids[row]) == record.request_id
            ids = context.kv_block_allocator.allocate_memory_blocks(record.columns.numel())
            assert ids is not None, "Resume did not reserve enough blocks for host KV"
            self._copy(context, ids, record.start, restore=True)
            context.request_to_kv_block_ids[row, record.columns] = ids
            self.discard_suffix(row)
            logging.info(
                "Restored decode row=%d blocks=%d host_blocks=%d", row, ids.numel(), self.used
            )

    def discard_suffix(self, first: int):
        """Drop host ownership on resume, fallback eviction or batch reset."""
        if first < len(self.records):
            self.used = self.records[first].start
            del self.records[first:]
