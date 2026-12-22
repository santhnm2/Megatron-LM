# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Direct NIXL backend for disaggregated prefill/decode KV transfer.

Each rank registers its paged KV buffer once, exports NIXL peer metadata, and
the decode side pulls source block ranges directly into its local KV blocks.

Backend selection belongs in ``transfer_backends.base`` and is supplied
explicitly by the launcher.
"""

from __future__ import annotations

import base64
import ctypes
import functools
import importlib.metadata as importlib_metadata
import logging
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from megatron.core.inference.disaggregation.kv_reshard import KVShardLayout, plan_kv_reshard
from megatron.core.inference.disaggregation.ssm_reshard import (
    SSMReshardTransfer,
    SSMShardLayout,
    coalesced_ssm_plan,
)
from megatron.core.inference.disaggregation.transfer_backends.base import (
    TransferStartError,
    compute_buffer_geometry,
)
from megatron.core.inference.disaggregation.utils import transfer_peer_records

logger = logging.getLogger(__name__)


def _detect_nixl_variant(api_module_name: str) -> Optional[str]:
    """Return the installed distribution that provides the active NIXL API module."""
    package_name = api_module_name.split(".", maxsplit=1)[0]
    for distribution_name in importlib_metadata.packages_distributions().get(package_name, []):
        normalized = distribution_name.lower().replace("-", "_")
        if normalized.startswith("nixl_cu"):
            return normalized
    return None


try:
    from nixl import _api as _nixl_api  # type: ignore[import-not-found]

    nixl_agent = _nixl_api.nixl_agent
    nixl_agent_config = _nixl_api.nixl_agent_config
    _NIXL_VARIANT = _detect_nixl_variant(_nixl_api.__name__)

    _HAVE_NIXL = True
except ImportError:
    _nixl_api = None  # type: ignore[assignment]
    nixl_agent = None  # type: ignore[assignment]
    nixl_agent_config = None  # type: ignore[assignment]
    _NIXL_VARIANT = None
    _HAVE_NIXL = False


# NIXL exposes polling, not a blocking wait. A long stall usually means peer or
# fabric failure, so cap the wait.
_POLL_INTERVAL_S = 0.0005  # 0.5 ms
_POLL_TIMEOUT_S = 30.0


def _contiguous_block_runs(
    src_block_ids: np.ndarray, dst_block_ids: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group block pairs into runs consecutive on both sides.

    Returns:
        The source start, destination start, and block count of each run, as int64 arrays.
    """
    if len(src_block_ids) == 0:
        return src_block_ids, dst_block_ids, src_block_ids
    run_ends = np.flatnonzero((np.diff(src_block_ids) != 1) | (np.diff(dst_block_ids) != 1))
    starts = np.concatenate(([0], run_ends + 1))
    counts = np.diff(starts, append=len(src_block_ids))
    return src_block_ids[starts], dst_block_ids[starts], counts


def _xfer_desc_array(addresses: np.ndarray, lengths: Any, device_id: int) -> np.ndarray:
    """Build an Nx3 (address, length, device) NIXL descriptor array in `addresses` order.

    Building descriptors as one array keeps a transfer of thousands of ranges from
    creating a Python tuple per range. `lengths` broadcasts against `addresses`.
    """
    descs = np.empty(addresses.shape + (3,), dtype=np.uint64)
    descs[..., 0] = addresses
    descs[..., 1] = lengths
    descs[..., 2] = device_id
    return descs.reshape(-1, 3)


def _read_only(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


@functools.lru_cache(maxsize=256)
def _outer_offsets(start: int, count: int, stride: int) -> np.ndarray:
    """Byte offsets of outer slices `start .. start + count - 1` (static per buffer)."""
    return _read_only(np.arange(start, start + count, dtype=np.int64) * stride)


def _ssm_transfer_ranges(transfers: Tuple[SSMReshardTransfer, ...]) -> np.ndarray:
    """Read-only [transfers, 5] int64 rows: src layer, dst layer, src start, dst start, width."""
    return _read_only(
        np.array(
            [
                (t.src_layer, t.dst_layer, t.src_lo, t.dst_lo, t.src_hi - t.src_lo)
                for t in transfers
            ],
            dtype=np.int64,
        ).reshape(-1, 5)
    )


@functools.lru_cache(maxsize=256)
def _ssm_pull_plan(
    sources: Tuple[SSMShardLayout, ...], local: SSMShardLayout, state_kind: str
) -> Tuple[Tuple[int, np.ndarray], ...]:
    """Coalesced ranges of one SSM state kind to read from each source rank.

    Validates that the ranges tile every local layer exactly and stay inside one
    layer slot on both sides. Layouts are static, so the result is cached.

    Returns:
        Each source rank with its ranges as `_ssm_transfer_ranges` rows.
    """
    is_conv = state_kind == "conv"

    def width(layout: SSMShardLayout) -> int:
        return layout.conv_dim_local if is_conv else layout.nheads_local

    by_rank = {source.global_rank: source for source in sources}
    transfers = [t for t in coalesced_ssm_plan(sources, (local,)) if t.is_conv == is_conv]
    for layer in range(local.num_layers):
        intervals = sorted((t.dst_lo, t.dst_hi) for t in transfers if t.dst_layer == layer)
        if not intervals or intervals[0][0] != 0 or intervals[-1][1] != width(local):
            raise ValueError(f"incomplete SSM {state_kind} coverage for layer {layer}")
        if any(a[1] != b[0] for a, b in zip(intervals, intervals[1:])):
            raise ValueError(f"non-contiguous SSM {state_kind} coverage for layer {layer}")
    for t in transfers:
        source = by_rank[t.src_rank]
        if not (
            0 <= t.src_lo < t.src_hi <= width(source)
            and 0 <= t.dst_lo < t.dst_hi <= width(local)
            and t.src_hi - t.src_lo == t.dst_hi - t.dst_lo
            and 0 <= t.src_layer < source.num_layers
            and 0 <= t.dst_layer < local.num_layers
        ):
            raise ValueError(f"SSM transfer {t} is outside a layer slot")
    ranks = sorted({t.src_rank for t in transfers})
    return tuple(
        (rank, _ssm_transfer_ranges(tuple(t for t in transfers if t.src_rank == rank)))
        for rank in ranks
    )


def _validate_ucx_transport_config(memory_buffer: torch.Tensor) -> None:
    """Configure safe UCX memory detection and reject host-only transports."""
    # Explicit registration makes the UCX memtype cache unnecessary and avoids
    # stale host classifications for reused CUDA virtual addresses.
    os.environ.setdefault("UCX_MEMTYPE_CACHE", "n")

    if not memory_buffer.is_cuda:
        return

    configured_tls = os.environ.get("UCX_TLS")
    if not configured_tls:
        return

    tokens = {
        token.strip().lower().lstrip("\\")
        for token in configured_tls.lstrip("^").split(",")
        if token.strip()
    }
    cuda_transports = {"cuda_copy", "cuda_ipc", "gdr_copy"}
    if configured_tls.startswith("^"):
        excludes_all_cuda = "cuda" in tokens or cuda_transports.issubset(tokens)
        if not excludes_all_cuda:
            return
    elif "all" in tokens or "cuda" in tokens or tokens & cuda_transports:
        return

    raise RuntimeError(
        f"UCX_TLS={configured_tls!r} does not enable a CUDA transport for NIXL GPU "
        "buffers. Remove the override to let UCX select transports automatically, or "
        "include a CUDA transport such as cuda_copy or cuda_ipc."
    )


# UCX releases before 1.22 call cuEventQuery on the never-initialized event of a
# pending cuda_ipc/cuda_copy flush descriptor when they arm a worker
# (openucx/ucx#11499). NIXL's progress thread arms the worker while this rank
# posts and polls transfers, so under concurrent pulls those releases crash the
# process with SIGSEGV inside ucp_worker_arm.
_MIN_UCX_VERSION = (1, 22)


def _loaded_ucx_versions() -> List[Tuple[str, Tuple[int, int, int]]]:
    """Return (path, version) for every libucp mapped into this process.

    Copies bundled with the active NIXL package are returned alone when present,
    since those are the ones its UCX backend uses.
    """
    try:
        with open("/proc/self/maps", encoding="utf-8") as maps:
            paths = sorted(
                {
                    line.split()[-1]
                    for line in maps
                    if os.path.basename(line.split()[-1]).startswith("libucp")
                }
            )
    except OSError:
        return []
    if _nixl_api is not None:
        site_dir = os.path.dirname(os.path.dirname(os.path.realpath(_nixl_api.__file__)))
        bundled = [path for path in paths if path.startswith(site_dir + os.sep)]
        paths = bundled or paths
    versions = []
    for path in paths:
        try:
            get_version = ctypes.CDLL(path).ucp_get_version
        except (OSError, AttributeError):
            continue
        parts = [ctypes.c_uint() for _ in range(3)]
        get_version(*(ctypes.byref(part) for part in parts))
        versions.append((path, tuple(part.value for part in parts)))
    return versions


def _validate_ucx_runtime_version(versions: List[Tuple[str, Tuple[int, int, int]]]) -> None:
    """Reject a UCX runtime whose worker arming races NIXL's progress thread."""
    if not versions:
        logger.warning("Could not determine the UCX version used by NIXL")
        return
    for path, version in versions:
        if version[:2] < _MIN_UCX_VERSION:
            found = ".".join(str(v) for v in version)
            required = ".".join(str(v) for v in _MIN_UCX_VERSION)
            raise RuntimeError(
                f"NIXL loaded UCX {found} from {path}. UCX releases before {required} can "
                "crash NIXL's progress thread with a segmentation fault during concurrent "
                "transfers (openucx/ucx#11499). Install a NIXL build that bundles or links "
                f"UCX >= {required} (for example `pip install 'nixl-cu13>=1.4'`)."
            )


def _validate_nixl_cuda_support(agent: Any, memory_buffer: torch.Tensor) -> None:
    """Reject a NIXL/UCX runtime that cannot safely register CUDA memory."""
    if not memory_buffer.is_cuda:
        return

    cuda_version = torch.version.cuda
    if cuda_version and _NIXL_VARIANT:
        expected_variant = f"nixl_cu{cuda_version.split('.', maxsplit=1)[0]}"
        if _NIXL_VARIANT.startswith("nixl_cu") and _NIXL_VARIANT != expected_variant:
            expected_package = expected_variant.replace("_", "-")
            raise RuntimeError(
                f"PyTorch uses CUDA {cuda_version}, but NIXL selected {_NIXL_VARIANT}. "
                f"Install the matching backend with `pip install {expected_package}` "
                "before starting a disaggregated worker. A mismatched NIXL backend can make "
                "UCX classify GPU buffers as host memory."
            )

    get_memory_types = getattr(agent, "get_backend_mem_types", None)
    if get_memory_types is None:
        return
    ucx_memory_types = {str(mem_type).lower() for mem_type in get_memory_types("UCX")}
    if not any("cuda" in mem_type or "vram" in mem_type for mem_type in ucx_memory_types):
        raise RuntimeError(
            "The NIXL UCX backend does not report CUDA/VRAM memory support "
            f"(reported memory types: {sorted(ucx_memory_types)}). Install a NIXL backend "
            "built for this CUDA major version, or rebuild UCX with `--with-cuda=<cuda-root>`."
        )


@dataclass
class NixlPullHandle:
    """Pollable handle for one logical pull made of one or more NIXL transfers."""

    agent: Any
    xfers: List[Any]
    contexts: List[str]
    submitted_at: float
    timeout_s: float = _POLL_TIMEOUT_S
    done: bool = False
    error: Optional[str] = None
    # xfers[:settled] reached a terminal state and were released; the engine polls every
    # step, so a poll re-checks only the transfers that are still in flight.
    settled: int = 0
    failed_contexts: Optional[List[str]] = None

    @property
    def storage_safe(self) -> bool:
        """Whether every operation has stopped accessing its buffers."""

        return self.done

    def poll(self) -> bool:
        """Return True if every transfer has settled, without blocking."""
        if self.done:
            if self.error is not None:
                raise RuntimeError(self.error)
            return True

        while self.settled < len(self.xfers):
            xfer = self.xfers[self.settled]
            state = self.agent.check_xfer_state(xfer)
            if state not in ("DONE", "ERR"):
                # Stop at the first transfer in flight; later ones are checked once it settles.
                if time.perf_counter() - self.submitted_at > self.timeout_s:
                    pending = [f"{ctx}: in flight" for ctx in self.contexts[self.settled :]]
                    raise TimeoutError(
                        f"NIXL transfer timed out after {self.timeout_s}s; pending={pending}"
                    )
                return False
            if state == "ERR":
                self.failed_contexts = (self.failed_contexts or []) + [self.contexts[self.settled]]
            self.settled += 1
            try:
                self.agent.release_xfer_handle(xfer)
            except Exception:  # noqa: BLE001 - the transfer itself is terminal
                logger.exception(
                    "NIXL release_xfer_handle failed (%s)", self.contexts[self.settled - 1]
                )

        self.done = True
        if self.failed_contexts:
            self.error = f"NIXL transfer failed ({', '.join(self.failed_contexts)})"
            raise RuntimeError(self.error)
        return True

    def wait(self) -> None:
        """Block until the transfer completes; NIXL has no blocking wait, so
        poll with a short sleep to avoid monopolizing a CPU core."""
        while not self.poll():
            time.sleep(_POLL_INTERVAL_S)


class _QueuedPull:
    """A read remains transport-owned from queueing through terminal completion.

    Only the engine polls and releases transfers. A future completing means the
    worker finished posting the read, not that the destination is ready.
    """

    def __init__(self, owner: _NixlAgentContext, posted: Future[NixlPullHandle]) -> None:
        self._owner = owner
        self._posted = posted
        self._queued_at = time.perf_counter()

    @property
    def storage_safe(self) -> bool:
        """Keep slots pinned even if the worker has yet to post the first read."""
        if not self._posted.done():
            return False
        error = self._posted.exception()
        if error is not None:
            return not isinstance(error, TransferStartError) or error.storage_safe
        return self._posted.result().storage_safe

    def poll(self) -> bool:
        """Make progress without waiting for the submission thread."""
        if not self._posted.done():
            if time.perf_counter() - self._queued_at > _POLL_TIMEOUT_S:
                raise TimeoutError("NIXL read submission timed out")
            return False
        error = self._posted.exception()
        handle = self._posted.result() if error is None else None
        if handle is not None and handle.done:
            return handle.poll()
        if not self._owner.agent_lock.acquire(blocking=False):
            if time.perf_counter() - self._queued_at > _POLL_TIMEOUT_S:
                raise TimeoutError("NIXL agent busy during read completion")
            return False
        try:
            if isinstance(error, TransferStartError):
                # Keep cleanup handles behind this same lock, including when
                # the engine revisits a quarantined import after a timeout.
                for cleanup in error.cleanup_handles:
                    if not cleanup.storage_safe and not cleanup.poll():
                        return False
                raise RuntimeError(f"NIXL read submission failed: {error}") from error
            if error is not None:
                raise error
            return handle.poll()
        finally:
            self._owner.agent_lock.release()
            if self.storage_safe:
                self._owner.pending.discard(self)

    def wait(self) -> None:
        """Drain a cancelled or failed import before recycling its buffers."""
        while not self.poll():
            time.sleep(_POLL_INTERVAL_S)


class _NixlAgentContext:
    """NIXL resources shared by the state buffers on one rank."""

    def __init__(self, agent_name: str):
        # One-sided reads require the passive peer to make transport progress.
        # A single shared progress thread avoids contention with model execution
        # while still progressing KV, convolution-state, and SSM-state transfers.
        agent_config = nixl_agent_config(enable_prog_thread=True)
        self.agent_name = agent_name
        self.agent = nixl_agent(agent_name, agent_config)
        # The UCX backend library is loaded once the agent exists.
        _validate_ucx_runtime_version(_loaded_ucx_versions())
        self.known_peers: Dict[str, Any] = {}
        self.ref_count = 0
        # Exported metadata snapshots the agent's registrations, and peers load
        # an agent once by name, so a later registration would be unreachable.
        self.metadata_exported = False
        # KV, DSA and both recurrent buffers share the same agent and worker.
        self.worker: Optional[ThreadPoolExecutor] = None
        self.agent_lock = threading.Lock()
        self.pending: set[_QueuedPull] = set()

    def drain(self) -> None:
        """Finish posted reads before deregistering any of the shared buffers."""
        if self.worker is None:
            return
        # Stop accepting work, but keep the submission timeout active while draining.
        self.worker.shutdown(wait=False)
        for pull in list(self.pending):
            try:
                pull.wait()
            except Exception:
                if not pull.storage_safe:
                    raise
                logger.exception("NIXL read failed while draining a closing agent")
        self.worker.shutdown(wait=True)

    def acquire(self) -> Any:
        """Retain the shared agent for one buffer registration."""
        if self.agent is None:
            raise RuntimeError("NIXL agent context is closed")
        self.ref_count += 1
        return self.agent

    def release(self) -> None:
        """Release one registration and drop the agent after the last user closes."""
        if self.ref_count <= 0:
            raise RuntimeError("NIXL agent context released without an owner")
        self.ref_count -= 1
        if self.ref_count == 0:
            self.known_peers.clear()
            self.agent = None


class NixlTransferBackend:
    """Per-buffer registration on a rank's NIXL agent.

    Per-block transfers are descriptor ranges over that registration. Peer
    metadata is exchanged by the control plane and registered lazily on first
    pull.
    """

    name = "nixl"
    is_push = False

    def __init__(
        self,
        agent_name: str,
        memory_buffer: torch.Tensor,
        expected_num_blocks: int,
        tp_size: Optional[int] = None,
        tp_rank: Optional[int] = None,
        num_kv_heads_global: Optional[int] = None,
        heads_per_partition: Optional[int] = None,
        head_dim: Optional[int] = None,
        tokens_per_block: Optional[int] = None,
        global_rank: Optional[int] = None,
        pp_size: Optional[int] = None,
        pp_rank: Optional[int] = None,
        num_layers_global: Optional[int] = None,
        layer_start: Optional[int] = None,
        layer_end: Optional[int] = None,
        ssm_layout: Optional[SSMShardLayout] = None,
        ssm_state_kind: Optional[str] = None,
        _shared_context: Optional[_NixlAgentContext] = None,
    ):
        if not _HAVE_NIXL:
            raise RuntimeError(
                "NixlTransferBackend requires the nixl Python package. Install the "
                "NIXL runtime and `pip install nixl` before launching "
                "disaggregated workers."
            )
        self._memory_buffer = memory_buffer

        # Addressing geometry shared with the other backends.
        geometry = compute_buffer_geometry(
            memory_buffer,
            expected_num_blocks,
            backend_name="NixlTransferBackend",
            tp_size=tp_size,
            tp_rank=tp_rank,
            num_kv_heads_global=num_kv_heads_global,
            heads_per_partition=heads_per_partition,
            head_dim=head_dim,
            tokens_per_block=tokens_per_block,
            global_rank=global_rank,
            pp_size=pp_size,
            pp_rank=pp_rank,
            num_layers_global=num_layers_global,
            layer_start=layer_start,
            layer_end=layer_end,
            ssm_layout=ssm_layout,
            ssm_state_kind=ssm_state_kind,
        )
        self._geometry = geometry
        shape = list(memory_buffer.shape)
        self._buf_ptr = geometry.buf_ptr
        self._element_size = geometry.element_size
        self._device_id = geometry.device_id
        self._outer_stride_bytes = geometry.outer_stride_bytes
        self._num_outer = geometry.num_outer
        self._bytes_per_slice = geometry.bytes_per_slice
        self._blocks_axis = geometry.blocks_axis
        self._num_blocks = geometry.num_blocks
        self._heads_per_partition = geometry.heads_per_partition
        self._head_dim = geometry.head_dim
        self._tokens_per_block = geometry.tokens_per_block
        self._layout = geometry.layout
        self._ssm_layout = ssm_layout
        self._ssm_state_kind = ssm_state_kind

        _validate_ucx_transport_config(memory_buffer)
        if _shared_context is None:
            _shared_context = _NixlAgentContext(agent_name)
        self._agent_context = _shared_context
        self._agent = _shared_context.acquire()
        try:
            _validate_nixl_cuda_support(self._agent, memory_buffer)
            self._reg_handle = self._agent.register_memory(memory_buffer)
        except Exception:
            self._agent = None
            self._agent_context = None
            _shared_context.release()
            raise

        # Peer agent_name -> id returned by add_remote_agent.
        self._known_peers = _shared_context.known_peers

        logger.info(
            "NixlTransferBackend[%s] registered %d-block buffer "
            "(blocks_axis=%d, %d outer-slices/block × %d bytes/slice = "
            "%d bytes/block, device=%d, shape=%s)",
            agent_name,
            self._num_blocks,
            self._blocks_axis,
            self._num_outer,
            self._bytes_per_slice,
            self._num_outer * self._bytes_per_slice,
            self._device_id,
            shape,
        )

    def new_registered_buffer(self, **kwargs) -> "NixlTransferBackend":
        """Register another state buffer on this backend's NIXL agent."""

        if self._agent_context is None:
            raise RuntimeError("cannot register a buffer on a closed NIXL backend")
        if self._agent_context.metadata_exported:
            raise RuntimeError(
                f"NIXL agent {self._agent_context.agent_name!r} already exported its metadata; "
                "register every state buffer before calling export_meta()"
            )
        return type(self)(_shared_context=self._agent_context, **kwargs)

    def export_meta(self) -> Dict[str, Any]:
        """Return JSON/msgpack-safe metadata for shipping to a decode peer.

        Layout fields describe the scatter-gather address ranges needed to pull
        source blocks into decode-owned blocks.
        """
        agent_metadata = self._agent.get_agent_metadata()
        self._agent_context.metadata_exported = True
        meta = {
            "agent_name": self._agent_context.agent_name,
            "agent_metadata_b64": base64.b64encode(agent_metadata).decode("ascii"),
            "base_addr": self._buf_ptr,
            "outer_stride_bytes": self._outer_stride_bytes,
            "device_id": self._device_id,
            "num_outer": self._num_outer,
            "bytes_per_slice": self._bytes_per_slice,
            "blocks_axis": self._blocks_axis,
            "num_blocks": self._num_blocks,
            "heads_per_partition": self._heads_per_partition,
            "head_dim": self._head_dim,
            "tokens_per_block": self._tokens_per_block,
            "element_size": self._element_size,
        }
        if self._layout is not None:
            layer_start, layer_end = self._layout.layer_range()
            meta.update(
                {
                    "global_rank": self._layout.global_rank,
                    "tp_size": self._layout.tp_size,
                    "tp_rank": self._layout.tp_rank,
                    "pp_size": self._layout.pp_size,
                    "pp_rank": self._layout.pp_rank,
                    "num_layers_global": self._layout.num_layers,
                    "num_kv_heads_global": self._layout.num_heads,
                    "layer_start": layer_start,
                    "layer_end": layer_end,
                }
            )
        if self._ssm_layout is not None:
            meta["ssm_layout"] = asdict(self._ssm_layout)
        return meta

    def _ensure_peer_registered(self, peer_meta: Dict[str, Any]) -> str:
        """Register the peer with NIXL on first use; return its agent id."""
        peer_name = peer_meta["agent_name"]
        existing = self._known_peers.get(peer_name)
        if existing is not None:
            return existing
        metadata_b64 = peer_meta.get("agent_metadata_b64")
        if not metadata_b64:
            raise ValueError(f"peer_meta for {peer_name!r} is missing agent_metadata_b64")
        peer_id = self._agent.add_remote_agent(base64.b64decode(metadata_b64))
        resolved = peer_id if peer_id else peer_name
        self._known_peers[peer_name] = resolved
        logger.info(
            "NixlTransferBackend[%s] registered peer %s", self._agent_context.agent_name, peer_name
        )
        return resolved

    def _validate_peer(
        self,
        meta: Dict[str, Any],
        src_block_ids: List[int],
        dst_block_ids: List[int],
        *,
        matched_layout: bool = False,
    ) -> None:
        """Validate block mappings and physical transfer compatibility."""

        if len(src_block_ids) != len(dst_block_ids):
            raise ValueError(
                f"source/destination block_id length mismatch for peer "
                f"{meta.get('agent_name')!r}: {len(src_block_ids)} vs {len(dst_block_ids)}"
            )
        src_blocks = np.asarray(src_block_ids, dtype=np.int64)
        bad = src_blocks[(src_blocks < 0) | (src_blocks >= int(meta["num_blocks"]))]
        if bad.size:
            raise ValueError(f"source block {bad[0]} is outside pool [0, {meta['num_blocks']})")
        dst_blocks = np.asarray(dst_block_ids, dtype=np.int64)
        bad = dst_blocks[(dst_blocks < 0) | (dst_blocks >= self._num_blocks)]
        if bad.size:
            raise ValueError(f"destination block {bad[0]} is outside pool [0, {self._num_blocks})")

        local = {
            "head_dim": self._head_dim,
            "tokens_per_block": self._tokens_per_block,
            "element_size": self._element_size,
            "num_outer": self._num_outer,
            "bytes_per_slice": self._bytes_per_slice,
            "blocks_axis": self._blocks_axis,
            "heads_per_partition": self._heads_per_partition,
        }
        fields = ["head_dim", "tokens_per_block", "element_size"]
        if matched_layout:
            fields.extend(["num_outer", "bytes_per_slice", "blocks_axis", "heads_per_partition"])
        mismatches = [
            f"{field}: peer={meta.get(field)} local={local[field]}"
            for field in fields
            if meta.get(field) is not None
            and local[field] is not None
            and meta.get(field) != local[field]
        ]
        if mismatches:
            kind = "matched-layout" if matched_layout else "transfer"
            raise ValueError(f"{kind} geometry mismatch: {', '.join(mismatches)}")

    @staticmethod
    def _kv_layout_from_meta(meta: Dict[str, Any]) -> KVShardLayout:
        """Reconstruct a main-planner KV layout from peer wire metadata."""

        keys = (
            "global_rank",
            "tp_size",
            "tp_rank",
            "pp_size",
            "pp_rank",
            "num_layers_global",
            "num_kv_heads_global",
            "layer_start",
            "layer_end",
        )
        missing = [key for key in keys if meta.get(key) is None]
        if missing:
            raise ValueError(f"peer metadata missing KV layout fields: {missing}")
        return KVShardLayout(
            num_layers=int(meta["num_layers_global"]),
            num_heads=int(meta["num_kv_heads_global"]),
            tp_size=int(meta["tp_size"]),
            tp_rank=int(meta["tp_rank"]),
            pp_size=int(meta["pp_size"]),
            pp_rank=int(meta["pp_rank"]),
            global_rank=int(meta["global_rank"]),
            layer_start=int(meta["layer_start"]),
            num_local_layers=int(meta["layer_end"]) - int(meta["layer_start"]),
        )

    def enable_async_pulls(self) -> None:
        """Offload descriptor planning and posting for all buffers on this decode rank."""
        context = self._agent_context
        if context.worker is None:
            context.worker = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="nixl-pull",
                initializer=torch.cuda.set_device,
                initargs=(self._device_id,),
            )

    def begin_pull_blocks(
        self, peer_meta: Any, src_block_ids: List[int], dst_block_ids: List[int]
    ) -> NixlPullHandle | _QueuedPull:
        """Queue a one-sided read on async decode, retaining the ordinary poll contract."""
        context = self._agent_context
        if context.worker is None:
            return self._begin_pull_blocks(peer_meta, src_block_ids, dst_block_ids)

        def post() -> NixlPullHandle:
            with context.agent_lock:
                return self._begin_pull_blocks(peer_meta, src_block_ids, dst_block_ids)

        pull = _QueuedPull(context, context.worker.submit(post))
        context.pending.add(pull)
        return pull

    def _begin_pull_blocks(
        self, peer_meta: Any, src_block_ids: List[int], dst_block_ids: List[int]
    ) -> NixlPullHandle:
        """Submit a pull and return a handle that can be polled later."""
        if not isinstance(peer_meta, dict) or "pp_metas" not in peer_meta:
            if not src_block_ids and not dst_block_ids:
                return NixlPullHandle(
                    agent=self._agent,
                    xfers=[],
                    contexts=[],
                    submitted_at=time.perf_counter(),
                    done=True,
                )

        xfers: List[Any] = []
        contexts: List[str] = []
        submitted_at = time.perf_counter()
        try:
            if self._ssm_layout is not None:
                state_kind = self._ssm_state_kind
                assert state_kind is not None
                width = (
                    self._ssm_layout.conv_dim_local
                    if state_kind == "conv"
                    else self._ssm_layout.nheads_local
                )
                if (
                    self._heads_per_partition != width
                    or self._num_outer != self._ssm_layout.num_layers
                    or self._blocks_axis != 1
                ):
                    raise ValueError(f"local {state_kind} geometry does not match its SSM layout")

                sources = []
                peers_by_rank = {}
                for meta, blocks in transfer_peer_records(peer_meta, src_block_ids):
                    raw_layout = meta.get("ssm_layout")
                    if not isinstance(raw_layout, dict):
                        raise ValueError("peer metadata is missing ssm_layout")
                    layout = SSMShardLayout(**raw_layout)
                    self._validate_peer(meta, blocks, dst_block_ids)
                    peer_width = (
                        layout.conv_dim_local if state_kind == "conv" else layout.nheads_local
                    )
                    if (
                        meta.get("heads_per_partition") != peer_width
                        or int(meta["num_outer"]) != layout.num_layers
                        or int(meta["blocks_axis"]) != 1
                    ):
                        raise ValueError(
                            f"peer {state_kind} geometry does not match its SSM layout"
                        )
                    if layout.global_rank in peers_by_rank:
                        raise ValueError(
                            f"duplicate source global_rank={layout.global_rank} " "in SSM metadata"
                        )
                    sources.append(layout)
                    peers_by_rank[layout.global_rank] = (meta, blocks)
                if not sources:
                    raise ValueError("SSM handoff contains no source peer metadata")

                # One NIXL request per source peer carrying all of its ranges: per-request
                # setup and completion polling cost far more than a descriptor.
                for src_rank, ranges in _ssm_pull_plan(
                    tuple(sources), self._ssm_layout, state_kind
                ):
                    meta, blocks = peers_by_rank[src_rank]
                    xfer, ctx = self._begin_ssm_transfer(meta, blocks, dst_block_ids, ranges)
                    xfers.append(xfer)
                    contexts.append(ctx)
            elif self._layout is not None:
                sources = []
                peers_by_rank = {}
                for meta, blocks in transfer_peer_records(peer_meta, src_block_ids):
                    layout = self._kv_layout_from_meta(meta)
                    self._validate_peer(meta, blocks, dst_block_ids)
                    if meta.get("heads_per_partition") != layout.local_num_heads():
                        raise ValueError("peer heads_per_partition does not match its KV layout")
                    # A pipeline stage without KV-cache layers owns no layer and sources no
                    # transfer, though its buffer keeps one placeholder plane.
                    peer_num_layers = layout.local_num_layers()
                    if peer_num_layers and int(meta["num_outer"]) % peer_num_layers:
                        raise ValueError("peer num_outer is not divisible by its local layer count")
                    if layout.global_rank in peers_by_rank:
                        raise ValueError(
                            f"duplicate source global_rank={layout.global_rank} in KV metadata"
                        )
                    sources.append(layout)
                    peers_by_rank[layout.global_rank] = (meta, blocks, layout)
                if not sources:
                    raise ValueError("KV handoff contains no source peer metadata")

                # A destination stage without KV-cache layers receives no transfer.
                local_num_layers = self._layout.local_num_layers()
                local_planes = self._num_outer // local_num_layers if local_num_layers else 0
                for transfer in plan_kv_reshard(sources, [self._layout]):
                    meta, blocks, source_layout = peers_by_rank[transfer.src_rank]
                    source_planes = int(meta["num_outer"]) // source_layout.local_num_layers()
                    if source_planes != local_planes:
                        raise ValueError(
                            f"outer-plane mismatch peer={source_planes} local={local_planes}"
                        )

                    src_layers = transfer.src_layer_slice(source_layout)
                    dst_layers = transfer.dst_layer_slice(self._layout)
                    src_heads = transfer.src_head_slice(source_layout)
                    dst_heads = transfer.dst_head_slice(self._layout)
                    layer_count = src_layers.stop - src_layers.start
                    head_count = src_heads.stop - src_heads.start
                    full_heads = (
                        src_heads.start == 0
                        and src_heads.stop == source_layout.local_num_heads()
                        and dst_heads.start == 0
                        and dst_heads.stop == self._layout.local_num_heads()
                        and int(meta["bytes_per_slice"]) == self._bytes_per_slice
                    )
                    full_layers = (
                        src_layers.start == 0
                        and src_layers.stop == source_layout.local_num_layers()
                        and dst_layers.start == 0
                        and dst_layers.stop == self._layout.local_num_layers()
                    )
                    if full_heads and full_layers:
                        xfer, ctx = self._begin_transfer(
                            meta, blocks, dst_block_ids, 0, 0, self._num_outer
                        )
                        xfers.append(xfer)
                        contexts.append(ctx)
                        continue
                    if not full_heads and (int(meta["blocks_axis"]) != 2 or self._blocks_axis != 2):
                        raise NotImplementedError(
                            "KV head resharding requires the [2, L, B, T, H, d] layout"
                        )

                    for plane in range(local_planes):
                        xfer, ctx = self._begin_transfer(
                            meta,
                            blocks,
                            dst_block_ids,
                            plane * source_layout.local_num_layers() + src_layers.start,
                            plane * self._layout.local_num_layers() + dst_layers.start,
                            layer_count,
                            0 if full_heads else src_heads.start,
                            0 if full_heads else dst_heads.start,
                            0 if full_heads else head_count,
                        )
                        xfers.append(xfer)
                        contexts.append(ctx)
            else:
                records = transfer_peer_records(peer_meta, src_block_ids)
                if len(records) != 1:
                    raise ValueError("matched-layout transfer requires exactly one source peer")
                meta, blocks = records[0]
                self._validate_peer(meta, blocks, dst_block_ids, matched_layout=True)
                xfer, ctx = self._begin_transfer(meta, blocks, dst_block_ids, 0, 0, self._num_outer)
                xfers.append(xfer)
                contexts.append(ctx)
        except Exception as exc:
            storage_safe = not isinstance(exc, TransferStartError) or exc.storage_safe
            unsafe_cleanup = None
            if xfers:
                cleanup = NixlPullHandle(
                    agent=self._agent, xfers=xfers, contexts=contexts, submitted_at=submitted_at
                )
                try:
                    cleanup.wait()
                except Exception:
                    # Tell the owner not to recycle the destination storage while
                    # an already-submitted transfer may still write to it.
                    if not cleanup.storage_safe:
                        storage_safe = False
                        unsafe_cleanup = cleanup
            if isinstance(exc, TransferStartError):
                if unsafe_cleanup is not None:
                    exc.resources = (unsafe_cleanup, exc.resources)
                    exc.cleanup_handles.append(unsafe_cleanup)
                raise
            if not storage_safe:
                raise TransferStartError(
                    str(exc),
                    storage_safe=False,
                    resources=unsafe_cleanup,
                    cleanup_handles=[unsafe_cleanup],
                ) from exc
            raise
        return NixlPullHandle(
            agent=self._agent, xfers=xfers, contexts=contexts, submitted_at=submitted_at
        )

    def _begin_transfer(
        self,
        peer_meta: Dict[str, Any],
        src_block_ids: List[int],
        dst_block_ids: List[int],
        src_o_start: int,
        dst_o_start: int,
        n_outer: int,
        src_h0: int = 0,
        dst_h0: int = 0,
        n_heads: int = 0,
    ) -> tuple[Any, str]:
        """Submit one full-slice or head-fragment NIXL transfer."""
        pm = peer_meta
        peer_base = pm["base_addr"]
        peer_device_id = pm.get("device_id", 0)
        peer_bps = pm["bytes_per_slice"]
        peer_os = pm["outer_stride_bytes"]
        peer_id = self._ensure_peer_registered(pm)

        bps = self._bytes_per_slice
        local_os = self._outer_stride_bytes

        src_blocks = np.asarray(src_block_ids, dtype=np.int64)
        dst_blocks = np.asarray(dst_block_ids, dtype=np.int64)
        src_outer_offsets = _outer_offsets(src_o_start, n_outer, peer_os)
        dst_outer_offsets = _outer_offsets(dst_o_start, n_outer, local_os)

        if n_heads == 0:
            # One descriptor per outer slice and run of blocks: within an outer slice,
            # consecutive blocks are adjacent, so consecutive source blocks read into
            # consecutive destination blocks are one contiguous range on each side.
            # Fewer, larger descriptors cut per-descriptor transport cost (UCX cuda_ipc
            # issues one copy per descriptor). Descriptors are ordered run-major.
            if peer_bps == bps:
                src_starts, dst_starts, counts = _contiguous_block_runs(src_blocks, dst_blocks)
            else:
                src_starts, dst_starts = src_blocks, dst_blocks
                counts = np.ones(len(src_blocks), dtype=np.int64)
            src_descs = _xfer_desc_array(
                peer_base + src_starts[:, None] * peer_bps + src_outer_offsets[None, :],
                (counts * peer_bps)[:, None],
                peer_device_id,
            )
            dst_descs = _xfer_desc_array(
                self._buf_ptr + dst_starts[:, None] * bps + dst_outer_offsets[None, :],
                (counts * bps)[:, None],
                self._device_id,
            )
            ctx = (
                f"matched peer={peer_id} outer[{src_o_start}:+{n_outer}] "
                f"blocks={len(src_block_ids)}"
            )
        else:
            # Head sub-range copy: one descriptor per token, ordered (block, outer, token).
            assert self._head_dim is not None
            assert self._heads_per_partition is not None
            assert self._tokens_per_block is not None
            d_bytes = self._head_dim * self._element_size
            local_token_stride = self._heads_per_partition * d_bytes
            peer_token_stride = pm["heads_per_partition"] * d_bytes
            tokens = np.arange(self._tokens_per_block, dtype=np.int64)
            frag_bytes = n_heads * d_bytes
            src_slices = (
                peer_base + src_blocks[:, None] * peer_bps + src_outer_offsets[None, :]
            ) + src_h0 * d_bytes
            dst_slices = (
                self._buf_ptr + dst_blocks[:, None] * bps + dst_outer_offsets[None, :]
            ) + dst_h0 * d_bytes
            src_descs = _xfer_desc_array(
                src_slices[:, :, None] + tokens * peer_token_stride, frag_bytes, peer_device_id
            )
            dst_descs = _xfer_desc_array(
                dst_slices[:, :, None] + tokens * local_token_stride, frag_bytes, self._device_id
            )
            ctx = (
                f"reshard peer={peer_id} outer[{src_o_start}:+{n_outer}] "
                f"heads[{src_h0}:+{n_heads}] blocks={len(src_block_ids)}"
            )

        return self._submit_read(peer_id, src_descs, dst_descs, ctx)

    def _begin_ssm_transfer(
        self,
        peer_meta: Dict[str, Any],
        src_slots: List[int],
        dst_slots: List[int],
        ranges: np.ndarray,
    ) -> tuple[Any, str]:
        """Submit one NIXL READ for every (layer, channel range, slot) from one peer.

        Each of `ranges` (rows of `_ssm_transfer_ranges`) is a channel (conv) or head
        (recurrent) range of one layer's slot (checked by ``_ssm_pull_plan``); a slot's
        per-layer state is contiguous, so each range is one descriptor.
        """
        pm = peer_meta
        peer_id = self._ensure_peer_registered(pm)
        # _validate_peer checked that both sides have the same row (head_dim) size.
        unit = self._head_dim * self._element_size
        peer_base, peer_device_id = pm["base_addr"], pm.get("device_id", 0)
        peer_os, peer_bps = pm["outer_stride_bytes"], pm["bytes_per_slice"]
        src_layers, dst_layers, src_starts, dst_starts, widths = ranges.T
        lengths = widths * unit
        # Ordered slot-major, then by range.
        src_descs = _xfer_desc_array(
            (peer_base + src_layers * peer_os + src_starts * unit)
            + np.asarray(src_slots, dtype=np.int64)[:, None] * peer_bps,
            lengths,
            peer_device_id,
        )
        dst_descs = _xfer_desc_array(
            (self._buf_ptr + dst_layers * self._outer_stride_bytes + dst_starts * unit)
            + np.asarray(dst_slots, dtype=np.int64)[:, None] * self._bytes_per_slice,
            lengths,
            self._device_id,
        )
        ctx = (
            f"ssm {self._ssm_state_kind} peer={peer_id} ranges={len(ranges)} "
            f"slots={len(dst_slots)}"
        )
        return self._submit_read(peer_id, src_descs, dst_descs, ctx)

    def _submit_read(
        self, peer_id: str, src_desc_array: np.ndarray, dst_desc_array: np.ndarray, ctx: str
    ) -> tuple[Any, str]:
        """Post one NIXL READ request (remote ``src_desc_array`` into local ``dst_desc_array``).

        Each array is Nx3 rows of (address, length, device id).
        """
        src_descs = self._agent.get_xfer_descs(src_desc_array, mem_type="VRAM")
        dst_descs = self._agent.get_xfer_descs(dst_desc_array, mem_type="VRAM")
        # READ pulls remote -> local. Signature is (op, local, remote, peer).
        xfer = self._agent.initialize_xfer("READ", dst_descs, src_descs, peer_id)
        try:
            self._agent.transfer(xfer)
        except Exception as exc:
            # The transport may have accepted the operation before surfacing an
            # error, so its destination cannot be proven safe for immediate reuse.
            cleanup = NixlPullHandle(
                agent=self._agent, xfers=[xfer], contexts=[ctx], submitted_at=time.perf_counter()
            )
            raise TransferStartError(
                str(exc),
                storage_safe=False,
                resources=(xfer, src_descs, dst_descs),
                cleanup_handles=[cleanup],
            ) from exc
        return xfer, ctx

    def close(self) -> None:
        """Release this buffer registration and its reference to the shared agent."""
        if self._agent is None:
            return
        agent = self._agent
        agent_context = self._agent_context
        agent_context.drain()
        try:
            agent.deregister_memory(self._reg_handle)
        except Exception:  # noqa: BLE001 - shutdown path
            logger.exception("NixlTransferBackend: deregister_memory failed")
        finally:
            self._agent = None
            self._agent_context = None
            self._known_peers = {}
            self._reg_handle = None
            agent_context.release()
