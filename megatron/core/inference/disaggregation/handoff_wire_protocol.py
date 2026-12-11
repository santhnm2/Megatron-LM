# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Wire payload construction and validation for prefill/decode handoff."""

from __future__ import annotations

import array
from typing import Any, Dict, List, Union

import torch

try:
    import msgpack
except ImportError:
    msgpack = None

_NIXL_AGENT_NAME = "agent_name"
_NIXL_AGENT_METADATA = "agent_metadata_b64"


def pack_handoff_prompt(prompt: Union[str, List[int], torch.Tensor]) -> bytes:
    """Pack the prompt frame of a KV handoff (decode request) as raw int64 token bytes.

    A msgpack token list costs one Python int per token to unpack on the decode engine, plus a
    tensor build from that list (about 2 ms for a 22K-token prompt, on the arrival path of
    every request). Raw bytes rebuild the tensor with a single copy (see
    :func:`unpack_handoff_prompt`). The bytes are in native byte order, which the client and
    engine share. A string prompt keeps its msgpack string form.

    Args:
        prompt: Token IDs (a list or a tensor), or a string.

    Returns:
        bytes: The msgpack-encoded frame.
    """
    if isinstance(prompt, torch.Tensor):
        payload = prompt.detach().to(device="cpu", dtype=torch.int64).contiguous().numpy().tobytes()
    elif isinstance(prompt, str):
        payload = prompt
    else:
        payload = array.array("q", prompt).tobytes()
    return msgpack.packb(payload, use_bin_type=True)


def unpack_handoff_prompt(frame: bytes) -> Union[str, List[int], torch.Tensor]:
    """Unpack a KV-handoff prompt frame.

    Raw token bytes (:func:`pack_handoff_prompt`) become a CPU int64 tensor. Frames from
    control planes that still send a msgpack token list (or a string) are returned as is.

    Args:
        frame: The msgpack-encoded prompt frame.

    Returns:
        The prompt: a CPU int64 tensor for raw token bytes, otherwise the decoded object.
    """
    prompt = msgpack.unpackb(frame, raw=False)
    if isinstance(prompt, (bytes, bytearray)):
        if not prompt:
            return torch.empty(0, dtype=torch.int64)  # frombuffer rejects an empty buffer
        # bytearray: torch.frombuffer needs a writable buffer.
        return torch.frombuffer(bytearray(prompt), dtype=torch.int64)
    return prompt


def strip_registered_nixl_agent_metadata(value: Any) -> Any:
    """Remove NIXL agent blobs already registered with the coordinator."""

    if isinstance(value, dict):
        is_agent_record = _NIXL_AGENT_NAME in value
        return {
            key: strip_registered_nixl_agent_metadata(child)
            for key, child in value.items()
            if not (is_agent_record and key == _NIXL_AGENT_METADATA)
        }
    if isinstance(value, list):
        return [strip_registered_nixl_agent_metadata(child) for child in value]
    if isinstance(value, tuple):
        return tuple(strip_registered_nixl_agent_metadata(child) for child in value)
    return value


def _registered_nixl_agents(instance_meta: Any) -> Dict[str, str]:
    """Index agent metadata recursively across TP/PP instance registration."""

    agents: Dict[str, str] = {}

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            name = value.get(_NIXL_AGENT_NAME)
            metadata = value.get(_NIXL_AGENT_METADATA)
            if name is not None and metadata is not None:
                previous = agents.setdefault(name, metadata)
                if previous != metadata:
                    raise ValueError(f"NIXL agent {name!r} has conflicting registered metadata")
            for child in value.values():
                visit(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child)

    visit(instance_meta)
    return agents


def restore_registered_nixl_agent_metadata(value: Any, instance_meta: Any) -> Any:
    """Restore and validate NIXL agent blobs from engine registration."""

    agents = _registered_nixl_agents(instance_meta)

    def restore(child: Any) -> Any:
        if isinstance(child, dict):
            restored = {key: restore(value) for key, value in child.items()}
            name = restored.get(_NIXL_AGENT_NAME)
            if name is None:
                return restored
            registered = agents.get(name)
            if registered is None:
                raise ValueError(f"NIXL agent {name!r} is absent from instance registration")
            supplied = restored.get(_NIXL_AGENT_METADATA)
            if supplied is not None and supplied != registered:
                raise ValueError(
                    f"NIXL agent {name!r} handoff metadata differs from its registration"
                )
            restored[_NIXL_AGENT_METADATA] = registered
            return restored
        if isinstance(child, list):
            return [restore(value) for value in child]
        if isinstance(child, tuple):
            return tuple(restore(value) for value in child)
        return child

    return restore(value)
