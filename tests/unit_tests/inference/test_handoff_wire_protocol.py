# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import msgpack
import pytest
import torch

from megatron.core.inference.disaggregation.handoff_wire_protocol import (
    pack_handoff_prompt,
    unpack_handoff_prompt,
)


@pytest.mark.parametrize(
    "prompt",
    [
        [],
        [7],
        list(range(22000)),
        [0, 2**31, 2**63 - 1],
        torch.tensor([3, 1, 4, 1, 5], dtype=torch.int64),
        torch.tensor([3, 1, 4, 1, 5], dtype=torch.int32),
        torch.arange(20, dtype=torch.int64)[::2],  # non-contiguous view
    ],
)
def test_handoff_prompt_round_trips_as_a_cpu_int64_tensor(prompt):
    expected = prompt.tolist() if isinstance(prompt, torch.Tensor) else list(prompt)
    frame = pack_handoff_prompt(prompt)
    # Raw token bytes, not a msgpack int list: one msgpack bin object of 8 bytes per token.
    payload = msgpack.unpackb(frame, raw=False)
    assert isinstance(payload, bytes) and len(payload) == 8 * len(expected)

    tokens = unpack_handoff_prompt(frame)
    assert isinstance(tokens, torch.Tensor)
    assert tokens.dtype == torch.int64 and tokens.device.type == "cpu"
    assert tokens.tolist() == expected
    # Writable and independent of the received frame (the engine keeps it as the prompt).
    tokens.add_(1)
    assert unpack_handoff_prompt(frame).tolist() == expected


def test_handoff_prompt_accepts_legacy_and_string_frames():
    """Control planes that still send a msgpack token list (or a string) keep working."""
    assert unpack_handoff_prompt(msgpack.packb([1, 2, 3], use_bin_type=True)) == [1, 2, 3]
    assert pack_handoff_prompt("hello") == msgpack.packb("hello", use_bin_type=True)
    assert unpack_handoff_prompt(pack_handoff_prompt("hello")) == "hello"


def test_handoff_prompt_rejects_tokens_outside_int64():
    with pytest.raises(OverflowError):
        pack_handoff_prompt([2**63])
