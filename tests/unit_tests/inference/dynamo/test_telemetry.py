# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from megatron.inference.integrations.dynamo.telemetry import (
    EngineEventReceiver,
    EngineEventReporter,
)


@pytest.mark.parametrize("rank,dp_rank", [(0, None), (0, 0), (8, 1)])
def test_kv_events_bypass_request_coordinator(rank, dp_rank):
    received = []
    ready = threading.Event()

    def observe(kind, payload):
        received.append((kind, payload))
        if len(received) == 2:
            ready.set()

    receiver = EngineEventReceiver(observe, "127.0.0.1")
    address = receiver.start()
    helper = MagicMock()
    engine = SimpleNamespace(rank=rank, context=SimpleNamespace(dynamo_helper=helper))
    reporter = EngineEventReporter(engine, address)
    reporter.start(dp_rank=dp_rank)
    try:
        reporter.observe("ready", {"version": 3})
        listener = helper.add_kv_event_listener.call_args.args[0]
        listener("stored", {"block_hashes": [101]})
        assert ready.wait(timeout=2.0)
        expected = {"block_hashes": [101]}
        if dp_rank is not None:
            expected["dp_rank"] = dp_rank
        assert received == [("ready", {"version": 3}), ("stored", expected)]
    finally:
        receiver.stop()
        reporter.stop()
