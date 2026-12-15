# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the FlashInfer experts writing a BF16 NVLS combine buffer in place.

With inference_moe_combine_precision='bf16' the FlashInfer BF16 CUTLASS and routed MXFP8 experts
finalize straight into the dispatcher's BF16 combine buffer instead of returning a BF16 tensor that
is copied into an FP32 one. The values must be the FP32 path's, bit for bit, in eager mode and
under CUDA-graph replay on a side stream (the shortcut-MoE overlap fork/join). Top-k=1 keeps the
CUTLASS fused finalize off its atomic top-k reduction.
"""

import inspect
from types import SimpleNamespace

import pytest
import torch

from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    pytest.mark.single_rank,
]


@pytest.mark.parametrize("precision", ["bf16", "mxfp8"])
def test_flashinfer_experts_write_bf16_combine_buffer_in_place(precision, monkeypatch):
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("ClampedRelu2 requires SM10x")
    fi = pytest.importorskip("flashinfer.fused_moe")
    from flashinfer.fused_moe import ActivationType

    if not hasattr(ActivationType, "ClampedRelu2") or "clamped_relu2_limit" not in (
        inspect.signature(fi.cutlass_fused_moe).parameters
    ):
        pytest.skip("requires FlashInfer #5696")

    from megatron.core.inference.moe.flashinfer_mxfp8 import prepare_routed_mxfp8_weights
    from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
    from megatron.core.transformer.moe import experts
    from megatron.core.transformer.moe.experts import InferenceGroupedMLP

    seeded()
    rows, hidden, local_experts, clamp_scale = 256, 512, 2, 0.5
    weights = []
    for _ in range(2):
        w = (torch.randn(local_experts, hidden, hidden, device="cuda") / hidden**0.5).bfloat16()
        if precision == "mxfp8":
            parts = [MXFP8Tensor.from_bf16(e, backend="triton") for e in w]
            w = prepare_routed_mxfp8_weights(
                MXFP8Tensor(
                    data=torch.stack([p.data for p in parts]),
                    scale=torch.stack([p.scale for p in parts]),
                    backend="triton",
                    dtype=torch.bfloat16,
                )
            )
        weights.append(w)
    module = SimpleNamespace(
        _uses_mxfp8_weights=precision == "mxfp8",
        _nvfp4_weights=None,
        _fc1_weight=weights[0],
        _fc2_weight=weights[1],
        _flashinfer_activation_type=ActivationType.ClampedRelu2,
        _activation_clamp_scale=clamp_scale,
        _flashinfer_clamp_limit=torch.full(
            (local_experts if precision == "mxfp8" else 1,),
            clamp_scale,
            device="cuda",
            dtype=torch.float32,
        ),
        num_local_experts=local_experts,
        _flashinfer_mxfp8_token_capacity=None,
        _nvls_dispatcher=True,
        ep_group=SimpleNamespace(size=lambda: 2, rank=lambda: 0),
    )
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    # Rows on this rank's experts, on the other rank's, and dispatcher padding (-1).
    routing = (torch.arange(rows, device="cuda", dtype=torch.int32) % 4).view(rows, 1)
    routing[rows - 17 :] = -1
    probabilities = torch.rand(rows, 1, device="cuda", dtype=torch.float32)
    buffers = {
        # NaN-filled so an unwritten row cannot pass.
        dtype: torch.full((rows, hidden), float("nan"), device="cuda", dtype=dtype)
        for dtype in (torch.float32, torch.bfloat16)
    }
    current = {"dtype": torch.float32}
    monkeypatch.setattr(
        experts.NVLSAllGatherVDispatcher,
        "_get_rsv_tensor",
        classmethod(lambda cls: buffers[current["dtype"]]),
    )

    def run(dtype):
        current["dtype"] = dtype
        out = InferenceGroupedMLP._flashinfer_forward(module, x, routing, probabilities)[0]
        if dtype == torch.bfloat16:
            assert out is buffers[torch.bfloat16], "the BF16 combine buffer is written in place"
        return out.clone()

    fp32_path = run(torch.float32)  # BF16 kernel output (copied into the FP32 buffer for MXFP8)
    expected = fp32_path.to(torch.bfloat16)
    assert torch.isfinite(expected).all() and torch.count_nonzero(expected) > 0
    torch.testing.assert_close(run(torch.bfloat16), expected, rtol=0, atol=0)
    assert_replays_bit_exact(
        run, (torch.bfloat16,), backward=False, what=f"bf16_combine_in_place_{precision}"
    )

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        run(torch.bfloat16)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        main = torch.cuda.current_stream()
        side.wait_stream(main)
        with torch.cuda.stream(side):
            captured = run(torch.bfloat16)
        main.wait_stream(side)

    def replay():
        buffers[torch.bfloat16].fill_(float("nan"))
        graph.replay()
        return captured.clone()

    assert_replays_bit_exact(
        replay, (), backward=False, what=f"bf16_combine_in_place_graph_{precision}"
    )
    torch.testing.assert_close(replay(), expected, rtol=0, atol=0)


def test_flashinfer_bf16_experts_autotuned_tactics_replay():
    """The FlashInfer BF16 experts after FlashInfer's autotuner chose their GEMM tactics
    (``_autotune_flashinfer_bf16_moe``, run at engine warmup for the MTP block): eager calls and
    CUDA-graph replays are bit-exact, and the output stays close to the fallback tactics'."""
    fi = pytest.importorskip("flashinfer.fused_moe")
    from flashinfer.fused_moe import ActivationType

    if "tune_max_num_tokens" not in inspect.signature(fi.cutlass_fused_moe).parameters:
        pytest.skip("FlashInfer cannot tune cutlass_fused_moe")
    from megatron.core.transformer.moe.experts import (
        _autotune_flashinfer_bf16_moe,
        _flashinfer_bf16_moe,
    )

    seeded()
    rows, hidden, ffn, local_experts, top_k = 192, 512, 1024, 4, 2
    module = SimpleNamespace(
        _fc1_weight=(
            torch.randn(local_experts, ffn, hidden, device="cuda") / hidden**0.5
        ).bfloat16(),
        _fc2_weight=(torch.randn(local_experts, hidden, ffn, device="cuda") / ffn**0.5).bfloat16(),
        _flashinfer_activation_type=ActivationType.Relu2,
        _activation_clamp_scale=None,
        _flashinfer_clamp_limit=None,
        num_local_experts=local_experts,
        ep_group=SimpleNamespace(size=lambda: 2, rank=lambda: 0),
        config=SimpleNamespace(moe_router_topk=top_k),
    )
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    routing = torch.stack(
        [torch.randperm(2 * local_experts, device="cuda")[:top_k] for _ in range(rows)]
    ).to(torch.int32)
    probabilities = torch.rand(rows, top_k, device="cuda", dtype=torch.float32)

    def run():
        return _flashinfer_bf16_moe(module, x, routing, probabilities).clone()

    fallback = run()
    assert _autotune_flashinfer_bf16_moe(module, rows)
    assert module._flashinfer_bf16_tune_max_tokens == 256
    tuned = run()
    torch.testing.assert_close(tuned.float(), fallback.float(), rtol=2e-2, atol=2e-2)
    assert_replays_bit_exact(run, (), backward=False, contention=True, what="bf16_moe_autotuned")

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _flashinfer_bf16_moe(module, x, routing, probabilities)
    graph.replay()
    torch.testing.assert_close(captured, tuned, rtol=0, atol=0)
