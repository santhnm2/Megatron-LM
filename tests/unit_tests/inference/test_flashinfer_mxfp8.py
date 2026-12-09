# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.core.activations import squared_relu
from megatron.core.inference.moe import flashinfer_mxfp8 as flashinfer_mxfp8_module
from megatron.core.inference.moe.flashinfer_mxfp8 import (
    HAVE_FLASHINFER_ROUTED_MXFP8,
    FlashInferCutlassMXFP8Weight,
    flashinfer_cutlass_mxfp8_moe,
    prepare_cutlass_mxfp8_weights,
    select_routed_mxfp8_active_rows,
)
from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
from megatron.core.inference.utils import InferenceMode
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.transformer_config import TransformerConfig


@pytest.fixture(autouse=True)
def reset_inference_mode():
    InferenceMode.unset_active()
    yield
    InferenceMode.unset_active()


def _mxfp8_weight():
    return MXFP8Tensor(
        data=torch.empty(1, dtype=torch.float8_e4m3fn),
        scale=torch.empty(1, dtype=torch.uint8),
        backend="triton",
    )


def test_inference_mode_tracks_bounded_mxfp8_rows():
    InferenceMode.set_active()
    assert not InferenceMode.use_bounded_mxfp8_rows()

    InferenceMode.set_bounded_mxfp8_rows(True)
    assert InferenceMode.use_bounded_mxfp8_rows()
    assert InferenceMode.bounded_mxfp8_row_count() is None

    InferenceMode.set_bounded_mxfp8_rows(True, 96)
    assert InferenceMode.bounded_mxfp8_row_count() == 96
    # Disabling drops the row count with the flag.
    InferenceMode.set_bounded_mxfp8_rows(False, 96)
    assert InferenceMode.bounded_mxfp8_row_count() is None

    InferenceMode.set_bounded_mxfp8_rows(True, 96)
    InferenceMode.unset_active()
    assert not InferenceMode.use_bounded_mxfp8_rows()
    assert InferenceMode.bounded_mxfp8_row_count() is None


@pytest.mark.parametrize(
    ("token_capacity", "use_bounded_rows", "expected"),
    [
        (None, False, (65536, "full")),
        (1024, False, (65536, "full")),
        (1024, True, (1024, "bounded-decode")),
        (131072, True, (65536, "bounded-decode")),
    ],
)
def test_flashinfer_mxfp8_active_row_policy(token_capacity, use_bounded_rows, expected):
    assert (
        select_routed_mxfp8_active_rows(
            65536, token_capacity=token_capacity, use_bounded_rows=use_bounded_rows
        )
        == expected
    )


@pytest.mark.parametrize(
    ("use_bounded_rows", "bounded_rows", "expected"),
    [
        (True, 12, (12, "bounded-decode")),  # a graph's own bound, below the capacity
        (True, 1024, (1024, "bounded-decode")),
        (False, 12, (65536, "full")),  # prefill and mixed steps ignore it
    ],
)
def test_flashinfer_mxfp8_active_row_policy_per_graph(use_bounded_rows, bounded_rows, expected):
    assert (
        select_routed_mxfp8_active_rows(
            65536, token_capacity=1024, use_bounded_rows=use_bounded_rows, bounded_rows=bounded_rows
        )
        == expected
    )


def test_flashinfer_mxfp8_active_row_policy_rejects_rows_past_capacity():
    # The controller enables a graph's bound only when it fits the capacity.
    with pytest.raises(ValueError, match="bounded_rows"):
        select_routed_mxfp8_active_rows(
            65536, token_capacity=1024, use_bounded_rows=True, bounded_rows=1025
        )


@pytest.mark.parametrize("local_expert_offset", [0, 2])
def test_clamped_routed_mxfp8_preserves_probabilities_and_masks_padding(
    monkeypatch, local_expert_offset
):
    adapter = flashinfer_mxfp8_module
    weight = adapter.FlashInferRoutedMXFP8Weight(
        data=torch.empty(2, 128, 128),
        scale=torch.empty(2, 128, 4),
        logical_rows=128,
        logical_cols=128,
        padded_rows=128,
        padded_cols=128,
    )
    hidden = torch.zeros(3, 128, dtype=torch.bfloat16)
    routing = torch.tensor([[0, 2], [1, 3], [-1, -1]])
    probabilities = torch.tensor([[0.123456, 0.876544], [0.234567, 0.765433], [1.0, 1.0]])
    limit = torch.full((2,), 0.5)
    result = torch.ones_like(hidden)
    out = torch.zeros_like(hidden)
    monkeypatch.setattr(adapter, "require_flashinfer_routed_mxfp8", lambda: None)
    monkeypatch.setattr(
        adapter, "WeightLayout", SimpleNamespace(MajorK=SimpleNamespace(value=0)), raising=False
    )
    monkeypatch.setattr(
        adapter, "Fp8QuantizationType", SimpleNamespace(MxFp8=object()), raising=False
    )
    monkeypatch.setattr(adapter, "quantize_routed_mxfp8_input", lambda x, cols: (x, weight.scale))

    def launch(**kwargs):
        ids, probs = kwargs["topk_ids"]
        torch.testing.assert_close(ids[:2], routing[:2].to(torch.int32), rtol=0, atol=0)
        torch.testing.assert_close(probs[:2], probabilities[:2], rtol=0, atol=0)
        assert torch.all(ids[2] == (local_expert_offset + 2) % 4)
        assert torch.count_nonzero(probs[2]) == 0
        assert kwargs["gemm1_clamp_limit"] is limit
        assert kwargs["local_expert_offset"] == local_expert_offset
        assert kwargs["local_num_experts"] == 2
        return result

    monkeypatch.setattr(adapter, "trtllm_fp8_block_scale_routed_moe", launch, raising=False)
    actual = adapter.flashinfer_routed_mxfp8_moe(
        hidden,
        routing,
        probabilities,
        weight,
        weight,
        num_experts=4,
        local_expert_offset=local_expert_offset,
        activation_type=12,
        activation_clamp_limit=limit,
        out=out,
    )
    assert actual is out
    torch.testing.assert_close(actual, result, rtol=0, atol=0)


def test_prepare_cutlass_mxfp8_weights_reuses_existing_swizzled_scale_bytes(monkeypatch):
    monkeypatch.setattr(flashinfer_mxfp8_module, "HAVE_FLASHINFER_CUTLASS_MXFP8", True)
    experts, rows, cols = 2, 128, 128
    data = torch.zeros(experts, rows, cols, dtype=torch.float8_e4m3fn)
    scale_bytes = (
        torch.arange(experts * rows * (cols // 32), dtype=torch.int64)
        .remainder(256)
        .to(torch.uint8)
        .reshape(experts, -1)
    )
    weight = MXFP8Tensor(data=data, scale=scale_bytes.view(torch.float8_e8m0fnu), backend="triton")

    prepared = prepare_cutlass_mxfp8_weights(weight)

    assert prepared.data.shape == data.shape
    assert prepared.scale.shape == (experts, rows, cols // 128)
    assert prepared.scale.dtype == torch.int32
    assert torch.equal(prepared.scale.view(torch.uint8).reshape_as(scale_bytes), scale_bytes)
    assert torch.equal(prepared.input_scale, torch.ones(experts))
    assert prepared.data.data_ptr() == weight.data.data_ptr()
    assert prepared.scale.data_ptr() == weight.scale.data_ptr()

    # Same byte count, wrong layout: stacking per-expert unswizzled matrices
    # must not silently reinterpret them as tiled scales.
    weight.scale = weight.scale.reshape(experts, rows, cols // 32)
    with pytest.raises(ValueError, match="1D swizzled scales per expert"):
        prepare_cutlass_mxfp8_weights(weight)


@pytest.mark.parametrize("field", ["data", "scale"])
def test_prepare_cutlass_mxfp8_weights_rejects_noncontiguous_shared_storage(monkeypatch, field):
    monkeypatch.setattr(flashinfer_mxfp8_module, "HAVE_FLASHINFER_CUTLASS_MXFP8", True)
    weight = MXFP8Tensor(
        data=torch.zeros(2, 128, 128, dtype=torch.float8_e4m3fn),
        scale=torch.zeros(2, 512, dtype=torch.uint8),
        backend="triton",
    )
    tensor = getattr(weight, field)
    # Preserve shape but change strides, as a future stacking change might do.
    tensor = tensor.transpose(0, 1).contiguous().transpose(0, 1)
    assert not tensor.is_contiguous()
    setattr(weight, field, tensor)
    with pytest.raises(ValueError, match="require contiguous data and scales"):
        prepare_cutlass_mxfp8_weights(weight)


def test_cutlass_mxfp8_uses_full_rows_and_preserves_output_buffer(monkeypatch):
    monkeypatch.setattr(flashinfer_mxfp8_module, "HAVE_FLASHINFER_CUTLASS_MXFP8", True)
    captured = {}

    def fake_quantize(hidden_states, is_sf_swizzled_layout, alignment):
        captured["quantize"] = (hidden_states.shape, is_sf_swizzled_layout, alignment)
        return hidden_states.to(torch.float8_e4m3fn), torch.zeros(512, dtype=torch.uint8)

    def fake_cutlass(input, selected_experts, final_scales, *args, **kwargs):
        captured["selected_experts"] = selected_experts
        captured["final_scales"] = final_scales
        captured["kwargs"] = kwargs
        return [torch.full(input.shape, 2.0, dtype=torch.bfloat16)]

    monkeypatch.setattr(flashinfer_mxfp8_module, "mxfp8_quantize", fake_quantize, raising=False)
    monkeypatch.setattr(flashinfer_mxfp8_module, "cutlass_fused_moe", fake_cutlass, raising=False)

    experts, hidden_size, intermediate_size = 2, 128, 128

    def make_weight(rows, cols):
        return FlashInferCutlassMXFP8Weight(
            data=torch.zeros(experts, rows, cols, dtype=torch.float8_e4m3fn),
            scale=torch.zeros(experts, rows, cols // 128, dtype=torch.int32),
            input_scale=torch.ones(experts),
            logical_rows=rows,
            logical_cols=cols,
        )

    fc1 = make_weight(intermediate_size, hidden_size)
    fc2 = make_weight(hidden_size, intermediate_size)
    hidden_states = torch.ones(8, hidden_size, dtype=torch.bfloat16)
    routing_map = torch.zeros(8, 2, dtype=torch.int64)
    probabilities = torch.full((8, 2), 0.5, dtype=torch.float32)
    output = torch.full((8, hidden_size), -1.0, dtype=torch.bfloat16)

    result = flashinfer_cutlass_mxfp8_moe(
        hidden_states,
        routing_map,
        probabilities,
        fc1,
        fc2,
        ep_size=4,
        ep_rank=1,
        activation_type=12,
        out=output,
        activation_clamp_limit=torch.tensor([16.0], dtype=torch.float32),
    )

    assert result is output
    assert torch.equal(output, torch.full_like(output, 2.0))
    assert captured["quantize"] == ((8, hidden_size), True, 32)
    assert captured["selected_experts"].dtype == torch.int32
    assert captured["selected_experts"].shape == (8, 2)
    assert captured["final_scales"].shape == (8, 2)
    assert captured["kwargs"]["use_mxfp8_act_scaling"] is True
    assert captured["kwargs"]["swizzled_input_sf"] is True
    assert captured["kwargs"]["ep_size"] == 4
    assert captured["kwargs"]["ep_rank"] == 1
    assert torch.equal(captured["kwargs"]["clamped_relu2_limit"], torch.tensor([16.0]))
    assert "swiglu_limit" not in captured["kwargs"]


def _make_bounded_mxfp8_config(**overrides):
    kwargs = dict(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=2,
        moe_ffn_hidden_size=128,
        moe_grouped_gemm=True,
        moe_router_dtype="fp32",
        transformer_impl="inference_optimized",
        normalization="RMSNorm",
        add_bias_linear=False,
        expert_model_parallel_size=2,
        expert_tensor_parallel_size=1,
        inference_grouped_gemm_backend="flashinfer",
        inference_moe_token_dispatcher_type="nvls",
        inference_flashinfer_mxfp8_token_capacity=1024,
        fp8="hybrid",
        fp8_recipe="mxfp8",
        fp8_param=True,
        activation_func=squared_relu,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def test_bounded_flashinfer_mxfp8_config_accepts_nvls_ep():
    config = _make_bounded_mxfp8_config()

    assert config.inference_moe_token_dispatcher_type == "nvls"
    assert config.expert_model_parallel_size == 2


def test_flashinfer_mxfp8_config_accepts_batch_invariant_mode():
    config = _make_bounded_mxfp8_config(
        batch_invariant_mode=True,
        params_dtype=torch.bfloat16,
        attention_backend=AttnBackend.flash,
        flash_attention_version=4,
        attention_dropout=0.0,
    )

    assert config.batch_invariant_mode


@pytest.mark.parametrize(
    ("has_enum", "has_keyword"),
    [(True, True), (False, False), (True, False)],
    ids=["supported", "missing-enum", "missing-keyword"],
)
def test_flashinfer_clamped_relu2_backend_capability(monkeypatch, has_enum, has_keyword):
    from megatron.core.transformer.moe import experts

    clamped_relu2 = object()
    kernel = (
        (lambda *, clamped_relu2_limit: None) if has_keyword else (lambda *, swiglu_limit: None)
    )
    monkeypatch.setattr(experts, "HAVE_FLASHINFER", True)
    monkeypatch.setattr(
        experts,
        "ActivationType",
        SimpleNamespace(**({"ClampedRelu2": clamped_relu2} if has_enum else {})),
        raising=False,
    )
    monkeypatch.setattr(
        experts, "fused_moe", SimpleNamespace(cutlass_fused_moe=kernel), raising=False
    )
    grouped_mlp = SimpleNamespace(
        config=SimpleNamespace(activation_func=squared_relu, activation_func_tanh_clamp_scale=16.0)
    )

    resolve = experts.InferenceGroupedMLP._resolve_flashinfer_activation_type
    if has_enum and has_keyword:
        assert resolve(grouped_mlp) is clamped_relu2
    else:
        with pytest.raises(RuntimeError, match="does not provide ActivationType.ClampedRelu2"):
            resolve(grouped_mlp)


@pytest.mark.parametrize("fp8", [None, "e4m3"])
@pytest.mark.parametrize("latent", [False, True])
def test_flashinfer_clamped_relu2_config_accepts_supported_precisions(fp8, latent):
    # MXFP8 alignment applies to the latent expert width, not model hidden size;
    # BF16 does not require either expert dimension to be divisible by 128.
    config = _make_bounded_mxfp8_config(
        hidden_size=192 if latent else 128,
        moe_latent_size=(128 if fp8 else 192) if latent else None,
        moe_ffn_hidden_size=192 if latent and not fp8 else 128,
        fp8=fp8,
        fp8_param=fp8 is not None,
        inference_flashinfer_mxfp8_token_capacity=None,
        activation_func_tanh_clamp_scale=16.0,
    )
    assert config.activation_func_tanh_clamp_scale == 16.0


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"fp8": None, "fp8_param": False, "activation_func": F.relu},
            "only non-gated squared-ReLU",
        ),
        ({"batch_invariant_mode": True}, "does not support batch_invariant_mode"),
        ({"add_bias_linear": True}, "requires add_bias_linear=False"),
        ({"activation_func_tanh_clamp_scale": float("nan")}, "finite clamp scale"),
        ({"activation_func_tanh_clamp_scale": float("inf")}, "finite clamp scale"),
        ({"hidden_size": 192}, "dimensions divisible by 128"),
        ({"moe_latent_size": 192}, "dimensions divisible by 128"),
        ({"moe_ffn_hidden_size": 192}, "dimensions divisible by 128"),
    ],
)
def test_flashinfer_clamped_relu2_rejects_unsupported_options(overrides, message):
    kwargs = dict(
        activation_func_tanh_clamp_scale=16.0, inference_flashinfer_mxfp8_token_capacity=None
    )
    kwargs.update(overrides)
    with pytest.raises(ValueError, match=message):
        _make_bounded_mxfp8_config(**kwargs)


def test_flashinfer_clamped_relu2_accepts_token_capacity():
    """The routed MXFP8 path bounds the active rows before it packs the ClampedRelu2 routing,
    so the token capacity applies to clamped experts as to unclamped ones."""
    config = _make_bounded_mxfp8_config(
        activation_func_tanh_clamp_scale=16.0, inference_flashinfer_mxfp8_token_capacity=1024
    )
    assert config.inference_flashinfer_mxfp8_token_capacity == 1024
    assert config.activation_func_tanh_clamp_scale == 16.0


@pytest.mark.parametrize("mxfp8", [False, True])
def test_flashinfer_clamp_limit_remains_fp32_after_module_conversion(mxfp8):
    from megatron.core.inference.moe import InferenceGroupedGemmBackend
    from megatron.core.transformer.moe.experts import InferenceGroupedMLP

    module = torch.nn.Module()
    module.inference_grouped_gemm_backend = InferenceGroupedGemmBackend.FLASHINFER
    module._activation_clamp_scale = 16.0
    module._flashinfer_clamp_limit = None
    module._uses_mxfp8_weights = mxfp8
    module.num_local_experts = 2
    module.bfloat16()
    InferenceGroupedMLP._build_flashinfer_clamp_limit(module, torch.device("cpu"))
    limit = module._flashinfer_clamp_limit
    module.bfloat16()
    assert module._flashinfer_clamp_limit is limit
    assert limit.dtype == torch.float32
    assert limit.shape == ((2,) if mxfp8 else (1,))
    assert torch.all(limit == 16.0)
    assert "_flashinfer_clamp_limit" not in module.state_dict()


def test_flashinfer_bf16_config_rejects_batch_invariant_mode():
    with pytest.raises(ValueError, match="only for an MXFP8 model configuration"):
        _make_bounded_mxfp8_config(
            fp8=None,
            fp8_param=False,
            inference_flashinfer_mxfp8_token_capacity=None,
            batch_invariant_mode=True,
            params_dtype=torch.bfloat16,
            attention_backend=AttnBackend.flash,
            flash_attention_version=4,
            attention_dropout=0.0,
        )


def test_bf16_config_ignores_inactive_mxfp8_recipe_gates():
    config = _make_bounded_mxfp8_config(
        fp8=None,
        fp8_param=False,
        activation_func=F.gelu,
        inference_flashinfer_mxfp8_token_capacity=None,
    )

    assert config.fp8 is None


def test_vllm_backend_accepts_mxfp8_config_for_per_layer_dispatch():
    config = _make_bounded_mxfp8_config(
        inference_grouped_gemm_backend="vllm",
        inference_flashinfer_mxfp8_token_capacity=None,
        expert_model_parallel_size=1,
    )

    assert config.inference_grouped_gemm_backend.value == "vllm"


def test_vllm_mxfp8_layer_dispatches_to_mcore_path():
    from megatron.core.inference.moe import InferenceGroupedGemmBackend
    from megatron.core.transformer.moe.experts import InferenceGroupedMLP

    expected = (object(), None)
    grouped_mlp = SimpleNamespace(
        _concatenated_weights_built=True,
        build_inference_weights=lambda: None,
        _uses_mxfp8_weights=True,
        _fc1_weight=_mxfp8_weight(),
        _fc2_weight=_mxfp8_weight(),
        inference_grouped_gemm_backend=InferenceGroupedGemmBackend.VLLM,
        _mcore_fused_moe_forward=lambda hidden, probs, routing_map: expected,
        _vllm_forward=lambda *args, **kwargs: pytest.fail("BF16 vLLM path was selected"),
    )

    with InferenceMode.active():
        actual = InferenceGroupedMLP.forward(
            grouped_mlp,
            torch.empty(1, 1),
            None,
            torch.empty(1, 1),
            routing_map=torch.zeros(1, 1, dtype=torch.int64),
        )

    assert actual is expected


def test_lazy_weight_build_rejects_partially_selected_expert_projection():
    from megatron.core.transformer.moe.experts import InferenceGroupedMLP

    grouped_mlp = SimpleNamespace(
        num_local_experts=1,
        linear_fc1=SimpleNamespace(weight0=_mxfp8_weight()),
        linear_fc2=SimpleNamespace(weight0=torch.empty(1, dtype=torch.bfloat16)),
    )

    with pytest.raises(TypeError, match="select both expert projections"):
        InferenceGroupedMLP._expert_weights_use_mxfp8(grouped_mlp)


@pytest.mark.parametrize("activation_func", [F.gelu, F.silu, F.relu])
def test_flashinfer_mxfp8_config_rejects_unsupported_activation(activation_func):
    with pytest.raises(ValueError, match="supports only non-gated squared-ReLU experts"):
        _make_bounded_mxfp8_config(activation_func=activation_func)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"fp8_param": False}, "fp8_param must be enabled"),
        ({"fp8": None, "fp8_param": False}, "requires.*FP8 enabled"),
        ({"inference_moe_token_dispatcher_type": "nccl"}, "requires.*nvls"),
        ({"expert_model_parallel_size": 1}, "requires.*expert_model_parallel_size > 1"),
    ],
)
def test_bounded_flashinfer_mxfp8_config_rejects_invalid_configuration(overrides, match):
    with pytest.raises(ValueError, match=match):
        _make_bounded_mxfp8_config(**overrides)


def test_missing_routed_mxfp8_capability_has_precise_error(monkeypatch):
    from megatron.core.inference.moe import flashinfer_mxfp8

    monkeypatch.setattr(flashinfer_mxfp8, "HAVE_FLASHINFER_ROUTED_MXFP8", False)
    monkeypatch.setattr(
        flashinfer_mxfp8,
        "_FLASHINFER_ROUTED_MXFP8_IMPORT_ERROR",
        ImportError("missing routed MXFP8 API"),
    )

    with pytest.raises(RuntimeError, match="requires FlashInfer >= 0.6.4"):
        flashinfer_mxfp8.require_flashinfer_routed_mxfp8()


def test_flashinfer_mxfp8_refresh_reports_noop_before_weight_build():
    from megatron.core.inference.moe import InferenceGroupedGemmBackend
    from megatron.core.transformer.moe.experts import InferenceGroupedMLP

    grouped_mlp = SimpleNamespace(
        _concatenated_weights_built=False,
        inference_grouped_gemm_backend=InferenceGroupedGemmBackend.FLASHINFER,
    )

    assert InferenceGroupedMLP.refresh_flashinfer_mxfp8_weights(grouped_mlp) is False


def test_flashinfer_mxfp8_refresh_skips_bf16_expert_weights():
    from megatron.core.inference.moe import InferenceGroupedGemmBackend
    from megatron.core.transformer.moe.experts import InferenceGroupedMLP

    grouped_mlp = SimpleNamespace(
        _concatenated_weights_built=True,
        _uses_mxfp8_weights=False,
        inference_grouped_gemm_backend=InferenceGroupedGemmBackend.FLASHINFER,
        _fc1_weight=torch.empty(2, 8, 8, dtype=torch.bfloat16),
        _fc2_weight=torch.empty(2, 8, 8, dtype=torch.bfloat16),
    )

    assert InferenceGroupedMLP.refresh_flashinfer_mxfp8_weights(grouped_mlp) is False


def _blackwell_or_newer() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


@pytest.mark.skipif(
    not HAVE_FLASHINFER_ROUTED_MXFP8 or not _blackwell_or_newer(),
    reason="FlashInfer routed MXFP8 requires Blackwell and FlashInfer >= 0.6.4",
)
@pytest.mark.parametrize("local_expert_offset", [0, 2, 4, 6])
def test_flashinfer_routed_mxfp8_is_batch_invariant(local_expert_offset):
    """A token's local-EP output must not depend on its batch or row position."""
    from megatron.core.inference.moe.flashinfer_mxfp8 import (
        flashinfer_routed_mxfp8_moe,
        prepare_routed_mxfp8_weights,
    )
    from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor

    torch.manual_seed(1234)
    num_experts, hidden_size, intermediate_size, topk = 8, 256, 256, 2

    def _prepare_weight(weight: torch.Tensor):
        quantized = [MXFP8Tensor.from_bf16(expert, backend="triton") for expert in weight]
        stacked = MXFP8Tensor(
            data=torch.stack([expert.data for expert in quantized]).contiguous(),
            scale=torch.stack([expert.scale for expert in quantized]).contiguous(),
            backend="triton",
            dtype=torch.bfloat16,
        )
        return prepare_routed_mxfp8_weights(stacked)

    fc1_weight = _prepare_weight(
        torch.randn(
            num_experts, intermediate_size, hidden_size, device="cuda", dtype=torch.bfloat16
        )[local_expert_offset : local_expert_offset + 2]
    )
    fc2_weight = _prepare_weight(
        torch.randn(
            num_experts, hidden_size, intermediate_size, device="cuda", dtype=torch.bfloat16
        )[local_expert_offset : local_expert_offset + 2]
    )
    target = torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16)
    target_experts = torch.tensor([2, 5], device="cuda", dtype=torch.int64)
    target_probs = torch.tensor([0.625, 0.375], device="cuda", dtype=torch.float32)

    def _run(active_tokens: int, target_row: int) -> torch.Tensor:
        num_tokens = 512
        hidden_states = torch.randn(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
        routing_map = torch.full((num_tokens, topk), -1, device="cuda", dtype=torch.int64)
        routing_map[:active_tokens, 0] = 2
        routing_map[:active_tokens, 1] = 3
        probs = torch.rand(num_tokens, topk, device="cuda", dtype=torch.float32)
        probs[:active_tokens].fill_(0.5)
        hidden_states[target_row].copy_(target)
        routing_map[target_row].copy_(target_experts)
        probs[target_row].copy_(target_probs)
        return flashinfer_routed_mxfp8_moe(
            hidden_states,
            routing_map,
            probs,
            fc1_weight,
            fc2_weight,
            num_experts=num_experts,
            local_expert_offset=local_expert_offset,
            activation_type=6,
        )[target_row]

    with torch.no_grad():
        output_alone = _run(1, 0)
        output_batched = _run(128, 73)

    assert torch.equal(output_alone, output_batched), (
        "FlashInfer routed MXFP8 output changed with the batch; max abs diff: "
        f"{(output_alone.float() - output_batched.float()).abs().max().item()}"
    )
    if not any(
        local_expert_offset <= expert < local_expert_offset + 2
        for expert in target_experts.tolist()
    ):
        assert torch.count_nonzero(output_alone).item() == 0


def _bf16_grouped_mlp(activation_type, clamp_scale, token_capacity):
    """Stand-in for an InferenceGroupedMLP with BF16 FlashInfer experts behind NVLS."""
    grouped_mlp = SimpleNamespace(
        _uses_mxfp8_weights=False,
        _nvfp4_weights=None,
        _fc1_weight=torch.empty(2, 8, 8, dtype=torch.bfloat16),
        _fc2_weight=torch.empty(2, 8, 8, dtype=torch.bfloat16),
        _flashinfer_activation_type=activation_type,
        _activation_clamp_scale=clamp_scale,
        _flashinfer_clamp_limit=torch.tensor([16.0], dtype=torch.float32),
        _nvls_dispatcher=True,
        _flashinfer_mxfp8_token_capacity=token_capacity,
        ep_group=SimpleNamespace(size=lambda: 2, rank=lambda: 0),
    )
    return grouped_mlp


@pytest.mark.parametrize("clamp_scale", [None, 16.0])
def test_bf16_flashinfer_nvls_uses_dispatcher_copy_fallback(monkeypatch, clamp_scale):
    from megatron.core.transformer.moe import experts

    expected = torch.empty(4, 8, dtype=torch.bfloat16)
    captured = {}
    clamped_relu2 = object()

    def cutlass_fused_moe(*args, **kwargs):
        captured["output"] = kwargs["output"]
        captured.update(kwargs)
        return (expected,)

    monkeypatch.setattr(experts, "HAVE_FLASHINFER", True)
    monkeypatch.setattr(
        experts, "ActivationType", SimpleNamespace(ClampedRelu2=clamped_relu2), raising=False
    )
    monkeypatch.setattr(
        experts, "fused_moe", SimpleNamespace(cutlass_fused_moe=cutlass_fused_moe), raising=False
    )

    grouped_mlp = _bf16_grouped_mlp(clamped_relu2, clamp_scale, token_capacity=None)
    output, bias = experts.InferenceGroupedMLP._flashinfer_forward(
        grouped_mlp,
        torch.empty(4, 8, dtype=torch.bfloat16),
        torch.zeros(4, 1, dtype=torch.int64),
        torch.zeros(4, 1, dtype=torch.float32),
    )

    assert output is expected
    assert bias is None
    assert captured["output"] is None
    if clamp_scale is not None:
        assert torch.equal(captured["clamped_relu2_limit"], torch.tensor([clamp_scale]))
    else:
        assert "clamped_relu2_limit" not in captured
    assert "swiglu_limit" not in captured


@pytest.mark.parametrize(
    ("bounded", "row_count", "expected_rows"), [(True, 3, 3), (True, None, 4), (False, 3, 6)]
)
def test_bf16_flashinfer_nvls_takes_the_bounded_rows(
    monkeypatch, bounded, row_count, expected_rows
):
    """BF16 experts (e.g. an MTP block kept in BF16) process the step's bounded prefix and write
    it into the reduce-scatter-v buffer; prefill steps keep every row."""
    from megatron.core.transformer.moe import experts

    rows_seen = []

    def cutlass_fused_moe(hidden_states, *args, **kwargs):
        rows_seen.append(hidden_states.shape[0])
        return (hidden_states + 1,)

    monkeypatch.setattr(experts, "HAVE_FLASHINFER", True)
    monkeypatch.setattr(
        experts, "fused_moe", SimpleNamespace(cutlass_fused_moe=cutlass_fused_moe), raising=False
    )
    rsv = torch.full((6, 8), -7.0, dtype=torch.float32)
    monkeypatch.setattr(
        experts.NVLSAllGatherVDispatcher, "_get_rsv_tensor", classmethod(lambda cls: rsv)
    )
    grouped_mlp = _bf16_grouped_mlp(object(), None, token_capacity=4)
    InferenceMode.set_bounded_mxfp8_rows(bounded, row_count)
    hidden = torch.arange(6 * 8, dtype=torch.bfloat16).reshape(6, 8)
    output, _ = experts.InferenceGroupedMLP._flashinfer_forward(
        grouped_mlp,
        hidden,
        torch.zeros(6, 1, dtype=torch.int64),
        torch.zeros(6, 1, dtype=torch.float32),
    )

    assert rows_seen == [expected_rows]
    if expected_rows < 6:
        assert output is rsv
        assert torch.equal(rsv[:expected_rows], (hidden[:expected_rows] + 1).float())
        assert torch.all(rsv[expected_rows:] == -7.0), "rows past the prefix are left alone"
    else:
        assert output.shape == (6, 8) and output.dtype == torch.bfloat16


def test_flashinfer_nvls_clears_routing_before_metadata_fence(monkeypatch):
    from megatron.core.inference.moe import InferenceGroupedGemmBackend
    from megatron.core.transformer.moe import token_dispatcher_inference

    dispatcher_cls = token_dispatcher_inference.NVLSAllGatherVDispatcher
    base_cls = token_dispatcher_inference.InferenceAllGatherDispatcherBase
    calls = []

    class RoutingTensor:
        def fill_(self, value):
            calls.append(("clear", value))

    monkeypatch.setattr(dispatcher_cls, "_symm_agv_routing", {"tensor": RoutingTensor()})
    monkeypatch.setattr(
        dispatcher_cls, "_symm_metadata", {"tensor": object(), "handle": object()}, raising=False
    )
    monkeypatch.setattr(dispatcher_cls, "_step_metadata", object())
    monkeypatch.setattr(base_cls, "_host_valid_tokens_estimate", 0)
    monkeypatch.setattr(
        token_dispatcher_inference,
        "fused_metadata_update",
        lambda **kwargs: calls.append(("metadata", kwargs["local_tokens"])),
    )
    dispatcher = SimpleNamespace(
        config=SimpleNamespace(
            inference_grouped_gemm_backend=InferenceGroupedGemmBackend.FLASHINFER
        ),
        tp_size=1,
        ep_size=4,
    )

    dispatcher_cls.update_metadata(dispatcher, local_tokens=7)

    assert calls == [("clear", -1), ("metadata", 7)]
    assert base_cls._host_valid_tokens_estimate == 28


# ---- Decode-only row bound for the token capacity ------------------------------------------ #


def _decode_graphs(kind, *, tp, max_requests, max_tokens, k, monkeypatch):
    """CUDA-graph buckets of one graph-padding regime, built by the production builder."""
    from megatron.core.inference import batch_dimensions_utils
    from megatron.core.inference.batch_dimensions_utils import CUDAGraphBatchDimensionBuilder

    if kind == "eager":
        return []
    if kind == "batch_invariant":
        # Buckets align their token counts UP to 64, past max_requests * (k + 1).
        monkeypatch.setattr(batch_dimensions_utils, "_batch_invariant_mode_enabled", lambda: True)
    graphs, _ = CUDAGraphBatchDimensionBuilder.generate_cuda_graph_batch_dimensions_list(
        tp_size=tp,
        num_cuda_graphs=4 if kind == "decode_coarse" else -1,
        cuda_graph_max_tokens=max_tokens,
        cuda_graph_mixed_prefill_request_count=16,
        max_requests=max_requests,
        max_tokens=max_tokens,
        max_sequence_length=max_tokens,
        use_cuda_graphs_for_non_decode_steps=kind == "mixed",
        num_speculative_tokens=k,
    )
    return graphs


def _dispatched_rows_per_rank(num_requests, graphs, *, tp, sp, max_requests, max_tokens, k):
    """Rows one rank feeds the NVLS all-gather-v on a decode-only step of `num_requests`.

    Follows the step, not the bound: the bucket the matcher picks (else the context's eager
    decode padding), the sequence-parallel scatter, and the MTP forwards' metadata refresh
    (`_mtp_refresh_nvls_metadata` over the commit pass and draft depths).
    """
    from megatron.core.inference.batch_dimensions_utils import (
        CUDAGraphBatchDimensionBuilder,
        InferenceBatchDimensions,
    )
    from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext

    real = InferenceBatchDimensions(
        token_count=num_requests * (k + 1), prefill_req_count=0, decode_req_count=num_requests
    )
    bucket = CUDAGraphBatchDimensionBuilder.match_graph_config(
        real, graphs, strict=True, match_ep_token_counts=False, num_speculative_tokens=k
    )
    shard = tp if sp and tp > 1 else 1
    if bucket is not None:
        tokens = bucket.token_count
        mtp_requests = -(-bucket.req_count // shard) * shard
    elif k > 0:
        padded = min(max_requests, DynamicInferenceContext.round_up_requests(num_requests, tp))
        tokens = padded * (k + 1)
        mtp_requests = -(-num_requests // shard) * shard
    else:
        tokens = min(
            max_tokens, max_requests, DynamicInferenceContext.round_up_tokens(num_requests, tp)
        )
        mtp_requests = 0
    assert tokens % shard == 0, "the sequence-parallel scatter needs a TP-multiple token count"
    rows = tokens // shard
    if k > 0:
        mtp_rows = max(mtp_requests * k, tokens)
        rows = max(rows, -(-mtp_rows // shard))
    return rows


@pytest.mark.parametrize("graphs", ["eager", "decode", "decode_coarse", "mixed", "batch_invariant"])
@pytest.mark.parametrize("k", [0, 1, 2])
@pytest.mark.parametrize(("etp", "ep"), [(1, 4), (2, 8)])
@pytest.mark.parametrize("sp", [False, True])
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_decode_only_row_bound_covers_every_decode_step(tp, sp, etp, ep, k, graphs, monkeypatch):
    """The bound is at least the rows every rank can gather on any decode-only step, and tight.

    Every EP rank picks its own bucket under the NVLS dispatcher, so the worst case is every
    one of the ETP x EP ranks at its largest decode-only row count. Rows past the bound are
    silently dropped by a bounded kernel, so it must hold for all of them; tightness keeps
    the capacity from being needlessly refused.
    """
    from megatron.core.inference.batch_dimensions_utils import CUDAGraphBatchDimensionBuilder
    from megatron.core.transformer.moe.token_dispatcher_inference import (
        decode_only_dispatched_row_bound,
    )

    max_requests, max_tokens = 40, 512
    bucket_list = _decode_graphs(
        graphs,
        tp=tp,
        max_requests=max_requests,
        max_tokens=max_tokens,
        k=k,
        monkeypatch=monkeypatch,
    )
    bound = decode_only_dispatched_row_bound(
        max_decode_tokens=CUDAGraphBatchDimensionBuilder.max_decode_only_token_count(
            bucket_list, max_requests=max_requests, num_speculative_tokens=k
        ),
        tp_size=tp,
        sequence_parallel=sp,
        tp_ep_size=etp * ep,
    )
    worst = (
        etp
        * ep
        * max(
            _dispatched_rows_per_rank(
                n, bucket_list, tp=tp, sp=sp, max_requests=max_requests, max_tokens=max_tokens, k=k
            )
            for n in range(1, max_requests + 1)
        )
    )
    assert worst <= bound
    assert worst == bound
    if graphs == "batch_invariant" and k == 2:
        # 40 x 3 = 120 tokens pad to a 128-token bucket: the bound follows the bucket.
        assert bound == etp * ep * (128 // tp if sp else 128)


@pytest.mark.parametrize(
    ("tp", "sp", "etp", "ep", "expected"),
    [
        (8, True, 1, 32, 1536),  # 4 data-parallel replicas x 384 tokens
        (8, False, 1, 32, 12288),  # without SP every TP rank feeds all 384 tokens
        (2, True, 1, 4, 768),
        (1, False, 1, 2, 768),
        (2, True, 2, 2, 768),
    ],
)
def test_decode_only_row_bound_production_shapes(tp, sp, etp, ep, expected):
    from megatron.core.transformer.moe.token_dispatcher_inference import (
        decode_only_dispatched_row_bound,
    )

    bound = decode_only_dispatched_row_bound(
        max_decode_tokens=128 * 3, tp_size=tp, sequence_parallel=sp, tp_ep_size=etp * ep
    )
    assert bound == expected


class _MaxOverRanks:
    """Stands in for the EP ZMQ communicator: the max over every rank's values this step."""

    def __init__(self, rank_values):
        self.rank_values = rank_values

    def sync_all_reduce_max(self, *local_vals):
        assert local_vals in self.rank_values
        return tuple(max(column) for column in zip(*self.rank_values))


def _step_rows_per_rank(bucket, *, tp, sp, k, idle):
    """Rows one rank feeds the NVLS all-gather-v on a graphed decode-only step of `bucket`.

    The main forward feeds the bucket's tokens (its sequence-parallel share); the MTP forwards
    refresh the metadata to `max(padded_count * (k + 1), T)` rows on a serving rank and
    `padded_count * (k + 1)` on an idle rank's dummy (`_mtp_refresh_nvls_metadata`), where
    `padded_count` is the bucket's TP-rounded request count (the fused commit + draft-0
    forward's rows); the draft depths feed `padded_count` rows.
    """
    shard = tp if sp and tp > 1 else 1
    tokens = bucket.token_count
    assert tokens % shard == 0, "the sequence-parallel scatter needs a TP-multiple token count"
    rows = tokens // shard
    if k > 0:
        padded_count = -(-bucket.req_count // shard) * shard
        fused_rows = padded_count * (k + 1)
        commit_rows = fused_rows if idle else max(fused_rows, tokens)
        rows = max(rows, -(-commit_rows // shard), padded_count // shard)
    return rows


@pytest.mark.parametrize("graphs", ["decode", "decode_coarse", "mixed", "batch_invariant"])
@pytest.mark.parametrize("k", [0, 1, 2])
@pytest.mark.parametrize(("etp", "ep"), [(1, 4), (2, 8)])
@pytest.mark.parametrize("sp", [False, True])
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_decode_only_graph_row_bound_covers_every_ep_batch_mix(
    tp, sp, etp, ep, k, graphs, monkeypatch
):
    """Each decode-only graph's own bound covers every step that replays it, and is tight.

    With the token capacity, the context syncs the largest batch over the ranks the MoE
    gathers from and every rank matches its graph to it, idle ranks' one-request dummy step
    included, so they replay the same bucket. For every largest batch 1..max_requests (each
    bucket boundary included) and every other rank either at a smaller batch or idle, checked
    through the context's own sync and the production matcher: all ranks select the same
    bucket, and its bound covers what every rank gathers, main forward and MTP forwards.
    """
    from megatron.core.inference.batch_dimensions_utils import (
        CUDAGraphBatchDimensionBuilder,
        InferenceBatchDimensions,
    )
    from megatron.core.inference.contexts import dynamic_context
    from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
    from megatron.core.transformer.moe.token_dispatcher_inference import (
        decode_only_dispatched_row_bound,
    )

    max_requests, max_tokens = 40, 512
    tp_ep = etp * ep
    bucket_list = _decode_graphs(
        graphs,
        tp=tp,
        max_requests=max_requests,
        max_tokens=max_tokens,
        k=k,
        monkeypatch=monkeypatch,
    )
    row_bound = lambda tokens: decode_only_dispatched_row_bound(
        max_decode_tokens=tokens, tp_size=tp, sequence_parallel=sp, tp_ep_size=tp_ep
    )
    graph_bounds = {
        dims: row_bound(tokens)
        for dims, tokens in CUDAGraphBatchDimensionBuilder.decode_only_graph_token_counts(
            bucket_list, tp_size=tp, sequence_parallel=sp, num_speculative_tokens=k
        ).items()
    }
    global_bound = row_bound(
        CUDAGraphBatchDimensionBuilder.max_decode_only_token_count(
            bucket_list, max_requests=max_requests, num_speculative_tokens=k
        )
    )
    assert graph_bounds and max(graph_bounds.values()) <= global_bound

    # The context's sync, over a stand-in for the EP group of `tp_ep` ranks.
    monkeypatch.setattr(dynamic_context, "get_pg_size", lambda group: tp_ep)
    group = object()
    sync_owner = SimpleNamespace(_decode_only_sync_group=group, expert_model_parallel_group=group)

    def decode_dims(num_requests):
        return InferenceBatchDimensions(
            token_count=num_requests * (k + 1), prefill_req_count=0, decode_req_count=num_requests
        )

    # The idle rank's dummy step adds one decode request (`initialize_attention_state`).
    idle_dims = decode_dims(1)
    tight_buckets = set()
    for largest in range(1, max_requests + 1):
        # Rank 0 holds the largest batch, rank 1 a single request, rank 2 is idle and the rest
        # hold a smaller batch: each rank's local bucket would differ without the sync.
        local = [decode_dims(largest), decode_dims(1), idle_dims] + [
            decode_dims(max(1, largest // 2))
        ] * (tp_ep - 3)
        values = [(d.token_count, d.decode_req_count, 0) for d in local]
        sync_owner._ep_zmq_communicator = _MaxOverRanks(values)
        buckets = []
        for dims in local:
            synced = DynamicInferenceContext._sync_decode_only_batch_dims(sync_owner, dims)
            assert synced is not None
            buckets.append(
                CUDAGraphBatchDimensionBuilder.match_graph_config(
                    synced,
                    bucket_list,
                    strict=True,
                    match_ep_token_counts=False,
                    num_speculative_tokens=k,
                )
            )
        assert all(b == buckets[0] for b in buckets), "EP ranks selected different graphs"
        bucket = buckets[0]
        if bucket is None:
            continue  # eager: every rank pads its own batch, under the global bound
        assert bucket.prefill_req_count == 0 and bucket.req_count >= largest
        rows = [_step_rows_per_rank(bucket, tp=tp, sp=sp, k=k, idle=False)] * (tp_ep - 1) + [
            _step_rows_per_rank(bucket, tp=tp, sp=sp, k=k, idle=True)
        ]
        gathered = sum(rows)
        assert gathered <= graph_bounds[bucket]
        if gathered == graph_bounds[bucket]:
            tight_buckets.add(bucket)
    # Tight: a step that fills its bucket gathers exactly the bound.
    assert tight_buckets

    # A prefilling rank anywhere disables bounded rows for every rank.
    sync_owner._ep_zmq_communicator = _MaxOverRanks([(9, 0, 1), (3 * (k + 1), 3, 0)])
    mixed_dims = InferenceBatchDimensions(token_count=9, prefill_req_count=1, decode_req_count=0)
    assert DynamicInferenceContext._sync_decode_only_batch_dims(sync_owner, mixed_dims) is None
    assert DynamicInferenceContext._sync_decode_only_batch_dims(sync_owner, decode_dims(3)) is None

    # Buckets sharing an MTP request count share MTP graphs, so they share a bound.
    shard = tp if sp and tp > 1 else 1
    for a in graph_bounds:
        for b in graph_bounds:
            if -(-a.req_count // shard) == -(-b.req_count // shard):
                assert graph_bounds[a] == graph_bounds[b]


@pytest.mark.parametrize(
    ("tp", "sp", "ep", "num_requests", "expected"),
    [
        # 1 request x 3 tokens pads to the smallest decode bucket; 4 EP ranks gather it.
        (1, False, 4, 1, None),
        (4, True, 4, 1, None),
        (1, False, 4, 128, 1536),
        (4, True, 4, 128, 384),
    ],
)
def test_decode_only_graph_row_bound_production_shapes(tp, sp, ep, num_requests, expected):
    """Per-graph bounds at 128 requests, 2 speculative tokens: the full batch keeps the global
    bound, a single request gets its bucket's (far smaller) one."""
    from megatron.core.inference.batch_dimensions_utils import (
        CUDAGraphBatchDimensionBuilder,
        InferenceBatchDimensions,
    )
    from megatron.core.transformer.moe.token_dispatcher_inference import (
        decode_only_dispatched_row_bound,
    )

    k, max_requests, max_tokens = 2, 128, 8192
    graphs, _ = CUDAGraphBatchDimensionBuilder.generate_cuda_graph_batch_dimensions_list(
        tp_size=tp,
        num_cuda_graphs=-1,
        cuda_graph_max_tokens=max_tokens,
        cuda_graph_mixed_prefill_request_count=16,
        max_requests=max_requests,
        max_tokens=max_tokens,
        max_sequence_length=max_tokens,
        use_cuda_graphs_for_non_decode_steps=True,
        num_speculative_tokens=k,
    )
    bucket = CUDAGraphBatchDimensionBuilder.match_graph_config(
        InferenceBatchDimensions(
            token_count=num_requests * (k + 1), prefill_req_count=0, decode_req_count=num_requests
        ),
        graphs,
        strict=True,
        match_ep_token_counts=False,
        num_speculative_tokens=k,
    )
    tokens = CUDAGraphBatchDimensionBuilder.decode_only_graph_token_counts(
        graphs, tp_size=tp, sequence_parallel=sp, num_speculative_tokens=k
    )[bucket]
    bound = decode_only_dispatched_row_bound(
        max_decode_tokens=tokens, tp_size=tp, sequence_parallel=sp, tp_ep_size=ep
    )
    shard = tp if sp else 1
    # The bucket's tokens, or the fused MTP forward's rows over its TP-rounded request count.
    fused_rows = -(-bucket.req_count // shard) * shard * (k + 1)
    assert bound == ep * max(bucket.token_count, fused_rows) // shard
    if expected is None:
        # The smallest bucket that holds one request: at most a TP-multiple of requests.
        assert bucket.req_count <= max(tp, 8)
        assert bound <= ep * max(tp, 8) * (k + 1) // shard
    else:
        assert bound == expected
