# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""inference_moe_combine_precision: config validation and the NVLS combine with a BF16 buffer.

The FlashInfer experts emit BF16 per-rank partials (their top-k sum is rounded in the kernel).
With an FP32 buffer the multimem reduce returns their correctly rounded sum; with a BF16 buffer
the in-switch BF16 reduce may also round its intermediate sums, so it is checked against that
bound (and for bit-exact replay). FP32 partials (the vLLM BF16 experts) are also rounded to BF16
before the cross-rank sum.
"""

import pytest
import torch

from megatron.core.activations import squared_relu
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


def _make_config(**overrides):
    kwargs = dict(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=4,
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
        activation_func=squared_relu,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


_MXFP8 = dict(fp8="hybrid", fp8_recipe="mxfp8", fp8_param=True)


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        _MXFP8,
        {"inference_grouped_gemm_backend": "vllm"},
        # Settings that never build the NVLS combine buffer ignore the precision.
        {"transformer_impl": "transformer_engine", "inference_moe_token_dispatcher_type": "nccl"},
    ],
    ids=["flashinfer-bf16", "flashinfer-mxfp8", "vllm-bf16", "not-inference-optimized"],
)
def test_bf16_combine_accepted(overrides):
    _make_config(inference_moe_combine_precision="bf16", **overrides)


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"inference_moe_token_dispatcher_type": "nccl"}, "only to the 'nvls' dispatcher"),
        ({"inference_grouped_gemm_backend": "torch"}, "not supported by the torch"),
        ({"inference_grouped_gemm_backend": "vllm", **_MXFP8}, "MXFP8 experts on the vLLM"),
        ({"inference_moe_nvfp4_recipe": "per_token"}, "inference_moe_nvfp4_recipe requires"),
    ],
    ids=["nccl", "torch", "vllm-mxfp8", "nvfp4"],
)
def test_bf16_combine_rejected(overrides, match):
    with pytest.raises(ValueError, match=match):
        _make_config(inference_moe_combine_precision="bf16", **overrides)


def test_bf16_combine_rejected_in_batch_invariant_mode():
    """Batch-invariant mode keeps the FP32 buffer that its ordered reduce-scatter-v sums."""
    with pytest.raises(ValueError, match="requires inference_moe_combine_precision='fp32'"):
        _make_config(inference_moe_combine_precision="bf16", batch_invariant_mode=True, **_MXFP8)


_ENGINE_MAX_TOKENS = 256
_HIDDEN = 256


def _bf16_ulp(x: torch.Tensor) -> torch.Tensor:
    return torch.exp2(torch.floor(torch.log2(x.abs().clamp_min(1e-30))) - 7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPUs")
class TestNVLSBF16Combine:
    """NVLS reduce-scatter-v with an FP32 vs a BF16 combine buffer, under CUDA-graph replay."""

    @classmethod
    def setup_class(cls):
        from megatron.core.transformer.moe.token_dispatcher_inference import (
            NVLSAllGatherVDispatcher,
        )

        NVLSAllGatherVDispatcher._delete_buffers()
        Utils.initialize_model_parallel(1, 1, expert_model_parallel_size=Utils.world_size)

    @classmethod
    def teardown_class(cls):
        from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
        from megatron.core.transformer.moe.token_dispatcher_inference import (
            NVLSAllGatherVDispatcher,
        )

        NVLSAllGatherVDispatcher._delete_buffers()
        SymmetricMemoryManager.destroy()
        Utils.destroy_model_parallel()

    def _dispatcher(self, combine_dtype):
        from megatron.core.inference.communication.torch_symm_triton import (
            are_tensors_nvls_eligible,
        )
        from megatron.core.parallel_state import get_expert_model_parallel_group
        from megatron.core.transformer.moe.moe_utils import get_default_pg_collection
        from megatron.core.transformer.moe.token_dispatcher_inference import (
            NVLSAllGatherVDispatcher,
        )

        ep = Utils.world_size
        if ep < 2 or ep & (ep - 1):
            pytest.skip("needs a power-of-two EP group of at least two ranks")
        if not are_tensors_nvls_eligible(torch.empty(4, device="cuda")):
            pytest.skip("needs NVLS")
        config = _make_config(
            hidden_size=_HIDDEN,
            num_moe_experts=2 * ep,
            moe_router_topk=2,
            expert_model_parallel_size=ep,
            inference_moe_combine_precision="bf16" if combine_dtype == torch.bfloat16 else "fp32",
        )
        NVLSAllGatherVDispatcher._delete_buffers()
        NVLSAllGatherVDispatcher.allocate_buffers(
            per_rank_worst_case_token_count=_ENGINE_MAX_TOKENS,
            topk=2,
            hidden_size=_HIDDEN,
            tp_ep_group=get_expert_model_parallel_group(),
            combine_dtype=combine_dtype,
        )
        rank = torch.distributed.get_rank()
        dispatcher = NVLSAllGatherVDispatcher(
            num_local_experts=2,
            local_expert_indices=[2 * rank, 2 * rank + 1],
            config=config,
            pg_collection=get_default_pg_collection(),
            runs_metadata_sync=True,
        )
        assert NVLSAllGatherVDispatcher._get_rsv_tensor().dtype == combine_dtype
        return dispatcher

    def _combine(self, combine_dtype, partials, tokens_per_rank, replays=1):
        """Dispatch, write this rank's ``partials`` into the combine buffer as the experts do,
        and combine, all in one CUDA graph. Returns every replay's output."""
        from megatron.core.transformer.moe.token_dispatcher_inference import (
            NVLSAllGatherVDispatcher,
        )

        dispatcher = self._dispatcher(combine_dtype)
        rank = torch.distributed.get_rank()
        local = tokens_per_rank[rank]
        hidden = torch.zeros(local, _HIDDEN, device="cuda", dtype=torch.bfloat16)
        probs = torch.ones(local, 2, device="cuda")
        routing = torch.zeros(local, 2, device="cuda", dtype=torch.int64)
        rsv = NVLSAllGatherVDispatcher._get_rsv_tensor()
        total = sum(tokens_per_rank)

        def step():
            dispatcher.routing_map = routing
            dispatcher._local_tokens = local
            dispatcher.token_dispatch(hidden, probs)
            rsv[:total].copy_(partials)  # the expert kernels write here
            return dispatcher.token_combine(rsv)

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            step()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = step()
        results = []
        for _ in range(replays):
            graph.replay()
            results.append(out.clone())
        torch.cuda.synchronize()
        assert all(r.dtype == torch.bfloat16 and r.shape == (local, _HIDDEN) for r in results)
        return results

    @staticmethod
    def _bound(exact, largest, ep, rounded_partials):
        """Rigorous error bound for the BF16 combine: the in-switch BF16 reduce may round each
        of its ep - 1 intermediate sums (each at most ep * largest) and the result to BF16, and
        FP32 partials are first rounded to BF16."""
        bound = _bf16_ulp(exact) / 2 + (ep - 1) * _bf16_ulp(ep * largest) / 2
        if rounded_partials:
            bound = bound + ep * _bf16_ulp(largest) / 2
        return bound

    def _everyone(self, partials, tokens_per_rank):
        ep, rank = Utils.world_size, torch.distributed.get_rank()
        everyone = [torch.empty_like(partials) for _ in range(ep)]
        torch.distributed.all_gather(everyone, partials)
        start = sum(tokens_per_rank[:rank])
        rows = slice(start, start + tokens_per_rank[rank])
        exact = sum(p[rows].double() for p in everyone)
        largest = torch.stack([p[rows].abs() for p in everyone]).amax(0).double()
        return exact, largest

    @pytest.mark.parametrize("spread", ["randn", "wide", "cancel"])
    def test_bf16_partials(self, spread):
        """BF16 partials (the FlashInfer experts): the FP32 buffer gives the correctly rounded sum;
        the BF16 buffer replays bit-exactly and stays within the BF16-intermediate bound."""
        ep = Utils.world_size
        rank = torch.distributed.get_rank()
        tokens_per_rank = [max(1, 37 + 11 * r) for r in range(ep)]  # uneven, as in decode
        total = sum(tokens_per_rank)
        gen = torch.Generator(device="cuda").manual_seed(100 + rank)
        partials = torch.randn(total, _HIDDEN, generator=gen, device="cuda")
        if spread == "wide":
            partials *= torch.exp2(
                torch.randint(-20, 20, partials.shape, generator=gen, device="cuda").float()
            )
        elif spread == "cancel":  # rank partials of equal magnitude and alternating sign
            base = torch.randn(
                total,
                _HIDDEN,
                generator=torch.Generator(device="cuda").manual_seed(5),
                device="cuda",
            )
            partials = base * (1 if rank % 2 == 0 else -1) + partials * 1e-2
        partials = partials.bfloat16()

        fp32 = self._combine(torch.float32, partials.float(), tokens_per_rank)[0]
        bf16 = self._combine(torch.bfloat16, partials, tokens_per_rank, replays=3)
        assert all(
            torch.equal(bf16[0], r) for r in bf16[1:]
        ), "BF16 combine must replay bit-exactly"

        exact, largest = self._everyone(partials, tokens_per_rank)
        # Four BF16 partials sum exactly in FP32 at these spreads, so FP32 is correctly rounded.
        torch.testing.assert_close(fp32, exact.float().bfloat16(), rtol=0, atol=0)
        error = (bf16[0].double() - exact).abs()
        assert (error <= self._bound(exact, largest, ep, rounded_partials=False)).all()

    def test_fp32_partials_within_rounding_bound(self):
        """FP32 partials (vLLM BF16 experts) are rounded to BF16 before the cross-rank sum."""
        ep = Utils.world_size
        rank = torch.distributed.get_rank()
        tokens_per_rank = [64] * ep
        total = sum(tokens_per_rank)
        gen = torch.Generator(device="cuda").manual_seed(7 + rank)
        partials = torch.randn(total, _HIDDEN, generator=gen, device="cuda")

        bf16 = self._combine(torch.bfloat16, partials.bfloat16(), tokens_per_rank)[0]
        exact, largest = self._everyone(partials, tokens_per_rank)
        error = (bf16.double() - exact).abs()
        assert (error <= self._bound(exact, largest, ep, rounded_partials=True)).all()
