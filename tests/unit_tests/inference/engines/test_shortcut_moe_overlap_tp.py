# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Shortcut-MoE inference overlap at tensor-parallel size 2.

With overlap, only routed expert compute runs on a side stream. Routing, NVLS dispatch
and combine, the paired GDP or attention layer and the shared expert run on the calling
stream, together with every TP sequence-parallel collective. The kernels and their inputs
are the same as in the serial schedule, so the generated tokens and their log-probs must
match it exactly, in eager mode and with CUDA graphs, for expert-tensor-parallel and
expert-parallel layouts.

The same holds with speculative decoding: the verify step, the MTP draft-KV commit pass and the
draft depths run the same kernels whichever schedule the shortcut pairs take, whether the MTP
block is itself a shortcut pair or (`moe_shortcut_disable_mtp`) an ordinary attention + MoE
stack, and whether an expert-parallel peer is idle and only issues dummy forwards.
"""

import gc
import random
import types

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.activations import squared_relu
from megatron.core.inference.config import (
    InferenceConfig,
    MambaInferenceStateConfig,
    mtp_layer_types_from_model,
)
from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
from megatron.core.inference.engines import DynamicInferenceEngine
from megatron.core.inference.inference_request import DynamicInferenceRequest
from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
    GPTInferenceWrapper,
)
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.inference.text_generation_controllers.text_generation_controller import (
    TextGenerationController,
)
from megatron.core.models.hybrid.hybrid_layer_specs import (
    shortcut_fusion_stack_spec,
    wide_residual_gated_delta_product_inference_stack_spec,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.models.hybrid.shortcut_block import ShortcutMoEBlock
from megatron.core.ssm.packed_seq_helpers import check_fla_sequence_packing_support
from megatron.core.tensor_parallel import inference_layers
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.attention import HAVE_FA3
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.moe import token_dispatcher_inference
from megatron.core.transformer.moe.token_dispatcher_inference import NVLSAllGatherVDispatcher
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.wide_residual_config import WideResidualConfig
from megatron.core.utils import is_fa_min_version
from tests.unit_tests.inference.engines.ssm_test_helpers import HAVE_GDP_DEPS
from tests.unit_tests.inference.engines.test_gdp_cuda_graph_e2e import (
    FLASH_ATTENTION_VERSION,
    MAX_SEQ_LEN,
    NUM_CUDA_GRAPHS,
    VOCAB_SIZE,
)
from tests.unit_tests.inference.engines.test_gdp_cuda_graph_e2e import (
    TestGDPCudaGraphE2E as _GDPGraphTest,
)
from tests.unit_tests.test_utilities import Utils, clear_nvte_env_vars

NUM_TOKENS_TO_GENERATE = 8

# FA4 cannot split KV on SM90, and it picks a split for these batches unless batch-invariant mode
# pins num_splits=1, which overlap rejects. Pin FA3, Hopper's native kernel, there instead.
_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9
_FLASH_VERSION = (3 if HAVE_FA3 else None) if _SM90 else FLASH_ATTENTION_VERSION

# (expert TP, EP, TP collectives, layer pattern, fused residual seams) at TP 2. "nccl" forces
# the TP layers onto their NCCL fallback. NCCL TP and NVLS dispatch collectives both run on the
# calling stream. "*E*E" pairs each MoE with attention; "ME*E" also pairs one with GDP. With
# fused seams ("*EME": the GDP pair follows a deferred write) the GDP pair's input all-gather
# rides in the dispatch kernel.
LAYOUTS = [
    pytest.param(2, 1, "nvls", "*E*E", False, id="tp2_etp2"),
    pytest.param(1, 2, "nvls", "*E*E", False, id="tp2_ep2"),
    pytest.param(2, 1, "nccl", "*E*E", False, id="tp2_etp2_nccl_tp"),
    pytest.param(2, 1, "nvls", "ME*E", False, id="tp2_etp2_gdp"),
    pytest.param(2, 1, "nvls", "*EME", True, id="tp2_etp2_gdp_fused_seams"),
    pytest.param(1, 2, "nvls", "*EME", True, id="tp2_ep2_gdp_fused_seams"),
    pytest.param(2, 1, "nccl", "*EME", True, id="tp2_etp2_gdp_fused_seams_nccl_tp"),
]

# (expert TP, EP, MTP block is a shortcut pair, speculative tokens, repeated MTP layer, idle rank)
# at TP 2 with the decoder "*E*E" and one "*E" MTP depth per layer. A repeated layer drafts
# through the MTP KV cache (the commit pass, then one forward per depth); separate layers draft
# without it and so without an inference context, which keeps the MTP pairs serial. "idle"
# leaves the second data-parallel rank without requests, so it only issues EP dummy forwards.
MTP_LAYOUTS = [
    pytest.param(1, 2, True, 2, True, False, id="tp2_ep2_shortcut_mtp_k2"),
    pytest.param(2, 1, True, 1, True, False, id="tp2_etp2_shortcut_mtp_k1"),
    pytest.param(1, 2, False, 1, True, False, id="tp2_ep2_disable_shortcut_mtp_k1"),
    pytest.param(2, 1, False, 2, True, False, id="tp2_etp2_disable_shortcut_mtp_k2"),
    pytest.param(1, 2, True, 2, False, False, id="tp2_ep2_shortcut_mtp_no_kv_cache_k2"),
    pytest.param(1, 2, True, 2, True, True, id="tp2_ep2_shortcut_mtp_k2_idle_rank"),
    pytest.param(1, 2, False, 1, True, True, id="tp2_ep2_disable_shortcut_mtp_k1_idle_rank"),
]
# The same with the attention + GDP decoder "*EME" and fused residual seams.
FUSED_MTP_LAYOUTS = [
    pytest.param(1, 2, True, 2, True, False, id="tp2_ep2_fused_seams_shortcut_mtp_k2"),
    pytest.param(1, 2, True, 2, True, True, id="tp2_ep2_fused_seams_shortcut_mtp_k2_idle_rank"),
    pytest.param(2, 1, False, 1, True, False, id="tp2_etp2_fused_seams_disable_shortcut_mtp_k1"),
]


def _skip_without_gdp():
    if not HAVE_GDP_DEPS:
        pytest.skip("GDP requires fla + mamba_ssm + einops")
    ok, reason = check_fla_sequence_packing_support()
    if not ok:
        pytest.skip(reason)


@pytest.mark.internal
@pytest.mark.skipif(not is_fa_min_version("2.7.3"), reason="need flash attn")
@pytest.mark.skipif(_SM90 and not HAVE_FA3, reason="FA4 cannot split KV on SM90; needs FA3")
class TestShortcutMoEOverlapTP:
    """Overlap must reproduce the serial schedule bit for bit at TP 2."""

    def setup_method(self, method):
        self._model = None
        clear_nvte_env_vars()
        Utils.initialize_distributed()
        if torch.distributed.get_world_size() % 2:
            pytest.skip("needs an even number of ranks")

    def teardown_method(self, method):
        # Free the captured graphs before their communicators are destroyed: they hold NCCL
        # work (e.g. the TP logits gather), and some torch builds then hang in
        # destroy_process_group.
        if self._model is not None:
            _GDPGraphTest._reset_cuda_graph_state(self._model)
            self._model = None
        gc.collect()
        torch.cuda.synchronize()
        NVLSAllGatherVDispatcher._delete_buffers()
        SymmetricMemoryManager.destroy()
        Utils.destroy_model_parallel()

    def _create_model(self, expert_tp, ep, pattern, fused=False, **mtp_config):
        torch.manual_seed(1234)
        if fused:
            mtp_config.update(moe_shortcut_wide_residual_norm_fusion=True, hidden_dropout=0.0)
        config = TransformerConfig(
            **mtp_config,
            params_dtype=torch.bfloat16,
            num_layers=4,
            hidden_size=256,
            num_attention_heads=16,
            ffn_hidden_size=512,
            activation_func=squared_relu,
            mamba_num_heads=8,
            mamba_head_dim=32,
            mamba_num_groups=8,
            mamba_state_dim=64,
            gdp_num_householder=2,
            num_moe_experts=8,
            moe_router_topk=2,
            moe_router_pre_softmax=True,
            moe_router_dtype="fp32",
            moe_token_dispatcher_type="alltoall",
            moe_shortcut_connection=True,
            moe_shared_expert_intermediate_size=512,
            # The fused seams take the shortcut add, which leaves no post-norm site.
            moe_shortcut_post_norm=not fused,
            wide_residual=WideResidualConfig(num_streams=3),
            use_cpu_initialization=True,
            transformer_impl="inference_optimized",
            inference_moe_token_dispatcher_type="nvls",
            normalization="RMSNorm",
            cuda_graph_impl="local",
            inference_cuda_graph_scope="block",
            inference_rng_tracker=True,
            tensor_model_parallel_size=2,
            sequence_parallel=True,
            expert_tensor_parallel_size=expert_tp,
            expert_model_parallel_size=ep,
            pipeline_model_parallel_size=1,
            pipeline_dtype=torch.bfloat16,
            add_bias_linear=False,
            is_hybrid_model=True,
            attention_dropout=0.0,
            attention_backend=AttnBackend.flash,
            flash_attention_version=_FLASH_VERSION,
        )
        stack_spec = wide_residual_gated_delta_product_inference_stack_spec
        model = HybridModel(
            config=config,
            hybrid_stack_spec=shortcut_fusion_stack_spec(stack_spec) if fused else stack_spec,
            vocab_size=VOCAB_SIZE,
            max_sequence_length=MAX_SEQ_LEN,
            parallel_output=True,
            hybrid_layer_pattern=pattern,
            pre_process=True,
            post_process=True,
        ).cuda()
        blocks = [layer for layer in model.decoder.layers if isinstance(layer, ShortcutMoEBlock)]
        assert len(blocks) == 2
        for param in model.parameters():
            param.data = param.data.to(config.params_dtype)
        model.eval()
        return model

    def _build_engine(self, model, num_cuda_graphs, overlap, num_speculative_tokens=0):
        _GDPGraphTest._reset_cuda_graph_state(model)
        context = DynamicInferenceContext(
            model_config=model.config,
            inference_config=InferenceConfig(
                max_sequence_length=MAX_SEQ_LEN,
                buffer_size_gb=0.5,
                materialize_only_last_token_logits=False,
                mamba_inference_state_config=MambaInferenceStateConfig.from_model(model),
                unified_memory_level=0,
                num_cuda_graphs=num_cuda_graphs,
                use_cuda_graphs_for_non_decode_steps=True,
                sampling_backend="torch",
                inference_shortcut_moe_overlap=overlap,
                num_speculative_tokens=num_speculative_tokens,
                mtp_layer_type_list=(
                    mtp_layer_types_from_model(model) if num_speculative_tokens else None
                ),
            ),
        )
        wrapper = GPTInferenceWrapper(model, context)
        wrapper.model_is_pipeline_parallel = False
        controller = TextGenerationController(
            inference_wrapped_model=wrapper,
            tokenizer=types.SimpleNamespace(
                vocab_size=VOCAB_SIZE, detokenize=lambda tokens: "tokenized_prompt"
            ),
        )
        return DynamicInferenceEngine(controller, context)

    @staticmethod
    def _make_request(req_id, prompt):
        return DynamicInferenceRequest(
            request_id=req_id,
            prompt_tokens=prompt,
            sampling_params=SamplingParams(
                num_tokens_to_generate=NUM_TOKENS_TO_GENERATE,
                termination_id=-1,
                top_k=1,
                return_log_probs=True,
            ),
        )

    def _run(self, engine, prompts, idle=False):
        """Run to completion, adding half of the requests once the first half decodes.

        The late arrivals force mixed prefill+decode steps. An idle rank adds no requests and,
        like the engine loop, runs a dummy forward on every step an expert-parallel peer runs.
        """
        if not idle:
            for i, prompt in enumerate(prompts[:2]):
                engine._add_request(self._make_request(i, prompt))
        pending = [] if idle else list(enumerate(prompts))[2:]
        finished, graphed = {}, []
        while True:
            local_work = int(engine.has_unfinished_requests() or bool(pending))
            global_work = torch.tensor([local_work], device="cuda")
            torch.distributed.all_reduce(global_work)
            if not global_work.item():
                break
            if not local_work:
                engine.controller.dummy_forward()
                engine.context.step_count += 1
                continue
            dims = engine.context.batch_dimensions
            if pending and graphed and dims.decode_req_count > 0:
                for i, prompt in pending:
                    engine._add_request(self._make_request(i, prompt))
                pending = []
            result = engine.step_modern()
            graphed.append(engine.context.using_cuda_graph_this_step())
            for request in result["finished_requests"]:
                finished[request.request_id] = (
                    list(request.generated_tokens),
                    [float(x) for x in request.generated_log_probs],
                    list(request.acceptance_step_lengths),
                )
        return finished, graphed

    def _count_overlap_calls(self, monkeypatch):
        """Record (layer number, is MTP) for every block that takes the overlap schedule."""
        calls = []
        overlap_forward = ShortcutMoEBlock._forward_inference_overlap

        def counting_overlap_forward(block, *args, **kwargs):
            calls.append((block.layer_number, block.is_mtp_layer))
            return overlap_forward(block, *args, **kwargs)

        monkeypatch.setattr(
            ShortcutMoEBlock, "_forward_inference_overlap", counting_overlap_forward
        )
        return calls

    def _count_fused_collectives(self, monkeypatch):
        """Count dispatcher collectives that carry a fused SP all-gather / reduce-scatter."""
        counts = {"gather": 0, "reduce_scatter": 0}
        all_gatherv = token_dispatcher_inference.multimem_all_gatherv_3tensor
        reduce_scatter_v = token_dispatcher_inference.multimem_reduce_scatter_v

        def counting_all_gatherv(*args, **kwargs):
            counts["gather"] += kwargs.get("sp_input") is not None
            return all_gatherv(*args, **kwargs)

        def counting_reduce_scatter_v(*args, **kwargs):
            counts["reduce_scatter"] += kwargs.get("sp_input") is not None
            return reduce_scatter_v(*args, **kwargs)

        monkeypatch.setattr(
            token_dispatcher_inference, "multimem_all_gatherv_3tensor", counting_all_gatherv
        )
        monkeypatch.setattr(
            token_dispatcher_inference, "multimem_reduce_scatter_v", counting_reduce_scatter_v
        )
        return counts

    def _compare(self, serial, overlapped, num_prompts, idle):
        if idle:
            assert not serial and not overlapped
            return
        assert sorted(serial) == list(range(num_prompts))
        for req_id, (tokens, log_probs, accepted) in serial.items():
            assert overlapped[req_id][0] == tokens, f"request {req_id}: tokens differ"
            # Bitwise: both schedules run the same kernels on the same inputs.
            assert overlapped[req_id][1] == log_probs, f"request {req_id}: log-probs differ"
            assert overlapped[req_id][2] == accepted, f"request {req_id}: acceptance differs"

    @pytest.mark.parametrize("expert_tp,ep,tp_comm,pattern,fused", LAYOUTS)
    @torch.inference_mode()
    def test_overlap_matches_serial(self, monkeypatch, expert_tp, ep, tp_comm, pattern, fused):
        """The serial schedule keeps every collective separate, so this also checks that the
        overlap schedule's fused SP + dispatcher collectives reproduce them exactly."""
        if "M" in pattern:
            _skip_without_gdp()
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=2,
            expert_model_parallel_size=ep,
            expert_tensor_parallel_size=expert_tp,
        )
        random.seed(123)
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(
            seed=123, inference_rng_tracker=True, use_cudagraphable_rng=False, force_reset_rng=True
        )
        if tp_comm == "nccl":
            monkeypatch.setattr(inference_layers, "are_tensors_nvls_eligible", lambda *t: False)
        overlap_calls = self._count_overlap_calls(monkeypatch)
        fused_counts = self._count_fused_collectives(monkeypatch)

        model = self._model = self._create_model(expert_tp, ep, pattern, fused=fused)
        device = torch.cuda.current_device()
        # Same prompts on every rank (seeded above); none a multiple of the GDP chunk size.
        prompts = [
            torch.randint(0, VOCAB_SIZE, (n,), dtype=torch.int64, device=device)
            for n in (70, 129, 33, 200)
        ]
        for num_cuda_graphs in (None, NUM_CUDA_GRAPHS):
            serial, serial_graphed = self._run(
                self._build_engine(model, num_cuda_graphs, overlap=False), prompts
            )
            assert not overlap_calls
            assert fused_counts == {"gather": 0, "reduce_scatter": 0}
            overlapped, overlap_graphed = self._run(
                self._build_engine(model, num_cuda_graphs, overlap=True), prompts
            )
            assert overlap_calls, "the overlap schedule never ran"
            overlap_calls.clear()
            # Every pair's shared-expert reduce-scatter joins the combine on the NVLS TP path;
            # the GDP pair's input gather joins the dispatch only with fused seams. The NCCL TP
            # path keeps both separate.
            nvls = tp_comm == "nvls"
            assert (fused_counts["reduce_scatter"] > 0) == nvls, fused_counts
            assert (fused_counts["gather"] > 0) == (nvls and fused), fused_counts
            fused_counts.update(gather=0, reduce_scatter=0)

            self._compare(serial, overlapped, len(prompts), idle=False)
            assert any(overlap_graphed) == (num_cuda_graphs is not None), overlap_graphed
            assert serial_graphed == overlap_graphed

    @pytest.mark.parametrize(
        "expert_tp,ep,shortcut_mtp,num_speculative_tokens,repeated,idle,fused",
        [pytest.param(*p.values, False, id=p.id) for p in MTP_LAYOUTS]
        + [pytest.param(*p.values, True, id=p.id) for p in FUSED_MTP_LAYOUTS],
    )
    @torch.inference_mode()
    def test_overlap_matches_serial_with_mtp(
        self,
        monkeypatch,
        expert_tp,
        ep,
        shortcut_mtp,
        num_speculative_tokens,
        repeated,
        idle,
        fused,
    ):
        if fused:
            _skip_without_gdp()
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=2,
            expert_model_parallel_size=ep,
            expert_tensor_parallel_size=expert_tp,
        )
        random.seed(123)
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(
            seed=123, inference_rng_tracker=True, use_cudagraphable_rng=False, force_reset_rng=True
        )
        overlap_calls = self._count_overlap_calls(monkeypatch)
        mtp_num_layers = 1 if repeated else num_speculative_tokens
        model = self._model = self._create_model(
            expert_tp,
            ep,
            ("*EME" if fused else "*E*E") + "/*E" * mtp_num_layers,
            fused=fused,
            mtp_num_layers=mtp_num_layers,
            mtp_use_repeated_layer=repeated,
            moe_shortcut_disable_mtp=not shortcut_mtp,
        )
        mtp_blocks = [m for m in model.mtp.modules() if isinstance(m, ShortcutMoEBlock)]
        assert len(mtp_blocks) == (mtp_num_layers if shortcut_mtp else 0)
        # Without requests on the second data-parallel rank, its EP peers step alone.
        idle_rank = idle and parallel_state.get_data_parallel_rank() == 1
        device = torch.cuda.current_device()
        prompts = [
            torch.randint(0, VOCAB_SIZE, (n,), dtype=torch.int64, device=device)
            for n in (70, 129, 33, 200)
        ]
        for num_cuda_graphs in (None, NUM_CUDA_GRAPHS):
            runs = {}
            for overlap in (False, True):
                engine = self._build_engine(model, num_cuda_graphs, overlap, num_speculative_tokens)
                assert engine.context.enable_mtp_kv_cache == repeated
                runs[overlap] = self._run(engine, prompts, idle=idle_rank)
                if not overlap:
                    assert not overlap_calls
            (serial, serial_graphed), (overlapped, overlap_graphed) = runs[False], runs[True]
            # Every rank, idle or not, runs the decoder pairs with overlap; the MTP pairs take it
            # exactly when the draft forwards carry the inference context (the MTP KV cache).
            assert {is_mtp for _, is_mtp in overlap_calls} == (
                {False, True} if shortcut_mtp and repeated else {False}
            ), sorted(set(overlap_calls))
            overlap_calls.clear()
            self._compare(serial, overlapped, len(prompts), idle=idle_rank)
            if not idle_rank:
                assert any(overlap_graphed) == (num_cuda_graphs is not None), overlap_graphed
                assert serial_graphed == overlap_graphed
