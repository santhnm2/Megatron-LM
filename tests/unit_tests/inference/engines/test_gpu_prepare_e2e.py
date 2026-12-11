# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""End-to-end: the GPU-side decode prepare generates exactly what the CPU prepare does.

The same requests run through a real engine (async scheduling, MTP with a draft KV plane, CUDA
graphs) twice: as is, where steady decode steps prepare on the GPU, and with every step forced
through the CPU prepare. Tokens, selected log probabilities and top-n log probabilities must be
bitwise identical, and the first run must actually have taken the GPU path.
"""

import gc

import pytest
import torch

from megatron.core.inference.config import AsyncScheduleMode
from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
from megatron.core.transformer.cuda_graphs import delete_cuda_graphs
from megatron.core.utils import is_fa_min_version
from tests.unit_tests.inference.engines.test_dynamic_engine import DynamicEngineTestConfig
from tests.unit_tests.inference.engines.test_dynamic_engine import (
    DynamicInferenceEngineTestBase as _DynamicEngineTestBase,
)
from tests.unit_tests.inference.engines.test_dynamic_engine import reset_rounder
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.single_rank


class TestGpuPrepareEndToEnd(_DynamicEngineTestBase):

    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
        )

    @classmethod
    def teardown_class(cls):
        delete_cuda_graphs()
        reset_rounder()
        Utils.destroy_model_parallel()

    @classmethod
    @torch.inference_mode()
    def _generate(cls, config, force_cpu_prepare, monkeypatch):
        gpu_steps = []
        with monkeypatch.context() as patch:
            if force_cpu_prepare:
                patch.setattr(DynamicInferenceContext, "gpu_prepare_ready", lambda self: False)
            else:
                publish = DynamicInferenceContext.gpu_prepare_publish

                def counted(self, *args, **kwargs):
                    gpu_steps.append(self.total_request_count)
                    return publish(self, *args, **kwargs)

                patch.setattr(DynamicInferenceContext, "gpu_prepare_publish", counted)
            env = cls._build_test_env(config)
            for request in env.requests:
                env.engine._add_request(request)
            finished = {}
            while env.engine.has_unfinished_requests():
                for record in env.engine.step_modern()["finished_requests"]:
                    finished[record.request_id] = (
                        list(record.generated_tokens),
                        record.generated_log_probs,
                        record.generated_top_n_logprobs,
                    )
            prompts = {r.request_id: r.prompt_tokens.tolist() for r in env.requests}
        del env
        delete_cuda_graphs()
        gc.collect()
        torch.cuda.empty_cache()
        return prompts, finished, gpu_steps

    @pytest.mark.internal
    @pytest.mark.skipif(not is_fa_min_version("2.7.3"), reason="needs flash attn >= 2.7.3")
    @pytest.mark.parametrize("model_provider", ["gpt", "hybrid"])
    @pytest.mark.parametrize("num_speculative_tokens", [1, 3])
    @pytest.mark.parametrize("zero_model_parameters", [False, True])
    def test_gpu_prepare_is_bitwise_identical(
        self, model_provider, num_speculative_tokens, zero_model_parameters, monkeypatch
    ):
        if model_provider == "hybrid":
            pytest.importorskip("mamba_ssm")
        config = DynamicEngineTestConfig(
            num_requests=6,
            # Prompts ending 6..36 tokens before a 256-token block boundary.
            min_prompt_length=220,
            max_prompt_length=250,
            # Fixed, different lengths: requests finish on different steps (compaction falls
            # back to the CPU prepare for one step) and cross a block boundary.
            num_tokens_to_generate=40,
            use_fixed_output_lengths=True,
            num_gap_steps=0,
            max_sequence_length=512,
            context_block_size_tokens=256,
            context_max_requests=8,
            num_speculative_tokens=num_speculative_tokens,
            mtp_num_layers=1,
            mtp_use_repeated_layer=True,
            # A hybrid model's head drafts through one attention layer, so it gets the draft KV
            # plane (as the production hybrid's head does).
            mtp_layer_pattern="*-",
            model_provider=model_provider,
            num_cuda_graphs=4,
            force_build_cuda_graphs=True,
            return_log_probs=True,
            top_n_logprobs=2,
            skip_prompt_log_probs=True,
            zero_model_parameters=zero_model_parameters,
            async_sched_mode=AsyncScheduleMode.ASYNC,
        )
        prompts_gpu, out_gpu, gpu_steps = self._generate(config, False, monkeypatch)
        prompts_cpu, out_cpu, _ = self._generate(config, True, monkeypatch)
        assert prompts_gpu == prompts_cpu
        assert gpu_steps, "no decode step took the GPU-side prepare"
        assert out_gpu.keys() == out_cpu.keys() == prompts_gpu.keys()
        for request_id, (tokens, log_probs, top_n) in out_cpu.items():
            gpu_tokens, gpu_log_probs, gpu_top_n = out_gpu[request_id]
            assert gpu_tokens == tokens, request_id
            assert gpu_log_probs == log_probs, request_id  # exact float equality
            assert gpu_top_n == top_n, request_id
