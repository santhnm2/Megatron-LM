# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch

from megatron.core.inference.contexts.fused_kv_append_kernel import (
    HAVE_TRITON,
    triton_append_key_value_cache,
)
from megatron.core.inference.contexts.gpu_view import ContextGPUView


def _gpu_memory_gb() -> float:
    """Return free GPU memory in GiB."""
    free, _ = torch.cuda.mem_get_info()
    return free / (1024**3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(not HAVE_TRITON, reason="Triton required")
class TestKVAppendLargeBlockIdx:
    """Verify that the Triton KV-append kernel writes to the correct cache
    position when block indices exceed 2^16 - 1.

    The kernel (``_append_kv_cache_kernel``) computes:

        dest_offset = block_idx * stride_cache_block + ...

    Triton performs this multiplication in the dtype of ``block_idx``, which is
    loaded from ``token_to_block_idx``. ``ContextGPUView`` owns that tensor.

    With a typical stride of 2^15 (= 256 pos x 1 head x 128 dim) the product
    overflows **signed int32** the moment block_idx >= 2^16:

        2^16 × 2^15 =  2**31 -> wraps to −2^31

    The wrapped negative offset makes the kernel scatter KV data to an invalid
    address (CUDA fault) or a wrong-but-valid one (silent accuracy corruption).
    """

    @pytest.mark.internal
    @pytest.mark.skipif(
        not torch.cuda.is_available() or _gpu_memory_gb() < 10.0,
        reason="Needs >= 10 GiB free GPU memory to allocate the overflow-sized cache",
    )
    def test_kv_append_block_idx_overflow(self):
        """Trigger the int32 overflow boundary.

        stride_cache_block = 256 × 1 × 128 = 2^15.
        block_idx = 2^16 -> offset = 2**31  (overflows signed int32).

        The block_idx tensor is created with the same dtype that
        ContextGPUView.token_to_block_idx uses. If that dtype is int32 the
        offset wraps and the kernel writes to the wrong address; if int64 the
        offset is computed correctly and the assertion passes.
        """
        device = "cuda"
        total_blocks = 65_537
        block_size = 256
        num_heads = 1
        h_dim = 128
        target_block = 65_536
        n_tokens = 1
        layer = 0

        view = ContextGPUView(max_requests=4, max_tokens=32, max_kv_blocks=4, device=device)
        block_idx_dtype = view.token_to_block_idx.dtype

        memory_buffer = torch.zeros(
            2, 1, total_blocks, block_size, num_heads, h_dim, dtype=torch.bfloat16, device=device
        )
        key = torch.randn(n_tokens, 1, num_heads, h_dim, dtype=torch.bfloat16, device=device)
        value = torch.randn(n_tokens, 1, num_heads, h_dim, dtype=torch.bfloat16, device=device)

        block_indices = torch.tensor([target_block], dtype=block_idx_dtype, device=device)
        local_positions = torch.zeros(n_tokens, dtype=torch.int32, device=device)

        triton_append_key_value_cache(
            layer_number=layer,
            key=key,
            value=value,
            memory_buffer=memory_buffer,
            padded_active_token_count=n_tokens,
            token_to_block_idx=block_indices,
            token_to_local_position_within_kv_block=local_positions,
            dummy_block_idx=-1,
        )

        try:
            torch.cuda.synchronize()
        except RuntimeError as e:
            pytest.fail(
                f"CUDA error during KV append — likely int32 offset overflow "
                f"(token_to_block_idx dtype is {block_idx_dtype}): {e}"
            )

        expected_key = key.squeeze(1)[0]
        expected_value = value.squeeze(1)[0]
        actual_key = memory_buffer[0, layer, target_block, 0]
        actual_value = memory_buffer[1, layer, target_block, 0]

        assert torch.equal(actual_key, expected_key), (
            f"Key not at expected cache position (block {target_block}). "
            f"token_to_block_idx dtype is {block_idx_dtype}; "
            f"stride_cache_block = {block_size * num_heads * h_dim}, "
            f"block_idx * stride = {target_block * block_size * num_heads * h_dim} "
            f"(overflows int32 at 2**31 = {2**31})."
        )
        assert torch.equal(
            actual_value, expected_value
        ), f"Value not at expected cache position (block {target_block})."


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(not HAVE_TRITON, reason="Triton required")
class TestKVAppendDummyBlockSkip:
    """Tokens routed to the dummy block must not reach the cache.

    ``add_request`` points recomputed prefix tokens at ``dummy_block_idx`` so they
    do not overwrite a shared, already-populated block. The kernel drops those
    stores instead of writing the scratch block nobody reads.
    """

    @pytest.mark.internal
    def test_dummy_block_tokens_are_not_written(self):
        device = "cuda"
        total_blocks = 4
        block_size = 8
        num_heads = 2
        h_dim = 16
        layer = 0
        dummy_block = total_blocks - 1
        real_block = 1

        view = ContextGPUView(max_requests=4, max_tokens=32, max_kv_blocks=4, device=device)
        block_idx_dtype = view.token_to_block_idx.dtype

        memory_buffer = torch.full(
            (2, 1, total_blocks, block_size, num_heads, h_dim),
            7.0,
            dtype=torch.bfloat16,
            device=device,
        )
        untouched = memory_buffer.clone()

        # Two tokens: the first is a normal write, the second is redirected.
        key = torch.randn(2, 1, num_heads, h_dim, dtype=torch.bfloat16, device=device)
        value = torch.randn(2, 1, num_heads, h_dim, dtype=torch.bfloat16, device=device)
        block_indices = torch.tensor(
            [real_block, dummy_block], dtype=block_idx_dtype, device=device
        )
        local_positions = torch.tensor([0, 3], dtype=torch.int32, device=device)

        triton_append_key_value_cache(
            layer_number=layer,
            key=key,
            value=value,
            memory_buffer=memory_buffer,
            padded_active_token_count=2,
            token_to_block_idx=block_indices,
            token_to_local_position_within_kv_block=local_positions,
            dummy_block_idx=dummy_block,
        )
        torch.cuda.synchronize()

        # The real token landed.
        assert torch.equal(memory_buffer[0, layer, real_block, 0], key.squeeze(1)[0])
        assert torch.equal(memory_buffer[1, layer, real_block, 0], value.squeeze(1)[0])

        # The dummy block is byte-for-byte unchanged.
        assert torch.equal(memory_buffer[:, :, dummy_block], untouched[:, :, dummy_block])

    @pytest.mark.internal
    def test_writes_proceed_when_no_token_is_redirected(self):
        """Control: an out-of-range sentinel masks nothing."""
        device = "cuda"
        block_size, num_heads, h_dim, layer = 8, 2, 16, 0

        view = ContextGPUView(max_requests=4, max_tokens=32, max_kv_blocks=4, device=device)
        memory_buffer = torch.zeros(
            (2, 1, 4, block_size, num_heads, h_dim), dtype=torch.bfloat16, device=device
        )
        key = torch.randn(1, 1, num_heads, h_dim, dtype=torch.bfloat16, device=device)
        value = torch.randn(1, 1, num_heads, h_dim, dtype=torch.bfloat16, device=device)

        triton_append_key_value_cache(
            layer_number=layer,
            key=key,
            value=value,
            memory_buffer=memory_buffer,
            padded_active_token_count=1,
            token_to_block_idx=torch.tensor(
                [2], dtype=view.token_to_block_idx.dtype, device=device
            ),
            token_to_local_position_within_kv_block=torch.zeros(
                1, dtype=torch.int32, device=device
            ),
            dummy_block_idx=-1,
        )
        torch.cuda.synchronize()

        assert torch.equal(memory_buffer[0, layer, 2, 0], key.squeeze(1)[0])
        assert torch.equal(memory_buffer[1, layer, 2, 0], value.squeeze(1)[0])


def _index_key_slots(n_tokens, blocks, block_size, dummy, generator, first_block=0):
    """Distinct (block, position) slots for ``n_tokens`` rows, with about one in five rows (and
    always the last when there are two or more) as padding: dummy block, position 0."""
    slots = torch.randperm((blocks - 1 - first_block) * block_size, generator=generator)
    slots = slots[:n_tokens] + first_block * block_size
    block_idx = (slots // block_size).to(torch.int64)
    local_pos = (slots % block_size).to(torch.int32)
    padding = torch.rand(n_tokens, generator=generator) < 0.2
    padding[-1] = n_tokens > 1
    block_idx[padding] = dummy
    local_pos[padding] = 0
    return block_idx.cuda(), local_pos.cuda(), padding.cuda()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(not HAVE_TRITON, reason="Triton required")
class TestIndexKeyAppendMatchesIndexPut:
    """``triton_append_index_key_cache`` writes exactly what the advanced-indexing assignment
    ``cache[block_idx[:n], local_pos[:n]] = key[:n]`` it replaced writes, byte for byte, over
    the whole cache including the dummy block. Padding rows carry zero keys, as the indexer's
    RoPE leaves them, so their duplicate dummy-block writes agree in any order."""

    @staticmethod
    def _check(key, n_tokens, blocks, block_size, generator, first_block=0):
        from megatron.core.inference.contexts.fused_kv_append_kernel import (
            triton_append_index_key_cache,
        )

        dummy = blocks - 1
        block_idx, local_pos, padding = _index_key_slots(
            n_tokens, blocks, block_size, dummy, generator, first_block
        )
        key[:n_tokens][padding] = 0
        cache = torch.empty(blocks, block_size, key.shape[-1], device="cuda", dtype=key.dtype)
        cache.normal_()
        expected = cache.clone()
        expected[block_idx, local_pos] = key[:n_tokens]
        triton_append_index_key_cache(key, cache, block_idx, local_pos, n_tokens)
        assert torch.equal(cache.view(torch.uint8), expected.view(torch.uint8))

    @pytest.mark.parametrize("n_tokens", [1, 2, 3, 63, 64, 65, 192, 257, 512])
    @pytest.mark.parametrize(
        "dtype,head_dim", [(torch.bfloat16, 128), (torch.float32, 128), (torch.bfloat16, 96)]
    )
    def test_matches_index_put(self, n_tokens, dtype, head_dim):
        generator = torch.Generator().manual_seed(n_tokens)
        key = torch.randn(n_tokens, head_dim, device="cuda").to(dtype)
        self._check(key, n_tokens, blocks=64, block_size=64, generator=generator)

    @pytest.mark.parametrize("layout", ["column_slice", "row_stride_2", "extra_rows"])
    def test_strided_and_longer_keys(self, layout):
        """Keys strided along dim 0, and keys with more rows than ``n_tokens``."""
        n_tokens, head_dim = 100, 128
        generator = torch.Generator().manual_seed(7)
        if layout == "column_slice":
            wide = torch.randn(n_tokens, 3 * head_dim, device="cuda").bfloat16()
            key = wide[:, head_dim:-head_dim]
        elif layout == "row_stride_2":
            key = torch.randn(2 * n_tokens, head_dim, device="cuda").bfloat16()[::2]
        else:
            key = torch.randn(n_tokens + 13, head_dim, device="cuda").bfloat16()
        assert layout == "extra_rows" or not key.is_contiguous()
        self._check(key, n_tokens, blocks=64, block_size=64, generator=generator)

    @pytest.mark.internal
    @pytest.mark.skipif(
        not torch.cuda.is_available() or _gpu_memory_gb() < 10.0,
        reason="Needs >= 10 GiB free GPU memory to allocate the overflow-sized cache",
    )
    def test_large_block_offset(self):
        """Blocks whose element offset exceeds 2^31 (block * 64 * 128 >= 2^31 from block 2^18)."""
        blocks = 2**18 + 64
        generator = torch.Generator().manual_seed(3)
        key = torch.randn(64, 128, device="cuda").bfloat16()
        self._check(key, 64, blocks, 64, generator, first_block=2**18)

    def test_cuda_graph_replay_follows_updated_slots(self):
        """A captured append replays with the slots and keys refilled in place."""
        from megatron.core.inference.contexts.fused_kv_append_kernel import (
            triton_append_index_key_cache,
        )

        n_tokens, blocks, block_size, head_dim = 48, 64, 64, 128
        generator = torch.Generator().manual_seed(11)
        block_idx = torch.zeros(n_tokens, dtype=torch.int64, device="cuda")
        local_pos = torch.zeros(n_tokens, dtype=torch.int32, device="cuda")
        key = torch.zeros(n_tokens, head_dim, dtype=torch.bfloat16, device="cuda")
        cache = torch.zeros(blocks, block_size, head_dim, dtype=torch.bfloat16, device="cuda")
        with torch.inference_mode():
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                triton_append_index_key_cache(key, cache, block_idx, local_pos, n_tokens)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                triton_append_index_key_cache(key, cache, block_idx, local_pos, n_tokens)
            for _ in range(3):
                slots, positions, padding = _index_key_slots(
                    n_tokens, blocks, block_size, blocks - 1, generator
                )
                block_idx.copy_(slots)
                local_pos.copy_(positions)
                key.copy_(torch.randn(n_tokens, head_dim, generator=generator).bfloat16())
                key[padding] = 0
                expected = cache.clone()
                expected[block_idx, local_pos] = key
                graph.replay()
                assert torch.equal(cache.view(torch.uint8), expected.view(torch.uint8))
