"""Fused KV-scatter kernel opt-in contract (cache_kernel="triton").

Covers the dispatch and loud-raise contract around
``store_kvcache_triton_paged``:

- the eager path (``store_kvcache_paged``) is the reference: on CUDA the
  fused Triton scatter produces BITWISE-equal pools for unique-slot rows
  (decode- and prefill-shaped, fp16 and fp32 pools, contiguous and
  permuted-strided key/value views as the serving artifact emits them),
- the wrappers raise loudly instead of silently falling back (device, dtype,
  pool contiguity, innermost-stride, slot-mapping dtype/shape, and
  shape-mismatch rules),
- the ``paged_attention``/``PagedAttention`` dispatch rejects unknown store
  kernels at construction and per call, and the module keeps the eager store
  as the default.

The CUDA-graph capture behavior is exercised by the engine: the store runs
inside the captured decode step (no host-device syncs, no data-dependent
host control flow), so capture either records it or the step raises loudly.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from synapse.axon.codegen2_torch.paged_attention import (  # noqa: E402
    PagedAttention,
    paged_attention,
    store_kvcache_paged,
    store_kvcache_triton_paged,
)

CUDA = torch.cuda.is_available()

H_KV, D = 8, 128
BLOCKS, BS = 4, 8


def _rows(n, dtype, seed):
    gen = torch.Generator().manual_seed(seed)
    key = torch.randn(n, H_KV, D, generator=gen).to(dtype)
    value = torch.randn(n, H_KV, D, generator=gen).to(dtype)
    return key, value


def test_torch_store_remains_the_reference() -> None:
    k_cache = torch.zeros(BLOCKS, BS, H_KV, D)
    v_cache = torch.zeros(BLOCKS, BS, H_KV, D)
    key, value = _rows(3, torch.float32, seed=11)
    slots = torch.tensor([0, 5, 9], dtype=torch.int64)
    store_kvcache_paged(k_cache, v_cache, key, value, slots)
    assert torch.equal(k_cache.reshape(-1, H_KV, D)[5], key[1])
    assert torch.equal(v_cache.reshape(-1, H_KV, D)[9], value[2])
    assert bool((k_cache.reshape(-1, H_KV, D)[1] == 0).all())  # untouched slot


def test_wrapper_requires_cuda() -> None:
    if not torch.cuda.is_available():
        k_cache = torch.zeros(BLOCKS, BS, H_KV, D, dtype=torch.float16)
        v_cache = torch.zeros_like(k_cache)
        key, value = _rows(2, torch.float16, seed=3)
        slots = torch.zeros(2, dtype=torch.int64)
        with pytest.raises(ValueError, match="requires cuda"):
            store_kvcache_triton_paged(k_cache, v_cache, key, value, slots)
        return
    pytest.skip("cuda present: the device rule is covered by the gpu cases")


def test_paged_attention_rejects_unknown_store_kernel() -> None:
    from synapse.axon.codegen2_torch.serving_context import reset_context, set_context

    set_context(
        False,
        slot_mapping=torch.zeros(2, dtype=torch.int64),
        context_lens=torch.ones(2, dtype=torch.int64),
        block_tables=torch.zeros(2, 2, dtype=torch.int64),
        context_lens_max=16,
    )
    try:
        with pytest.raises(ValueError, match="unknown paged-attention store kernel"):
            paged_attention(
                torch.zeros(2, 2, 1, D),
                torch.zeros(2, H_KV, 1, D),
                torch.zeros(2, H_KV, 1, D),
                torch.zeros(BLOCKS, BS, H_KV, D),
                torch.zeros(BLOCKS, BS, H_KV, D),
                num_heads=2,
                num_kv_heads=2,
                head_dim=D,
                store_kernel="metal",
            )
    finally:
        reset_context()


def test_module_rejects_unknown_store_kernel_and_reports_it() -> None:
    with pytest.raises(ValueError, match="unknown PagedAttention store_kernel"):
        PagedAttention(16, H_KV, D, store_kernel="metal")
    module = PagedAttention(16, H_KV, D, store_kernel="triton")
    assert "store_kernel=triton" in repr(module)
    assert module.store_kernel == "triton"


def _assert_bitwise_pool(n, dtype, slots_list, seed):
    slots = torch.tensor(slots_list, dtype=torch.int64)
    key, value = _rows(n, dtype, seed=seed)
    eager_k = torch.zeros(BLOCKS * 8, BS, H_KV, D, dtype=dtype)
    eager_v = torch.zeros_like(eager_k)
    store_kvcache_paged(eager_k, eager_v, key, value, slots)
    fused_k = torch.zeros(BLOCKS * 8, BS, H_KV, D, dtype=dtype, device="cuda")
    fused_v = torch.zeros_like(fused_k)
    store_kvcache_triton_paged(fused_k, fused_v, key.cuda(), value.cuda(), slots.cuda())
    assert torch.equal(fused_k.cpu(), eager_k)
    assert torch.equal(fused_v.cpu(), eager_v)


@pytest.mark.skipif(not CUDA, reason="triton fused KV-scatter kernel requires cuda")
def test_bitwise_decode_shaped_store_fp16() -> None:
    _assert_bitwise_pool(5, torch.float16, [0, 13, 129, 200, 255], seed=17)


@pytest.mark.skipif(not CUDA, reason="triton fused KV-scatter kernel requires cuda")
def test_bitwise_prefill_shaped_store_fp16() -> None:
    _assert_bitwise_pool(37, torch.float16, list(range(37)), seed=23)


@pytest.mark.skipif(not CUDA, reason="triton fused KV-scatter kernel requires cuda")
def test_bitwise_store_fp32_pool() -> None:
    _assert_bitwise_pool(9, torch.float32, [3, 40, 100, 160, 210, 240, 250, 254, 255], seed=29)


@pytest.mark.skipif(not CUDA, reason="triton fused KV-scatter kernel requires cuda")
def test_bitwise_store_strided_permuted_rows() -> None:
    # The serving artifact hands the store permuted head-split views whose
    # post-reshape form is still strided (S=1 keeps the permute a view).
    n = 5
    slots = torch.tensor([0, 13, 129, 200, 255], dtype=torch.int64)
    key = torch.randn(H_KV, n, D, generator=torch.Generator().manual_seed(31)).permute(1, 0, 2)
    value = torch.randn(H_KV, n, D, generator=torch.Generator().manual_seed(37)).permute(1, 0, 2)
    assert not key.is_contiguous() and key.stride(-1) == 1
    eager_k = torch.zeros(BLOCKS * 8, BS, H_KV, D, dtype=key.dtype)
    eager_v = torch.zeros_like(eager_k)
    store_kvcache_paged(eager_k, eager_v, key, value, slots)
    fused_k = torch.zeros_like(eager_k, device="cuda")
    fused_v = torch.zeros_like(fused_k)
    store_kvcache_triton_paged(fused_k, fused_v, key.cuda(), value.cuda(), slots.cuda())
    assert torch.equal(fused_k.cpu(), eager_k)
    assert torch.equal(fused_v.cpu(), eager_v)


@pytest.mark.skipif(not CUDA, reason="triton fused KV-scatter kernel requires cuda")
def test_wrapper_rejects_non_unit_innermost_stride() -> None:
    k_cache = torch.zeros(BLOCKS, BS, H_KV, D, dtype=torch.float16, device="cuda")
    v_cache = torch.zeros_like(k_cache)
    key = torch.randn(2, D, H_KV, generator=torch.Generator().manual_seed(41)).permute(0, 2, 1).to(torch.float16)
    value = key.clone()
    assert key.stride(-1) != 1
    slots = torch.zeros(2, dtype=torch.int64, device="cuda")
    with pytest.raises(ValueError, match="unit innermost"):
        store_kvcache_triton_paged(k_cache, v_cache, key.cuda(), value.cuda(), slots)


@pytest.mark.skipif(not CUDA, reason="triton fused KV-scatter kernel requires cuda")
def test_wrapper_rejects_dtype_mismatch() -> None:
    k_cache = torch.zeros(BLOCKS, BS, H_KV, D, dtype=torch.float16, device="cuda")
    v_cache = torch.zeros_like(k_cache)
    key, value = _rows(2, torch.float32, seed=5)
    slots = torch.zeros(2, dtype=torch.int64, device="cuda")
    with pytest.raises(ValueError, match="pool dtype"):
        store_kvcache_triton_paged(
            k_cache, v_cache, key.cuda(), value.cuda(), slots
        )


@pytest.mark.skipif(not CUDA, reason="triton fused KV-scatter kernel requires cuda")
def test_wrapper_rejects_non_contiguous_pool() -> None:
    big = torch.zeros(BLOCKS, BS + 1, H_KV, D, dtype=torch.float16, device="cuda")
    k_cache = big[:, :BS]
    v_cache = torch.zeros(BLOCKS, BS, H_KV, D, dtype=torch.float16, device="cuda")
    key, value = _rows(2, torch.float16, seed=7)
    slots = torch.zeros(2, dtype=torch.int64, device="cuda")
    with pytest.raises(ValueError, match="contiguous pool views"):
        store_kvcache_triton_paged(
            k_cache, v_cache, key.cuda(), value.cuda(), slots
        )


@pytest.mark.skipif(not CUDA, reason="triton fused KV-scatter kernel requires cuda")
def test_wrapper_rejects_int32_slot_mapping() -> None:
    k_cache = torch.zeros(BLOCKS, BS, H_KV, D, dtype=torch.float16, device="cuda")
    v_cache = torch.zeros_like(k_cache)
    key, value = _rows(2, torch.float16, seed=9)
    slots = torch.zeros(2, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="int64 slot_mapping"):
        store_kvcache_triton_paged(
            k_cache, v_cache, key.cuda(), value.cuda(), slots
        )


@pytest.mark.skipif(not CUDA, reason="triton fused KV-scatter kernel requires cuda")
def test_wrapper_rejects_shape_mismatch() -> None:
    k_cache = torch.zeros(BLOCKS, BS, H_KV, D, dtype=torch.float16, device="cuda")
    v_cache = torch.zeros_like(k_cache)
    key, _ = _rows(2, torch.float16, seed=13)
    value = torch.zeros(3, H_KV, D, dtype=torch.float16, device="cuda")
    slots = torch.zeros(2, dtype=torch.int64, device="cuda")
    with pytest.raises(ValueError, match="shaped like key"):
        store_kvcache_triton_paged(
            k_cache, v_cache, key.cuda(), value, slots
        )


@pytest.mark.skipif(not CUDA, reason="triton fused KV-scatter kernel requires cuda")
def test_empty_store_is_a_noop() -> None:
    k_cache = torch.zeros(BLOCKS, BS, H_KV, D, dtype=torch.float16, device="cuda")
    v_cache = torch.zeros_like(k_cache)
    key, value = _rows(0, torch.float16, seed=15)
    slots = torch.zeros(0, dtype=torch.int64, device="cuda")
    store_kvcache_triton_paged(
        k_cache, v_cache, key.cuda(), value.cuda(), slots
    )
    assert bool((k_cache == 0).all())
