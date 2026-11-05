"""Fused activation/router kernel opt-in contract (act_kernel="triton").

Covers the dispatch and loud-raise contract around ``triton_fused_swiglu``
and ``triton_fused_softmax_topk``:

- the model helpers dispatch on ``act_kernel`` ("torch" eager decomposition
  bitwise-equal to the standalone reference, "triton" routes to the kernel
  wrapper, unknown values raise),
- the wrappers raise loudly instead of silently falling back (device,
  dtype, shape, contiguity, width, and k rules),
- on CUDA: numeric parity against the eager reference — swiglu is
  tolerance-class (the kernel rounds once where the eager chain rounds
  twice); the router's indices match torch.topk's selection (mapped by
  index, since the unsorted topk order is implementation-defined) and the
  renormalized weights are tolerance-equal, including the projection-pair
  strided gate/up views and the exact-tie lowest-index rule.

The CUDA-graph capture behavior is probed by scripts/probe_fused_ops.py.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from synapse.axon.codegen2_torch.fused_act_kernels import (  # noqa: E402
    eager_fused_softmax_topk_reference,
    eager_fused_swiglu_reference,
    triton_fused_softmax_topk,
    triton_fused_swiglu,
)

CUDA = torch.cuda.is_available()


class _StubModel:
    """Just enough attribute surface for the unbound helper call."""

    act_kernel = "torch"

    def _align_pair(self, left, right, *, prefer="right"):
        # The swiglu/router helpers align their operand pair through the
        # same classmethod the emitted template carries; delegate to the
        # real implementation instead of restating it.
        from synapse.axon.codegen2_torch.core import Codegen2GraphModel

        return Codegen2GraphModel._align_pair(left, right, prefer=prefer)


def _call_swiglu_helper(model, gate, up):
    from synapse.axon.codegen2_torch.core import Codegen2GraphModel

    return Codegen2GraphModel._fused_swiglu(model, gate, up)


def _call_router_helper(model, logits, k):
    from synapse.axon.codegen2_torch.core import Codegen2GraphModel

    return Codegen2GraphModel._fused_softmax_topk(model, logits, k)


# ---------------------------------------------------------------------------
# _fused_swiglu (stage 3)
# ---------------------------------------------------------------------------


def test_swiglu_torch_default_matches_reference_bitwise() -> None:
    g = torch.Generator().manual_seed(5)
    gate = torch.randn(2, 3, 16, generator=g)
    up = torch.randn(2, 3, 16, generator=g)
    out = _call_swiglu_helper(_StubModel(), gate, up)
    assert torch.equal(out, eager_fused_swiglu_reference(gate, up))
    assert out.dtype == gate.dtype


def test_swiglu_helper_rejects_unknown_kernel() -> None:
    stub = _StubModel()
    stub.act_kernel = "metal"
    with pytest.raises(ValueError, match="unknown act_kernel"):
        _call_swiglu_helper(stub, torch.randn(2, 4), torch.randn(2, 4))


def test_swiglu_wrapper_requires_cuda() -> None:
    if not torch.cuda.is_available():
        x = torch.randn(2, 4)
        with pytest.raises(ValueError, match="requires cuda"):
            triton_fused_swiglu(x, x.clone())
        return
    pytest.skip("cuda present: the device rule is covered by the gpu cases")


@pytest.mark.skipif(not CUDA, reason="triton fused-act kernel requires cuda")
class TestTritonSwigluOnGpu:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
    @pytest.mark.parametrize("shape", [(5, 64), (2, 3, 16), (7, 3072)])
    def test_parity_against_eager_reference(self, dtype, shape) -> None:
        g = torch.Generator(device="cpu").manual_seed(9)
        gate = torch.randn(*shape, generator=g).to(dtype).cuda()
        up = torch.randn(*shape, generator=g).to(dtype).cuda()
        out = triton_fused_swiglu(gate, up)
        ref = eager_fused_swiglu_reference(gate, up)
        assert out.dtype == dtype
        if dtype == torch.float16:
            assert (out - ref).abs().max().item() <= 0.02
        else:
            scale = ref.abs().max().item() + 1.0
            assert (out - ref).abs().max().item() / scale <= 1e-5

    def test_parity_on_projection_pair_views(self) -> None:
        # the gate/up activations of a packed projection pair: one (B, S, 2F)
        # tensor sliced into two last-dim halves — non-contiguous rows with a
        # doubled row stride, the shape the fused sites actually run on when
        # a gate/up pair intrinsic is enabled
        g = torch.Generator(device="cpu").manual_seed(11)
        packed = torch.randn(3, 5, 96, generator=g).to(torch.float16).cuda()
        gate, up = packed[..., :48], packed[..., 48:]
        out = triton_fused_swiglu(gate, up)
        ref = eager_fused_swiglu_reference(gate, up)
        assert (out - ref).abs().max().item() <= 0.02

    def test_helper_dispatch_routes_to_kernel(self) -> None:
        g = torch.Generator(device="cpu").manual_seed(13)
        gate = torch.randn(3, 32, generator=g).to(torch.float16).cuda()
        up = torch.randn(3, 32, generator=g).to(torch.float16).cuda()
        stub = _StubModel()
        stub.act_kernel = "triton"
        out = _call_swiglu_helper(stub, gate, up)
        assert torch.equal(out, triton_fused_swiglu(gate, up))

    def test_loud_raises_on_bad_inputs(self) -> None:
        gate = torch.randn(4, 16, device="cuda", dtype=torch.float16)
        with pytest.raises(ValueError, match="same dtype"):
            triton_fused_swiglu(
                gate, torch.randn(4, 16, device="cuda", dtype=torch.float32)
            )
        with pytest.raises(ValueError, match="exact shape"):
            triton_fused_swiglu(gate, torch.randn(2, 16, device="cuda", dtype=torch.float16))
        strided = torch.randn(4, 32, device="cuda", dtype=torch.float16)[..., ::2]
        with pytest.raises(ValueError, match="last dimension"):
            triton_fused_swiglu(strided, strided.clone())
        with pytest.raises(ValueError, match="leading dimensions"):
            permuted = torch.randn(3, 16, 5, device="cuda", dtype=torch.float16).permute(1, 0, 2)
            triton_fused_swiglu(permuted, permuted.clone())
        with pytest.raises(ValueError, match=r"\[1, 16384\]"):
            triton_fused_swiglu(
                torch.randn(1, 16385, device="cuda", dtype=torch.float16),
                torch.randn(1, 16385, device="cuda", dtype=torch.float16),
            )
        with pytest.raises(ValueError, match="float16/float32"):
            triton_fused_swiglu(gate.to(torch.bfloat16), gate.to(torch.bfloat16))


# ---------------------------------------------------------------------------
# _fused_softmax_topk (stage 3)
# ---------------------------------------------------------------------------


def test_router_torch_default_matches_reference_bitwise() -> None:
    g = torch.Generator().manual_seed(7)
    logits = torch.randn(2, 3, 8, generator=g)
    weights, indices = _call_router_helper(_StubModel(), logits, 3)
    ref_w, ref_i = eager_fused_softmax_topk_reference(logits, 3)
    assert torch.equal(weights, ref_w)
    assert torch.equal(indices, ref_i)
    assert weights.dtype == torch.float32
    assert indices.dtype == torch.int64


def test_router_helper_rejects_unknown_kernel() -> None:
    stub = _StubModel()
    stub.act_kernel = "metal"
    with pytest.raises(ValueError, match="unknown act_kernel"):
        _call_router_helper(stub, torch.randn(2, 8), 2)


def test_router_wrapper_requires_cuda() -> None:
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="requires cuda"):
            triton_fused_softmax_topk(torch.randn(2, 8), 2)
        return
    pytest.skip("cuda present: the device rule is covered by the gpu cases")


@pytest.mark.skipif(not CUDA, reason="triton fused-act kernel requires cuda")
class TestTritonRouterOnGpu:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
    @pytest.mark.parametrize("shape", [(5, 64), (2, 3, 16), (7, 1024)])
    @pytest.mark.parametrize("k", [1, 4])
    def test_parity_against_eager_reference(self, dtype, shape, k) -> None:
        g = torch.Generator(device="cpu").manual_seed(17)
        logits = torch.randn(*shape, generator=g).to(dtype).cuda()
        weights, indices = triton_fused_softmax_topk(logits, k)
        ref_w, ref_i = eager_fused_softmax_topk_reference(logits, k)
        assert weights.shape == (*logits.shape[:-1], k)
        assert weights.dtype == torch.float32 and indices.dtype == torch.int64
        # torch.topk's unsorted order is implementation-defined; compare the
        # (index -> weight) mapping per row instead of positional order
        flat_w = weights.reshape(-1, k)
        flat_i = indices.reshape(-1, k)
        ref_flat_w = ref_w.reshape(-1, k)
        ref_flat_i = ref_i.reshape(-1, k)
        for row in range(flat_i.shape[0]):
            mapping = dict(zip(ref_flat_i[row].tolist(), ref_flat_w[row].tolist()))
            assert sorted(flat_i[row].tolist()) == sorted(ref_flat_i[row].tolist())
            for index, weight in zip(flat_i[row].tolist(), flat_w[row].tolist()):
                assert abs(weight - mapping[index]) <= 1e-6

    def test_exact_ties_select_the_lowest_index(self) -> None:
        # the kernel's documented tie rule: among equal probs the lowest
        # index is selected first (torch.topk's tie order is unspecified)
        logits = torch.tensor(
            [[1.0, 3.0, 3.0, 2.0], [0.0, 0.0, 5.0, 0.0]],
            device="cuda",
            dtype=torch.float32,
        )
        weights, indices = triton_fused_softmax_topk(logits, 2)
        assert indices[0].tolist() == [1, 2]
        assert indices[1].tolist() == [2, 0]
        # row 0: the tied lanes share the renormalized weight (0.5 each)
        assert abs(weights[0, 0].item() - weights[0, 1].item()) <= 1e-6
        assert abs(weights[0, 0].item() - 0.5) <= 1e-6
        # row 1: the dominant lane keeps prob_5 / (prob_5 + prob_tie)
        probs = torch.softmax(logits[1], dim=-1, dtype=torch.float32)
        expected = (probs[2] / (probs[2] + probs[0])).item()
        assert abs(weights[1, 0].item() - expected) <= 1e-6

    def test_helper_dispatch_routes_to_kernel(self) -> None:
        g = torch.Generator(device="cpu").manual_seed(19)
        logits = torch.randn(3, 32, generator=g).to(torch.float16).cuda()
        stub = _StubModel()
        stub.act_kernel = "triton"
        weights, indices = _call_router_helper(stub, logits, 4)
        ref_w, ref_i = triton_fused_softmax_topk(logits, 4)
        assert torch.equal(weights, ref_w)
        assert torch.equal(indices, ref_i)

    def test_loud_raises_on_bad_inputs(self) -> None:
        logits = torch.randn(4, 16, device="cuda", dtype=torch.float16)
        with pytest.raises(ValueError, match="integer k"):
            triton_fused_softmax_topk(logits, 2.5)
        with pytest.raises(ValueError, match="contiguous logits"):
            triton_fused_softmax_topk(
                torch.randn(4, 32, device="cuda", dtype=torch.float16)[..., ::2], 2
            )
        with pytest.raises(ValueError, match=r"\[1, 4096\]"):
            triton_fused_softmax_topk(
                torch.randn(1, 4097, device="cuda", dtype=torch.float16), 2
            )
        with pytest.raises(ValueError, match="k in"):
            triton_fused_softmax_topk(logits, 0)
        with pytest.raises(ValueError, match="k in"):
            triton_fused_softmax_topk(logits, 17)
        with pytest.raises(ValueError, match="k in"):
            triton_fused_softmax_topk(logits, 20)
        with pytest.raises(ValueError, match="float16/float32"):
            triton_fused_softmax_topk(logits.to(torch.bfloat16), 2)
        with pytest.raises(ValueError, match="1D-4D"):
            triton_fused_softmax_topk(
                torch.randn(2, 2, 2, 2, 16, device="cuda", dtype=torch.float16), 2
            )
