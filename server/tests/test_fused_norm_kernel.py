"""Fused-norm kernel opt-in contract (norm_kernel="triton").

Covers the dispatch and loud-raise contract around
``triton_fused_add_rmsnorm``:

- the model helper dispatches on ``fused_norm_kernel`` ("torch" eager
  decomposition bitwise-equal to the standalone reference, "triton" routes
  to the kernel wrapper, unknown values raise),
- the wrapper raises loudly instead of silently falling back (cast_float,
  device, dtype, shape, contiguity, and width rules),
- on CUDA: numeric parity against the eager reference (tolerance for the
  float32 reduction order; the rounded ``summed`` output is exactly equal),
  including the non-power-of-two width path.

The CUDA-graph capture behavior is probed by scripts/probe_fused_norm_kernel.py.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from synapse.axon.codegen2_torch.fused_norm_kernels import (  # noqa: E402
    eager_fused_add_rmsnorm_reference,
    triton_fused_add_rmsnorm,
)

CUDA = torch.cuda.is_available()


class _StubModel:
    """Just enough attribute surface for the unbound helper call."""

    fused_norm_kernel = "torch"


def _call_helper(model, x, residual, weight, eps=None, cast_float=None):
    from synapse.axon.codegen2_torch.core import Codegen2GraphModel

    return Codegen2GraphModel._fused_add_rmsnorm(model, x, residual, weight, eps, cast_float)


def test_torch_default_matches_reference_bitwise() -> None:
    g = torch.Generator().manual_seed(5)
    x = torch.randn(2, 3, 16, generator=g)
    residual = torch.randn(2, 3, 16, generator=g)
    weight = torch.randn(16, generator=g)
    normed, summed = _call_helper(_StubModel(), x, residual, weight)
    ref_normed, ref_summed = eager_fused_add_rmsnorm_reference(x, residual, weight)
    assert torch.equal(normed, ref_normed)
    assert torch.equal(summed, ref_summed)


def test_helper_rejects_unknown_kernel() -> None:
    stub = _StubModel()
    stub.fused_norm_kernel = "metal"
    with pytest.raises(ValueError, match="unknown fused_norm_kernel"):
        _call_helper(stub, torch.randn(2, 4), torch.randn(2, 4), torch.randn(4))


def test_wrapper_rejects_cast_float_false() -> None:
    with pytest.raises(ValueError, match="cast_float=True only"):
        triton_fused_add_rmsnorm(
            torch.randn(2, 4), torch.randn(2, 4), torch.randn(4), cast_float=False
        )


def test_wrapper_requires_cuda() -> None:
    if not torch.cuda.is_available():
        x = torch.randn(2, 4)
        with pytest.raises(ValueError, match="requires cuda"):
            triton_fused_add_rmsnorm(x, x.clone(), torch.randn(4))
        return
    pytest.skip("cuda present: the device rule is covered by the gpu cases")


@pytest.mark.skipif(not CUDA, reason="triton fused-norm kernel requires cuda")
class TestTritonKernelOnGpu:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
    @pytest.mark.parametrize("shape", [(5, 64), (2, 3, 16), (7, 1024)])
    def test_parity_against_eager_reference(self, dtype, shape) -> None:
        g = torch.Generator(device="cpu").manual_seed(9)
        x = torch.randn(*shape, generator=g).to(dtype).cuda()
        residual = torch.randn(*shape, generator=g).to(dtype).cuda()
        weight = torch.randn(shape[-1], generator=g).to(dtype).cuda()
        normed, summed = triton_fused_add_rmsnorm(x, residual, weight, eps=1e-6)
        ref_normed, ref_summed = eager_fused_add_rmsnorm_reference(x, residual, weight)
        # the add is elementwise and mirrored bit-exactly
        assert torch.equal(summed, ref_summed)
        if dtype == torch.float16:
            assert (normed - ref_normed).abs().max().item() <= 0.02
        else:
            scale = ref_normed.abs().max().item() + 1.0
            assert (normed - ref_normed).abs().max().item() / scale <= 1e-5

    def test_non_power_of_two_width(self) -> None:
        g = torch.Generator(device="cpu").manual_seed(11)
        x = torch.randn(4, 1000, generator=g).to(torch.float16).cuda()
        residual = torch.randn(4, 1000, generator=g).to(torch.float16).cuda()
        weight = torch.randn(1000, generator=g).to(torch.float16).cuda()
        normed, summed = triton_fused_add_rmsnorm(x, residual, weight)
        ref_normed, ref_summed = eager_fused_add_rmsnorm_reference(x, residual, weight)
        assert torch.equal(summed, ref_summed)
        assert (normed - ref_normed).abs().max().item() <= 0.02

    def test_helper_dispatch_routes_to_kernel(self) -> None:
        g = torch.Generator(device="cpu").manual_seed(13)
        x = torch.randn(3, 32, generator=g).to(torch.float16).cuda()
        residual = torch.randn(3, 32, generator=g).to(torch.float16).cuda()
        weight = torch.randn(32, generator=g).to(torch.float16).cuda()
        stub = _StubModel()
        stub.fused_norm_kernel = "triton"
        normed, summed = _call_helper(stub, x, residual, weight)
        ref_normed, ref_summed = triton_fused_add_rmsnorm(x, residual, weight)
        assert torch.equal(normed, ref_normed)
        assert torch.equal(summed, ref_summed)

    def test_loud_raises_on_bad_inputs(self) -> None:
        x = torch.randn(4, 16, device="cuda", dtype=torch.float16)
        weight = torch.randn(16, device="cuda", dtype=torch.float16)
        with pytest.raises(ValueError, match="same dtype"):
            triton_fused_add_rmsnorm(
                x, torch.randn(4, 16, device="cuda", dtype=torch.float32), weight
            )
        with pytest.raises(ValueError, match="exact shape"):
            triton_fused_add_rmsnorm(x, torch.randn(2, 16, device="cuda", dtype=torch.float16), weight)
        with pytest.raises(ValueError, match="1D weight"):
            triton_fused_add_rmsnorm(x, x.clone(), torch.randn(1, 16, device="cuda", dtype=torch.float16))
        strided = torch.randn(4, 32, device="cuda", dtype=torch.float16)[:, ::2]
        with pytest.raises(ValueError, match="contiguous"):
            triton_fused_add_rmsnorm(strided, strided.clone(), torch.randn(16, device="cuda", dtype=torch.float16))
        with pytest.raises(ValueError, match=r"\[1, 16384\]"):
            triton_fused_add_rmsnorm(
                torch.randn(1, 16385, device="cuda", dtype=torch.float16),
                torch.randn(1, 16385, device="cuda", dtype=torch.float16),
                torch.randn(16385, device="cuda", dtype=torch.float16),
            )
        with pytest.raises(ValueError, match="float16/float32"):
            triton_fused_add_rmsnorm(
                x.to(torch.bfloat16), x.to(torch.bfloat16), weight.to(torch.bfloat16)
            )
