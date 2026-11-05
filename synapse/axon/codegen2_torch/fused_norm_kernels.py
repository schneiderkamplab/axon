"""Opt-in Triton kernel for the neutral ``_fused_add_rmsnorm`` graph op.

The graph layer introduces ``_fused_add_rmsnorm`` from typed structure (see
``graph_ir/optimize.py``); the codegen2-torch target lowers it to the eager
decomposition by default. This module is the explicit kernel opt-in
(``norm_kernel="triton"`` on the fleet engine, bound onto the model the same
way ``kv_kernel`` binds ``PagedAttention.accelerator``): one kernel launch
replaces the per-site add + cast + mean + rsqrt + mul chain, writing BOTH
outputs (the scaled normed value and the rounded sum).

Semantics mirror the eager decomposition operation-for-operation, in torch's
opmath discipline:

- the add is computed in float32 and rounded ONCE to the input dtype (that
  rounded sum is the ``summed`` output and the statistics input),
- the mean-of-squares and rsqrt run in float32,
- the normalized value is cast back to the input dtype BEFORE the weight
  multiply, which itself is one float32-opmath rounding.

The float32 reduction order differs from torch's mean kernel, so results are
tolerance-equal, not bitwise-equal (the probe script quantifies the spread).

Loud raises, no fallbacks: non-cuda devices, mismatched dtypes/shapes,
non-contiguous inputs, and unsupported configurations all raise. The kernel
is capture-safe: no host-device syncs, no data-dependent host control flow,
so the engine's decode CUDA-graph capture can record it.
"""

from __future__ import annotations

import torch

__all__ = ["triton_fused_add_rmsnorm"]

try:  # pragma: no cover - import presence depends on the torch build
    import triton
    import triton.language as tl

    _HAS_TRITON = True
    _TRITON_IMPORT_ERROR: BaseException | None = None
except Exception as _exc:  # pragma: no cover
    _HAS_TRITON = False
    _TRITON_IMPORT_ERROR = _exc
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

# One program covers a whole row with a masked tl.arange extent. Rows wider
# than this would need a loop-based kernel (register pressure), which is not
# implemented: the raise says so instead of silently degrading.
_MAX_SUPPORTED_COLS = 16384

if _HAS_TRITON:

    @triton.jit
    def _fused_add_rmsnorm_kernel(
        x_ptr,
        res_ptr,
        w_ptr,
        normed_ptr,
        summed_ptr,
        n_cols,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        offs = row * n_cols + cols
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        res = tl.load(res_ptr + offs, mask=mask, other=0.0)
        # torch elementwise add on half inputs: float32 opmath, one rounding
        # back to the input dtype. That rounded sum is BOTH the summed output
        # and the statistics input (the eager chain norms the rounded sum).
        summed = (x.to(tl.float32) + res.to(tl.float32)).to(x.dtype)
        summed_f32 = summed.to(tl.float32)
        ms = tl.sum(summed_f32 * summed_f32, axis=0) / n_cols.to(tl.float32)
        rstd = tl.math.rsqrt(ms + eps)
        # cast-then-multiply: round the normalized value to the input dtype
        # BEFORE the weight multiply, then one float32-opmath rounding.
        normed = (summed_f32 * rstd).to(x.dtype)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0)
        out = (w.to(tl.float32) * normed.to(tl.float32)).to(x.dtype)
        tl.store(normed_ptr + offs, out, mask=mask)
        tl.store(summed_ptr + offs, summed, mask=mask)


def triton_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    cast_float: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(normed, summed)`` for residual-add + scaled rmsnorm in one launch.

    Same contract as the eager decomposition on ``Codegen2GraphModel``
    (``_fused_add_rmsnorm``): ``summed = x + residual`` rounded in the input
    dtype, rmsnorm statistics in float32, the normalized value cast back to
    the input dtype before the weight multiply. Supported dtypes: float16 and
    float32 (bfloat16 should keep ``norm_kernel="torch"``).
    ``cast_float=False`` is not implemented here — the eager path covers it;
    opting into this kernel with it configured raises loudly instead of
    silently switching numerics.
    """
    if not _HAS_TRITON:
        raise RuntimeError(
            "norm_kernel=triton needs the triton package (bundled with CUDA "
            f"torch builds); import failed: {_TRITON_IMPORT_ERROR}"
        )
    if cast_float is not True:
        raise ValueError(
            "triton_fused_add_rmsnorm supports cast_float=True only; got "
            f"{cast_float!r} (use norm_kernel=torch for the eager path)"
        )
    if x.device.type != "cuda":
        raise ValueError(
            "triton_fused_add_rmsnorm requires cuda tensors; got x on "
            f"{x.device.type} (norm_kernel=triton is cuda-only)"
        )
    dtype = x.dtype
    if dtype not in (torch.float16, torch.float32):
        raise ValueError(
            "triton_fused_add_rmsnorm supports float16/float32; got "
            f"{dtype} (use norm_kernel=torch for other dtypes)"
        )
    if residual.dtype != dtype or weight.dtype != dtype:
        raise ValueError(
            "triton_fused_add_rmsnorm expects x, residual, and weight in the "
            f"same dtype {dtype}; got {residual.dtype}/{weight.dtype}"
        )
    if residual.shape != x.shape:
        raise ValueError(
            "triton_fused_add_rmsnorm expects residual with x's exact shape; "
            f"got {tuple(residual.shape)} vs {tuple(x.shape)} (the eager path "
            "broadcasts; the fused sites are same-shape)"
        )
    if weight.dim() != 1 or weight.shape[0] != x.shape[-1]:
        raise ValueError(
            "triton_fused_add_rmsnorm expects a 1D weight matching the last "
            f"dimension ({x.shape[-1]}); got shape {tuple(weight.shape)}"
        )
    for name, tensor in (("x", x), ("residual", residual), ("weight", weight)):
        if not tensor.is_contiguous():
            raise ValueError(f"triton_fused_add_rmsnorm requires contiguous {name}")
    n_cols = x.shape[-1]
    if not 1 <= n_cols <= _MAX_SUPPORTED_COLS:
        raise ValueError(
            "triton_fused_add_rmsnorm supports last dimensions in "
            f"[1, {_MAX_SUPPORTED_COLS}]; got {n_cols} (a loop-based kernel "
            "would be needed; use norm_kernel=torch)"
        )
    rows = x.numel() // n_cols
    normed = torch.empty_like(x)
    summed = torch.empty_like(x)
    block_n = triton.next_power_of_2(n_cols)
    grid = (rows,)
    _fused_add_rmsnorm_kernel[grid](
        x,
        residual,
        weight,
        normed,
        summed,
        n_cols,
        float(eps),
        BLOCK_N=block_n,
        num_warps=8 if block_n > 2048 else 4,
        num_stages=1,
    )
    return normed, summed


def eager_fused_add_rmsnorm_reference(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    cast_float: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The eager decomposition, for probes and tests (torch ops only)."""
    summed = x + residual
    if cast_float:
        summed_float = summed.float()
        normed = summed_float * torch.rsqrt(
            torch.mean(summed_float * summed_float, dim=-1, keepdim=True) + eps
        )
        normed = normed.to(dtype=summed.dtype)
    else:
        normed = summed * torch.rsqrt(torch.mean(summed * summed, dim=-1, keepdim=True) + eps)
    return (weight * normed, summed)
