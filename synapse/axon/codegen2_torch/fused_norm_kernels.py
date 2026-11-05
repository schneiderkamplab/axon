"""Opt-in Triton kernels for the neutral fused graph ops.

The graph layer introduces ``_fused_add_rmsnorm`` and
``_fused_qk_norm_rope`` from typed structure (see ``graph_ir/optimize.py``);
the codegen2-torch target lowers both to the eager decompositions by
default. This module is the explicit kernel opt-in
(``norm_kernel="triton"`` on the fleet engine, bound onto the model the same
way ``kv_kernel`` binds ``PagedAttention.accelerator``): for
``_fused_add_rmsnorm`` one kernel launch replaces the per-site add + cast +
mean + rsqrt + mul chain, writing BOTH outputs (the scaled normed value and
the rounded sum); for ``_fused_qk_norm_rope`` two launches of one shared
kernel (one for q, one for k — no runtime pointer branching) replace the
per-site norm + rotate-half rope chain.

Semantics mirror the eager decompositions operation-for-operation, in
torch's opmath discipline:

- the add is computed in float32 and rounded ONCE to the input dtype (that
  rounded sum is the ``summed`` output and the statistics input),
- the mean-of-squares and rsqrt run in float32,
- the normalized value is cast back to the input dtype BEFORE the weight
  multiply, which itself is one float32-opmath rounding,
- the qk-norm rope applies the builtin's rotate-half form in float32; the
  float32 sin/cos operands promote the outputs to float32 exactly as the
  decomposition does.

The float32 reduction order differs from torch's mean kernel, and the rope
arithmetic may fma-contract, so results are tolerance-equal, not
bitwise-equal (the probe script quantifies the spread).

Loud raises, no fallbacks: non-cuda devices, mismatched dtypes/shapes,
non-contiguous inputs, and unsupported configurations all raise. The
kernels are capture-safe: no host-device syncs, no data-dependent host
control flow, so the engine's decode CUDA-graph capture can record them.
"""

from __future__ import annotations

import torch

__all__ = ["triton_fused_add_rmsnorm", "triton_fused_qk_norm_rope"]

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


# One program covers half a row (the rotate-half split halves the working
# set: cols [0, D/2) and cols [D/2, D) load together). Head dims wider than
# this would need a loop-based kernel (register pressure), which is not
# implemented: the raise says so instead of silently degrading.
_MAX_SUPPORTED_HALF_COLS = 16384

if _HAS_TRITON:

    @triton.jit
    def _fused_qk_norm_rope_kernel(
        x_ptr,
        w_ptr,
        sin_ptr,
        cos_ptr,
        out_ptr,
        half,
        n_cols,
        eps,
        x_stride_b,
        x_stride_h,
        x_stride_s,
        factor_stride_b,
        factor_stride_s,
        out_stride_b,
        out_stride_h,
        out_stride_s,
        BLOCK_D2: tl.constexpr,
    ):
        """One program = one (batch, head, position) row of D columns.

        Shared by the q launch and the k launch (each passes its own
        pointers/strides — no runtime pointer branching inside the kernel).
        ``x`` is the post-permute ``(B, H, S, D)`` strided view (last-dim
        stride must be 1, so the column loads are coalesced); ``sin``/``cos``
        are the ``(B, 1, S, D)`` float32 factor views, broadcast over heads.
        """
        b = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        s = tl.program_id(2).to(tl.int64)
        cols2 = tl.arange(0, BLOCK_D2)
        mask = cols2 < half
        xbase = x_ptr + b * x_stride_b + h * x_stride_h + s * x_stride_s
        x1 = tl.load(xbase + cols2, mask=mask, other=0.0)
        x2 = tl.load(xbase + half + cols2, mask=mask, other=0.0)
        # float32 statistics over the whole row, exactly the eager chain's
        # ``x.float()`` -> mean-of-squares -> rsqrt discipline (the reduction
        # order differs from torch's mean kernel: tolerance-class).
        xf1 = x1.to(tl.float32)
        xf2 = x2.to(tl.float32)
        ms = (tl.sum(xf1 * xf1, axis=0) + tl.sum(xf2 * xf2, axis=0)) / n_cols.to(tl.float32)
        rstd = tl.math.rsqrt(ms + eps)
        w1 = tl.load(w_ptr + cols2, mask=mask, other=0.0)
        w2 = tl.load(w_ptr + half + cols2, mask=mask, other=0.0)
        # cast-then-multiply: round the normalized value to the input dtype
        # BEFORE the weight multiply (mirrors ``(....).to(dtype) * w``), then
        # promote back to float32 for the rope arithmetic.
        n1 = (xf1 * rstd).to(x1.dtype) * w1
        n2 = (xf2 * rstd).to(x1.dtype) * w2
        nf1 = n1.to(tl.float32)
        nf2 = n2.to(tl.float32)
        sbase = sin_ptr + b * factor_stride_b + s * factor_stride_s
        cbase = cos_ptr + b * factor_stride_b + s * factor_stride_s
        c1 = tl.load(cbase + cols2, mask=mask, other=0.0)
        c2 = tl.load(cbase + half + cols2, mask=mask, other=0.0)
        s1 = tl.load(sbase + cols2, mask=mask, other=0.0)
        s2 = tl.load(sbase + half + cols2, mask=mask, other=0.0)
        # rotate-half rope: rotated = cat(-x[..., half:], x[..., :half]) and
        # out = (x * cos) + (rotated * sin), all in float32 (the float32
        # sin/cos operands promote the eager chain's outputs too).
        obase = out_ptr + b * out_stride_b + h * out_stride_h + s * out_stride_s
        tl.store(obase + cols2, (nf1 * c1 - nf2 * s1).to(out_ptr.dtype.element_ty), mask=mask)
        tl.store(obase + half + cols2, (nf2 * c2 + nf1 * s2).to(out_ptr.dtype.element_ty), mask=mask)


def triton_fused_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    sin: torch.Tensor,
    cos: torch.Tensor,
    eps: float = 1e-6,
    cast_float: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(rotated_q, rotated_k)`` for per-head q/k rmsnorm + rope, two launches.

    Same contract as the eager decomposition on ``Codegen2GraphModel``
    (``_fused_qk_norm_rope``): per-head rmsnorm statistics in float32, the
    normalized value cast back to the input dtype before the weight
    multiply, then the builtin's rotate-half rope promoted by the float32
    sin/cos operands (the outputs are float32 whenever the factors are).
    Supported q/k dtypes: float16 and float32 (bfloat16 should keep
    ``norm_kernel="torch"``); the rope factors must be float32, as the
    matching sites produce them. ``cast_float=False`` is not implemented
    here — the eager path covers it; opting into this kernel with it
    configured raises loudly instead of silently switching numerics.

    The q/k tensors are the post-permute ``(B, H, S, D)`` strided views —
    arbitrary outer strides are fine as long as the last dimension is
    contiguous in memory (coalesced column loads); no materializing copy is
    made. One shared jit kernel runs twice per site (q, then k) so the
    per-site launch count stays at two regardless of the head layout.
    """
    if not _HAS_TRITON:
        raise RuntimeError(
            "norm_kernel=triton needs the triton package (bundled with CUDA "
            f"torch builds); import failed: {_TRITON_IMPORT_ERROR}"
        )
    if cast_float is not True:
        raise ValueError(
            "triton_fused_qk_norm_rope supports cast_float=True only; got "
            f"{cast_float!r} (use norm_kernel=torch for the eager path)"
        )
    if q.device.type != "cuda":
        raise ValueError(
            "triton_fused_qk_norm_rope requires cuda tensors; got q on "
            f"{q.device.type} (norm_kernel=triton is cuda-only)"
        )
    dtype = q.dtype
    if dtype not in (torch.float16, torch.float32):
        raise ValueError(
            "triton_fused_qk_norm_rope supports float16/float32; got "
            f"{dtype} (use norm_kernel=torch for other dtypes)"
        )
    if k.dtype != dtype or q_weight.dtype != dtype or k_weight.dtype != dtype:
        raise ValueError(
            "triton_fused_qk_norm_rope expects q, k, q_weight, and k_weight "
            f"in the same dtype {dtype}; got {k.dtype}/{q_weight.dtype}/{k_weight.dtype}"
        )
    if sin.dtype != torch.float32 or cos.dtype != torch.float32:
        raise ValueError(
            "triton_fused_qk_norm_rope expects float32 rope factors (the "
            f"matching sites produce them); got sin {sin.dtype} / cos {cos.dtype}"
        )
    if q.dim() != 4 or k.dim() != 4:
        raise ValueError(
            "triton_fused_qk_norm_rope expects 4D (B, H, S, D) q and k; got "
            f"{tuple(q.shape)} / {tuple(k.shape)}"
        )
    if q.shape[0] != k.shape[0] or q.shape[2] != k.shape[2] or q.shape[3] != k.shape[3]:
        raise ValueError(
            "triton_fused_qk_norm_rope expects q and k to share B, S, and D; "
            f"got {tuple(q.shape)} vs {tuple(k.shape)} (GQA makes only H differ)"
        )
    n_cols = q.shape[-1]
    half = n_cols // 2
    if n_cols % 2 != 0 or not 2 <= n_cols <= 2 * _MAX_SUPPORTED_HALF_COLS:
        raise ValueError(
            "triton_fused_qk_norm_rope supports even last dimensions in "
            f"[2, {2 * _MAX_SUPPORTED_HALF_COLS}]; got {n_cols} (a loop-based "
            "kernel would be needed; use norm_kernel=torch)"
        )
    for name, tensor, length in (
        ("q_weight", q_weight, n_cols),
        ("k_weight", k_weight, k.shape[-1]),
    ):
        if tensor.dim() != 1 or tensor.shape[0] != length:
            raise ValueError(
                f"triton_fused_qk_norm_rope expects a 1D {name} matching the "
                f"last dimension ({length}); got shape {tuple(tensor.shape)}"
            )
    if sin.dim() != 4 or cos.dim() != 4:
        raise ValueError(
            "triton_fused_qk_norm_rope expects 4D (B, 1, S, D) rope factors; got "
            f"{tuple(sin.shape)} / {tuple(cos.shape)}"
        )
    if sin.shape != cos.shape:
        raise ValueError(
            "triton_fused_qk_norm_rope expects sin and cos with the same "
            f"shape; got {tuple(sin.shape)} vs {tuple(cos.shape)}"
        )
    if sin.shape[1] != 1:
        raise ValueError(
            "triton_fused_qk_norm_rope expects the rope factors broadcast "
            f"over heads, i.e. shape[1] == 1; got {tuple(sin.shape)}"
        )
    if (
        sin.shape[0] != q.shape[0]
        or sin.shape[2] != q.shape[2]
        or sin.shape[3] != n_cols
    ):
        raise ValueError(
            "triton_fused_qk_norm_rope expects the rope factors shaped "
            f"(B, 1, S, D) against q {tuple(q.shape)}; got {tuple(sin.shape)}"
        )
    for name, tensor in (("q", q), ("k", k), ("q_weight", q_weight), ("k_weight", k_weight), ("sin", sin), ("cos", cos)):
        # permuted (B, H, S, D) views are expected and fine; only the last
        # dimension must be contiguous in memory (coalesced column loads)
        if tensor.stride(-1) != 1:
            raise ValueError(
                f"triton_fused_qk_norm_rope requires the last dimension of "
                f"{name} contiguous in memory; got strides {tensor.stride()}"
            )
    rows_b, rows_s = q.shape[0], q.shape[2]
    out_dtype = torch.result_type(q, sin)
    q_out = torch.empty(q.shape, dtype=out_dtype, device=q.device)
    k_out = torch.empty(k.shape, dtype=out_dtype, device=k.device)
    block_d2 = triton.next_power_of_2(half)
    common = dict(
        half=half,
        n_cols=n_cols,
        eps=float(eps),
        factor_stride_b=sin.stride(0),
        factor_stride_s=sin.stride(2),
        BLOCK_D2=block_d2,
        num_warps=8 if block_d2 > 2048 else 4,
        num_stages=1,
    )
    _fused_qk_norm_rope_kernel[(rows_b, q.shape[1], rows_s)](
        q,
        q_weight,
        sin,
        cos,
        q_out,
        x_stride_b=q.stride(0),
        x_stride_h=q.stride(1),
        x_stride_s=q.stride(2),
        out_stride_b=q_out.stride(0),
        out_stride_h=q_out.stride(1),
        out_stride_s=q_out.stride(2),
        **common,
    )
    # each launch grids over ITS OWN head count (GQA makes HK differ from HQ)
    _fused_qk_norm_rope_kernel[(rows_b, k.shape[1], rows_s)](
        k,
        k_weight,
        sin,
        cos,
        k_out,
        x_stride_b=k.stride(0),
        x_stride_h=k.stride(1),
        x_stride_s=k.stride(2),
        out_stride_b=k_out.stride(0),
        out_stride_h=k_out.stride(1),
        out_stride_s=k_out.stride(2),
        **common,
    )
    return q_out, k_out


def eager_fused_qk_norm_rope_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    sin: torch.Tensor,
    cos: torch.Tensor,
    eps: float = 1e-6,
    cast_float: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The eager decomposition, for probes and tests (torch ops only)."""
    if cast_float:
        q_float = q.float()
        q_normed = (
            q_float * torch.rsqrt(torch.mean(q_float * q_float, dim=-1, keepdim=True) + eps)
        ).to(dtype=q.dtype) * q_weight
        k_float = k.float()
        k_normed = (
            k_float * torch.rsqrt(torch.mean(k_float * k_float, dim=-1, keepdim=True) + eps)
        ).to(dtype=k.dtype) * k_weight
    else:
        q_normed = q * torch.rsqrt(torch.mean(q * q, dim=-1, keepdim=True) + eps) * q_weight
        k_normed = k * torch.rsqrt(torch.mean(k * k, dim=-1, keepdim=True) + eps) * k_weight
    half = q.shape[-1] // 2
    q_rotated = torch.cat((-q_normed[..., half:], q_normed[..., :half]), dim=-1)
    k_rotated = torch.cat((-k_normed[..., half:], k_normed[..., :half]), dim=-1)
    return (q_normed * cos) + (q_rotated * sin), (k_normed * cos) + (k_rotated * sin)
