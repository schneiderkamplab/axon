"""Opt-in Triton kernels for the stage-3 neutral fused graph ops.

The graph layer introduces ``_fused_swiglu`` and ``_fused_softmax_topk``
from typed structure (see ``graph_ir/optimize.py``); the codegen2-torch
target lowers both to the eager decompositions by default. This module is
the explicit kernel opt-in (``act_kernel="triton"`` on the fleet engine,
bound onto the model the same way ``norm_kernel`` binds the fused-norm
kernels): for ``_fused_swiglu`` one kernel launch replaces the per-site
silu + mul chain; for ``_fused_softmax_topk`` one launch replaces the
per-site fp32 softmax + topk + renormalization chain of the MoE router.

Semantics mirror the eager decompositions in torch's opmath discipline,
with the kernel's documented tolerance class:

- swiglu computes silu and the product entirely in float32 and rounds ONCE
  to the input dtype, while the eager chain rounds after the silu and again
  after the mul — tolerance-equal, not bitwise-equal,
- the router kernel reproduces the float32 softmax (max-subtracted exp,
  row-sum denominator) and selects the top-k on the float32 probs with the
  lowest-index tie-break; the renormalization divides each selected prob by
  the sum of all k selected probs. torch's topk tie order and reduction
  trees may differ, so results are tolerance-equal with identical indices
  except at exact ties (the probe script quantifies the spread).

Loud raises, no fallbacks: non-cuda devices, mismatched dtypes/shapes,
non-contiguous inputs, and unsupported configurations all raise. The
kernels are capture-safe: no host-device syncs, no data-dependent host
control flow, so the engine's decode CUDA-graph capture can record them.

Backend portability contract: the ``eager_fused_*_reference`` functions in
this module are the definition of correctness for these ops — plain torch
ops mirroring the builtin decompositions, kept independent of any engine's
kernel sources so another backend (MLX, Metal, tinygrad, JAX) can
reimplement ``_fused_swiglu`` / ``_fused_softmax_topk`` from the same spec
and validate against the same references. Implementation-defined details
that a portable reimplementation must pin or tolerate are documented on
each wrapper (the router's exact-tie index order is one: any order is a
valid topk, and the renormalized weights are tie-order-independent).
"""

from __future__ import annotations

import torch

__all__ = [
    "triton_fused_swiglu",
    "triton_fused_softmax_topk",
    "eager_fused_swiglu_reference",
    "eager_fused_softmax_topk_reference",
]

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
_MAX_SUPPORTED_LOGIT_COLS = 4096
_MAX_SUPPORTED_TOPK = 32

if _HAS_TRITON:

    @triton.jit
    def _fused_swiglu_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_cols,
        gate_row_stride,
        up_row_stride,
        BLOCK_N: tl.constexpr,
    ):
        """One program = one ``(rows, n_cols)`` row of the activation.

        ``gate``/``up`` may be non-contiguous in every stride but the last
        (the wrapper collapses the leading dims into rows and passes each
        tensor's row stride — a gate/up projection pair sliced out of one
        packed GEMM keeps its doubled row stride), so the column loads stay
        coalesced. The output is freshly allocated contiguous.
        """
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        g = tl.load(gate_ptr + row * gate_row_stride + cols, mask=mask, other=0.0)
        u = tl.load(up_ptr + row * up_row_stride + cols, mask=mask, other=0.0)
        g32 = g.to(tl.float32)
        # silu in float32 (torch's opmath form g / (1 + exp(-g))), the
        # product in float32, ONE rounding to the output dtype — the eager
        # chain rounds after the silu and again after the mul.
        activated = g32 / (1.0 + tl.exp(-g32))
        out = (activated * u.to(tl.float32)).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * n_cols + cols, out, mask=mask)

    @triton.jit
    def _fused_softmax_topk_kernel(
        x_ptr,
        w_ptr,
        idx_ptr,
        n_cols,
        BLOCK_E: tl.constexpr,
        K: tl.constexpr,
    ):
        """One program = one logits row; selects the top-k and renormalizes.

        Reproduces the eager chain's float32 softmax (max-subtracted exp,
        row-sum denominator), then runs K masked argmax rounds over the
        float32 probs. ``tl.argmax`` breaks ties toward the LOWEST index;
        the selected lane is masked out before the next round. The
        renormalization denominator is the sum of all K selected probs —
        the eager chain's ``cumsum(values)[..., k-1:k]`` last entry, which
        is the full selected sum for any topk ordering. The second
        ``static_range`` pass recomputes the identical selection sequence
        to write the renormalized weights (per-round scalars cannot be
        indexed as registers, and the recompute is K cheap reductions).
        """
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_E)
        mask = cols < n_cols
        x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float("-inf"))
        x = x.to(tl.float32)
        m = tl.max(x, axis=0)
        e = tl.exp(x - m)
        denom = tl.sum(e, axis=0)
        selected_sum = 0.0
        alive = mask
        for _ in tl.static_range(K):
            cand = tl.where(alive, x, float("-inf"))
            v = tl.max(cand, axis=0)
            index = tl.argmax(cand, axis=0, tie_break_left=True)
            prob = tl.exp(v - m) / denom
            selected_sum += prob
            alive = alive & (cols != index)
        alive = mask
        for j in tl.static_range(K):
            cand = tl.where(alive, x, float("-inf"))
            v = tl.max(cand, axis=0)
            index = tl.argmax(cand, axis=0, tie_break_left=True)
            prob = tl.exp(v - m) / denom
            tl.store(w_ptr + row * K + j, prob / selected_sum)
            tl.store(idx_ptr + row * K + j, index.to(tl.int64))
            alive = alive & (cols != index)


def _require_triton(name: str) -> None:
    if not _HAS_TRITON:
        raise RuntimeError(
            f"{name} needs the triton package (bundled with CUDA torch "
            f"builds); import failed: {_TRITON_IMPORT_ERROR}"
        )


def _row_view(t: torch.Tensor, *, name: str, max_cols: int) -> tuple[int, int, int]:
    """Collapse ``t`` to ``(rows, n_cols, row_stride)`` for the 2D kernels.

    The last dimension must have stride 1 (coalesced column loads) and the
    leading dims must be internally contiguous so each row starts at a
    constant offset (``stride(i) == stride(i+1) * shape(i+1)``): a plain
    contiguous tensor and a last-dim projection-pair slice both qualify,
    an arbitrary permuted view does not and raises loudly.
    """
    if t.dim() < 1 or t.dim() > 4:
        raise ValueError(
            f"triton fused-act kernels support 1D-4D {name}; got {t.dim()}D "
            f"{tuple(t.shape)}"
        )
    n_cols = t.shape[-1]
    if t.stride(-1) != 1:
        raise ValueError(
            f"triton fused-act kernels require {name} with a contiguous last "
            f"dimension (stride 1); got strides {tuple(t.stride())}"
        )
    for i in range(t.dim() - 2):
        if t.stride(i) != t.stride(i + 1) * t.shape[i + 1]:
            raise ValueError(
                f"triton fused-act kernels require {name} with contiguous "
                f"leading dimensions; got strides {tuple(t.stride())} for "
                f"shape {tuple(t.shape)} (use act_kernel=torch)"
            )
    rows = t.numel() // n_cols if n_cols else 0
    row_stride = t.stride(-2) if t.dim() >= 2 else n_cols
    if not 1 <= n_cols <= max_cols:
        raise ValueError(
            f"triton fused-act kernels support last dimensions in "
            f"[1, {max_cols}]; got {n_cols} (a loop-based kernel would be "
            "needed; use act_kernel=torch)"
        )
    return rows, n_cols, row_stride


def triton_fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """``silu(gate) * up`` for the FFN activation in one launch.

    Same contract as the eager decomposition on ``Codegen2GraphModel``
    (``_fused_swiglu``): the swiglu sites are same-shape operand pairs.
    silu and the product run in float32 with a single rounding to the
    input dtype (the eager chain rounds twice — tolerance-class).
    Supported dtypes: float16 and float32 (bfloat16 should keep
    ``act_kernel="torch"``).
    """
    _require_triton("act_kernel=triton")
    if gate.device.type != "cuda":
        raise ValueError(
            "triton_fused_swiglu requires cuda tensors; got gate on "
            f"{gate.device.type} (act_kernel=triton is cuda-only)"
        )
    dtype = gate.dtype
    if dtype not in (torch.float16, torch.float32):
        raise ValueError(
            "triton_fused_swiglu supports float16/float32; got "
            f"{dtype} (use act_kernel=torch for other dtypes)"
        )
    if up.dtype != dtype:
        raise ValueError(
            "triton_fused_swiglu expects gate and up in the same dtype "
            f"{dtype}; got {up.dtype}"
        )
    if up.shape != gate.shape:
        raise ValueError(
            "triton_fused_swiglu expects up with gate's exact shape; got "
            f"{tuple(up.shape)} vs {tuple(gate.shape)} (the eager path "
            "broadcasts; the fused sites are same-shape)"
        )
    gate_rows, n_cols, gate_row_stride = _row_view(
        gate, name="gate", max_cols=_MAX_SUPPORTED_COLS
    )
    up_rows, up_cols, up_row_stride = _row_view(
        up, name="up", max_cols=_MAX_SUPPORTED_COLS
    )
    if (up_rows, up_cols) != (gate_rows, n_cols):
        raise ValueError(
            "triton_fused_swiglu expects gate and up to collapse to the "
            f"same row shape; got ({up_rows}, {up_cols}) vs "
            f"({gate_rows}, {n_cols})"
        )
    out = torch.empty(gate.shape, dtype=dtype, device=gate.device)
    block_n = triton.next_power_of_2(n_cols)
    _fused_swiglu_kernel[(gate_rows,)](
        gate,
        up,
        out,
        n_cols,
        gate_row_stride,
        up_row_stride,
        BLOCK_N=block_n,
        num_warps=8 if block_n > 2048 else 4,
        num_stages=1,
    )
    return out


def triton_fused_softmax_topk(
    logits: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(renormalized_topk_weights, topk_indices)`` for MoE routing, one launch.

    Same contract as the eager decomposition on ``Codegen2GraphModel``
    (``_fused_softmax_topk``): float32 softmax over the last dim, unsorted
    largest-k topk, and the renormalization of the selected weights by
    their own sum. The weights come back float32 and the indices int64,
    exactly like the eager op; the selection breaks ties toward the lowest
    index (torch.topk's tie order is implementation-defined, so exact-tie
    inputs may select different — equally valid — lanes).
    """
    _require_triton("act_kernel=triton")
    if logits.device.type != "cuda":
        raise ValueError(
            "triton_fused_softmax_topk requires cuda tensors; got logits on "
            f"{logits.device.type} (act_kernel=triton is cuda-only)"
        )
    if logits.dtype not in (torch.float16, torch.float32):
        raise ValueError(
            "triton_fused_softmax_topk supports float16/float32 logits; got "
            f"{logits.dtype} (use act_kernel=torch for other dtypes)"
        )
    if not logits.is_contiguous():
        raise ValueError(
            "triton_fused_softmax_topk requires contiguous logits (use "
            "act_kernel=torch)"
        )
    if not isinstance(k, int) or isinstance(k, bool):
        raise ValueError(
            f"triton_fused_softmax_topk expects an integer k; got {k!r}"
        )
    rows, n_cols, _ = _row_view(
        logits, name="logits", max_cols=_MAX_SUPPORTED_LOGIT_COLS
    )
    if not 1 <= k <= min(_MAX_SUPPORTED_TOPK, n_cols):
        raise ValueError(
            "triton_fused_softmax_topk supports k in "
            f"[1, min({_MAX_SUPPORTED_TOPK}, n_cols)]; got k={k} for "
            f"n_cols={n_cols}"
        )
    weights = torch.empty(
        (*logits.shape[:-1], k), dtype=torch.float32, device=logits.device
    )
    indices = torch.empty(
        (*logits.shape[:-1], k), dtype=torch.int64, device=logits.device
    )
    block_e = triton.next_power_of_2(n_cols)
    _fused_softmax_topk_kernel[(rows,)](
        logits,
        weights,
        indices,
        n_cols,
        BLOCK_E=block_e,
        K=k,
        num_warps=8 if block_e > 2048 else 4,
        num_stages=1,
    )
    return weights, indices


def eager_fused_swiglu_reference(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """The eager decomposition, for probes and tests (torch ops only)."""
    return torch.nn.functional.silu(gate) * up


def eager_fused_softmax_topk_reference(
    logits: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The eager decomposition, for probes and tests (torch ops only)."""
    probs = torch.nn.functional.softmax(logits, dim=-1, dtype=torch.float32)
    values, indices = torch.topk(probs, k, dim=-1, largest=True, sorted=False)
    denom = torch.cumsum(values, dim=-1)[..., k - 1 : k]
    return values / denom, indices
