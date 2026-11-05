"""Correctness + capture probe for the opt-in Triton fused-norm kernels.

Matrix-compares ``triton_fused_add_rmsnorm`` (stage 1) and
``triton_fused_qk_norm_rope`` (stage 2) against the eager decomposition
references over shapes, widths (including non-power-of-two), and dtypes;
checks the loud-raise contracts; proves CUDA-graph capture replays the
kernels faithfully when the input buffers' contents change between replays
(the engine's decode-capture pattern); ends with sustained per-call timings
kernel vs eager decomposition.

Prints one PASS/FAIL line per check; exit code 0 only if everything passes.
Run on a CUDA device, e.g. CUDA_VISIBLE_DEVICES=2 python scripts/probe_fused_norm_kernel.py
"""

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch

from synapse.axon.codegen2_torch.fused_norm_kernels import (
    eager_fused_add_rmsnorm_reference,
    eager_fused_qk_norm_rope_reference,
    triton_fused_add_rmsnorm,
    triton_fused_qk_norm_rope,
)

DEVICE = torch.device("cuda")
FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


def parity_case(
    name: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    seed: int,
    normed_tol: float,
) -> None:
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(*shape, generator=g).to(dtype).to(DEVICE)
    residual = torch.randn(*shape, generator=g).to(dtype).to(DEVICE)
    weight = torch.randn(shape[-1], generator=g).to(dtype).to(DEVICE)
    normed, summed = triton_fused_add_rmsnorm(x, residual, weight)
    ref_normed, ref_summed = eager_fused_add_rmsnorm_reference(x, residual, weight)
    summed_ok = torch.equal(summed, ref_summed)
    diff = (normed - ref_normed).abs().max().item()
    scale = ref_normed.abs().max().item()
    rel = diff / (scale + 1e-12)
    normed_ok = diff <= normed_tol
    check(
        f"parity {name}",
        summed_ok and normed_ok,
        f"summed exact={summed_ok}, normed max|diff|={diff:.2e} (rel {rel:.1e}, tol {normed_tol:.0e})",
    )


def raise_case(name: str, fn, match: str) -> None:
    try:
        fn()
    except ValueError as exc:
        check(f"raise {name}", match in str(exc), str(exc)[:80])
    else:
        check(f"raise {name}", False, "no ValueError raised")


def main() -> None:
    if not torch.cuda.is_available():
        print("no cuda device; nothing to probe")
        sys.exit(1)

    print("== parity matrix (vs eager decomposition) ==")
    parity_case("decode b8 h1024 fp16", (8, 1024), torch.float16, 1, 0.02)
    parity_case("decode b1 h1024 fp16", (1, 1024), torch.float16, 2, 0.02)
    parity_case("prefill b2 s3 h1024 fp16", (2, 3, 1024), torch.float16, 3, 0.02)
    parity_case("non-pow2 width 1000 fp16", (4, 1000), torch.float16, 4, 0.02)
    parity_case("h4096 fp16", (2, 4096), torch.float16, 5, 0.02)
    parity_case("h256 fp32", (4, 256), torch.float32, 6, 1e-5)
    parity_case("h1024 fp32", (8, 1024), torch.float32, 7, 1e-5)

    print("== loud-raise contract ==")
    x16 = torch.randn(4, 64, device=DEVICE, dtype=torch.float16)
    w16 = torch.randn(64, device=DEVICE, dtype=torch.float16)
    raise_case(
        "cast_float=False",
        lambda: triton_fused_add_rmsnorm(x16, x16.clone(), w16, cast_float=False),
        "cast_float=True only",
    )
    raise_case(
        "bf16",
        lambda: triton_fused_add_rmsnorm(
            x16.to(torch.bfloat16), x16.to(torch.bfloat16), w16.to(torch.bfloat16)
        ),
        "float16/float32",
    )
    raise_case(
        "shape mismatch",
        lambda: triton_fused_add_rmsnorm(
            x16, torch.randn(2, 64, device=DEVICE, dtype=torch.float16), w16
        ),
        "exact shape",
    )
    raise_case(
        "non-contiguous",
        lambda: triton_fused_add_rmsnorm(
            torch.randn(4, 128, device=DEVICE, dtype=torch.float16)[:, ::2],
            torch.randn(4, 128, device=DEVICE, dtype=torch.float16)[:, ::2],
            torch.randn(64, device=DEVICE, dtype=torch.float16),
        ),
        "contiguous",
    )

    print("== cuda-graph capture replay ==")
    g = torch.Generator(device="cpu").manual_seed(21)
    batch, hidden = 8, 1024
    x0 = torch.randn(batch, hidden, generator=g).to(torch.float16).to(DEVICE)
    r0 = torch.randn(batch, hidden, generator=g).to(torch.float16).to(DEVICE)
    weight = torch.randn(hidden, generator=g).to(torch.float16).to(DEVICE)
    normed_buf = torch.empty_like(x0)
    summed_buf = torch.empty_like(x0)

    # warm the compile BEFORE capture (kernel compilation allocates + syncs)
    triton_fused_add_rmsnorm(x0, r0, weight)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph):
            normed_c, summed_c = triton_fused_add_rmsnorm(x0, r0, weight)
    torch.cuda.current_stream().wait_stream(stream)

    ok = True
    for step in range(3):
        x_new = torch.randn(batch, hidden, generator=g).to(torch.float16).to(DEVICE)
        r_new = torch.randn(batch, hidden, generator=g).to(torch.float16).to(DEVICE)
        x0.copy_(x_new)
        r0.copy_(r_new)
        graph.replay()
        torch.cuda.synchronize()
        ref_normed, ref_summed = eager_fused_add_rmsnorm_reference(x_new, r_new, weight)
        ok &= torch.equal(summed_c, ref_summed)
        diff = (normed_c - ref_normed).abs().max().item()
        ok &= diff <= 0.02
        print(f"    replay {step}: summed exact={torch.equal(summed_c, ref_summed)}, normed max|diff|={diff:.2e}")
    check("capture replay matches fresh eager reference", ok)

    print("== sustained per-call timing (batch 8, hidden 1024, fp16) ==")
    x = torch.randn(batch, hidden, generator=g).to(torch.float16).to(DEVICE)
    r = torch.randn(batch, hidden, generator=g).to(torch.float16).to(DEVICE)
    for _ in range(50):
        triton_fused_add_rmsnorm(x, r, weight)
        eager_fused_add_rmsnorm_reference(x, r, weight)
    torch.cuda.synchronize()

    def timeit(fn, iters: int) -> float:
        start = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - start) / iters * 1e6

    kernel_us = timeit(lambda: triton_fused_add_rmsnorm(x, r, weight), 2000)
    eager_us = timeit(lambda: eager_fused_add_rmsnorm_reference(x, r, weight), 2000)
    check(
        "timing reported",
        True,
        f"triton {kernel_us:.1f} us vs eager {eager_us:.1f} us "
        f"({eager_us / kernel_us:.2f}x) — per site, host-launch inclusive",
    )

    # ------------------------------------------------------------------
    # _fused_qk_norm_rope (stage 2): per-head q/k rmsnorm + rotate-half rope
    # ------------------------------------------------------------------
    print()
    print("== qk parity matrix (vs eager decomposition, post-permute views) ==")

    def qk_parity_case(name: str, B, HQ, HK, S, D, dtype, seed: int, tol: float) -> None:
        gq = torch.Generator(device="cpu").manual_seed(seed)
        q = (
            torch.randn(B, S, HQ * D, generator=gq)
            .view(B, S, HQ, D)
            .permute(0, 2, 1, 3)
            .to(dtype)
            .to(DEVICE)
        )
        k = (
            torch.randn(B, S, HK * D, generator=gq)
            .view(B, S, HK, D)
            .permute(0, 2, 1, 3)
            .to(dtype)
            .to(DEVICE)
        )
        qw = torch.randn(D, generator=gq).to(dtype).to(DEVICE)
        kw = torch.randn(D, generator=gq).to(dtype).to(DEVICE)
        sin = torch.randn(B, 1, S, D, generator=gq).to(DEVICE)
        cos = torch.randn(B, 1, S, D, generator=gq).to(DEVICE)
        q_out, k_out = triton_fused_qk_norm_rope(q, k, qw, kw, sin, cos)
        ref_q, ref_k = eager_fused_qk_norm_rope_reference(q, k, qw, kw, sin, cos)
        promoted = q_out.dtype == torch.float32 and k_out.dtype == torch.float32
        dq = (q_out - ref_q).abs().max().item()
        dk = (k_out - ref_k).abs().max().item()
        ok = promoted and dq <= tol and dk <= tol
        check(
            f"qk parity {name}",
            ok,
            f"fp32 out={promoted}, q max|diff|={dq:.2e}, k max|diff|={dk:.2e} (tol {tol:.0e})",
        )

    qk_parity_case("decode b16 hq16 hk2 s1 d128 fp16", 16, 16, 2, 1, 128, torch.float16, 31, 0.02)
    qk_parity_case("decode b1 fp16", 1, 16, 2, 1, 128, torch.float16, 32, 0.02)
    qk_parity_case("prefill b3 hq8 hk2 s5 d128 fp16", 3, 8, 2, 5, 128, torch.float16, 33, 0.02)
    qk_parity_case("d64 fp16", 2, 4, 4, 7, 64, torch.float16, 34, 0.02)
    qk_parity_case("d96 non-pow2-half fp16", 1, 2, 1, 3, 96, torch.float16, 35, 0.02)
    qk_parity_case("fp32 q/k", 2, 4, 2, 3, 128, torch.float32, 36, 1e-5)

    print("== qk loud-raise contract ==")
    B, HQ, HK, S, D = 3, 8, 2, 5, 128
    q16 = (
        torch.randn(B, S, HQ * D, generator=g)
        .view(B, S, HQ, D)
        .permute(0, 2, 1, 3)
        .to(torch.float16)
        .to(DEVICE)
    )
    k16 = (
        torch.randn(B, S, HK * D, generator=g)
        .view(B, S, HK, D)
        .permute(0, 2, 1, 3)
        .to(torch.float16)
        .to(DEVICE)
    )
    qw16 = torch.randn(D, generator=g).to(torch.float16).to(DEVICE)
    kw16 = torch.randn(D, generator=g).to(torch.float16).to(DEVICE)
    sin32 = torch.randn(B, 1, S, D, generator=g).to(DEVICE)
    cos32 = torch.randn(B, 1, S, D, generator=g).to(DEVICE)
    raise_case(
        "qk cast_float=False",
        lambda: triton_fused_qk_norm_rope(q16, k16, qw16, kw16, sin32, cos32, cast_float=False),
        "cast_float=True only",
    )
    raise_case(
        "qk bf16",
        lambda: triton_fused_qk_norm_rope(
            q16.to(torch.bfloat16), k16.to(torch.bfloat16),
            qw16.to(torch.bfloat16), kw16.to(torch.bfloat16), sin32, cos32,
        ),
        "float16/float32",
    )
    raise_case(
        "qk odd head dim",
        lambda: triton_fused_qk_norm_rope(
            q16[..., :127], k16[..., :127], qw16[:127], kw16[:127],
            sin32[..., :127], cos32[..., :127],
        ),
        "even last dimensions",
    )
    raise_case(
        "qk fp16 rope factors",
        lambda: triton_fused_qk_norm_rope(
            q16, k16, qw16, kw16, sin32.to(torch.float16), cos32.to(torch.float16)
        ),
        "float32 rope factors",
    )
    raise_case(
        "qk non-unit last-dim stride",
        lambda: triton_fused_qk_norm_rope(
            torch.randn(B, HK, S, 256, device=DEVICE, dtype=torch.float16)[..., ::2],
            k16, qw16, kw16, sin32, cos32,
        ),
        "contiguous in memory",
    )

    print("== qk cuda-graph capture replay ==")
    B, HQ, HK, S, D = 16, 16, 2, 1, 128
    q_buf = (
        torch.randn(B, S, HQ * D, generator=g)
        .view(B, S, HQ, D)
        .permute(0, 2, 1, 3)
        .to(torch.float16)
        .to(DEVICE)
    )
    k_buf = (
        torch.randn(B, S, HK * D, generator=g)
        .view(B, S, HK, D)
        .permute(0, 2, 1, 3)
        .to(torch.float16)
        .to(DEVICE)
    )
    qw_buf = torch.randn(D, generator=g).to(torch.float16).to(DEVICE)
    kw_buf = torch.randn(D, generator=g).to(torch.float16).to(DEVICE)
    sin_buf = torch.randn(B, 1, S, D, generator=g).to(DEVICE)
    cos_buf = torch.randn(B, 1, S, D, generator=g).to(DEVICE)

    triton_fused_qk_norm_rope(q_buf, k_buf, qw_buf, kw_buf, sin_buf, cos_buf)
    torch.cuda.synchronize()

    qk_graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with torch.cuda.graph(qk_graph):
            qk_c, kk_c = triton_fused_qk_norm_rope(
                q_buf, k_buf, qw_buf, kw_buf, sin_buf, cos_buf
            )
    torch.cuda.current_stream().wait_stream(stream)

    ok = True
    for step in range(3):
        q_new = torch.randn(B, S, HQ * D, generator=g).to(torch.float16).to(DEVICE)
        k_new = torch.randn(B, S, HK * D, generator=g).to(torch.float16).to(DEVICE)
        sin_new = torch.randn(B, 1, S, D, generator=g).to(DEVICE)
        cos_new = torch.randn(B, 1, S, D, generator=g).to(DEVICE)
        q_buf.copy_(q_new.view(B, S, HQ, D).permute(0, 2, 1, 3))
        k_buf.copy_(k_new.view(B, S, HK, D).permute(0, 2, 1, 3))
        sin_buf.copy_(sin_new)
        cos_buf.copy_(cos_new)
        qk_graph.replay()
        torch.cuda.synchronize()
        ref_q, ref_k = eager_fused_qk_norm_rope_reference(
            q_buf, k_buf, qw_buf, kw_buf, sin_buf, cos_buf
        )
        dq = (qk_c - ref_q).abs().max().item()
        dk = (kk_c - ref_k).abs().max().item()
        ok &= dq <= 0.02 and dk <= 0.02
        print(f"    replay {step}: q max|diff|={dq:.2e}, k max|diff|={dk:.2e}")
    check("qk capture replay matches fresh eager reference", ok)

    print("== qk sustained per-call timing (decode shape b16 hq16 hk2 s1 d128 fp16) ==")
    for _ in range(50):
        triton_fused_qk_norm_rope(q_buf, k_buf, qw_buf, kw_buf, sin_buf, cos_buf)
        eager_fused_qk_norm_rope_reference(q_buf, k_buf, qw_buf, kw_buf, sin_buf, cos_buf)
    torch.cuda.synchronize()

    qk_kernel_us = timeit(
        lambda: triton_fused_qk_norm_rope(q_buf, k_buf, qw_buf, kw_buf, sin_buf, cos_buf), 2000
    )
    qk_eager_us = timeit(
        lambda: eager_fused_qk_norm_rope_reference(q_buf, k_buf, qw_buf, kw_buf, sin_buf, cos_buf),
        2000,
    )
    check(
        "qk timing reported",
        True,
        f"triton {qk_kernel_us:.1f} us vs eager {qk_eager_us:.1f} us "
        f"({qk_eager_us / qk_kernel_us:.2f}x) — per site (2 launches), host-launch inclusive",
    )

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
