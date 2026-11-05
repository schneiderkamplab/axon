"""Correctness + capture probe for the opt-in Triton fused-norm kernel.

Matrix-compares ``triton_fused_add_rmsnorm`` against the eager decomposition
reference over shapes, widths (including non-power-of-two), and dtypes;
checks the loud-raise contract; proves CUDA-graph capture replays the kernel
faithfully when the input buffers' contents change between replays (the
engine's decode-capture pattern); ends with sustained per-call timings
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
    triton_fused_add_rmsnorm,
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

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
