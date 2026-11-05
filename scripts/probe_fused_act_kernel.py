"""Correctness + capture probe for the opt-in Triton fused-act kernels.

Matrix-compares ``triton_fused_swiglu`` and ``triton_fused_softmax_topk``
(stage 3) against the eager decomposition references over shapes, widths
(including non-power-of-two), and dtypes; checks the loud-raise contracts;
proves CUDA-graph capture replays the kernels faithfully when the input
buffers' contents change between replays (the engine's decode-capture
pattern); ends with sustained per-call timings kernel vs eager
decomposition. The router comparisons are index-mapped: torch.topk's
unsorted order is implementation-defined, so the (index -> weight) mapping
per row is what parity means (the kernel's exact-tie rule — lowest index
first — is checked against its documented literal expectation).

Prints one PASS/FAIL line per check; exit code 0 only if everything passes.
Run on a CUDA device, e.g. CUDA_VISIBLE_DEVICES=2 python scripts/probe_fused_act_kernel.py
"""

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch

from synapse.axon.codegen2_torch.fused_act_kernels import (
    eager_fused_softmax_topk_reference,
    eager_fused_swiglu_reference,
    triton_fused_softmax_topk,
    triton_fused_swiglu,
)

DEVICE = torch.device("cuda")
FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


def raise_case(name: str, fn, match: str) -> None:
    try:
        fn()
    except ValueError as exc:
        check(f"raise {name}", match in str(exc), str(exc)[:80])
    else:
        check(f"raise {name}", False, "no ValueError raised")


def _abs_tol_diff(out: torch.Tensor, ref: torch.Tensor, dtype: torch.dtype) -> float:
    diff = (out - ref).abs().max().item()
    if dtype == torch.float32:
        return diff / (ref.abs().max().item() + 1.0)
    return diff


def swiglu_parity_case(
    name: str, gate: torch.Tensor, up: torch.Tensor, dtype: torch.dtype, tol: float
) -> None:
    out = triton_fused_swiglu(gate, up)
    ref = eager_fused_swiglu_reference(gate, up)
    ok = out.dtype == dtype
    diff = _abs_tol_diff(out, ref, dtype)
    ok = ok and diff <= tol
    check(
        f"swiglu parity {name}",
        ok,
        f"dtype={out.dtype}, max|diff|={diff:.2e} ({'rel' if dtype == torch.float32 else 'abs'}, tol {tol:.0e})",
    )


def router_rows_match(
    weights: torch.Tensor,
    indices: torch.Tensor,
    ref_w: torch.Tensor,
    ref_i: torch.Tensor,
    tol: float = 1e-6,
) -> tuple[bool, str]:
    """Index-mapped parity: same selected set per row, same weight per index."""
    flat_w = weights.reshape(-1, weights.shape[-1]).tolist()
    flat_i = indices.reshape(-1, indices.shape[-1]).tolist()
    ref_flat_w = ref_w.reshape(-1, ref_w.shape[-1]).tolist()
    ref_flat_i = ref_i.reshape(-1, ref_i.shape[-1]).tolist()
    for row in range(len(flat_i)):
        if sorted(flat_i[row]) != sorted(ref_flat_i[row]):
            return False, f"row {row}: index set differs"
        mapping = dict(zip(ref_flat_i[row], ref_flat_w[row]))
        for index, weight in zip(flat_i[row], flat_w[row]):
            if abs(weight - mapping[index]) > tol:
                return False, f"row {row}: weight for expert {index} differs"
    return True, ""


def router_parity_case(
    name: str, rows: int, cols: int, k: int, dtype: torch.dtype, seed: int
) -> None:
    g = torch.Generator(device="cpu").manual_seed(seed)
    logits = torch.randn(rows, cols, generator=g).to(dtype).to(DEVICE)
    weights, indices = triton_fused_softmax_topk(logits, k)
    ref_w, ref_i = eager_fused_softmax_topk_reference(logits, k)
    dtype_ok = weights.dtype == torch.float32 and indices.dtype == torch.int64
    ok, detail = router_rows_match(weights, indices, ref_w, ref_i)
    check(
        f"router parity {name}",
        dtype_ok and ok,
        f"fp32/int64={dtype_ok}{'; ' + detail if detail else ''}",
    )


def timeit(fn, iters: int) -> float:
    for _ in range(50):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1e6


def graph_timeit(fn, iters: int = 100, replays: int = 30) -> float:
    """Per-call cost with the launch overhead of the serving path removed.

    Captures ``iters`` consecutive calls into one CUDA graph — the engine's
    decode-step pattern, where host-side Triton dispatch disappears and only
    the graph-node executions remain — then times whole-graph replays.
    """
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph):
            for _ in range(iters):
                fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph.replay()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(replays):
        graph.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / (replays * iters) * 1e6


def main() -> None:
    if not torch.cuda.is_available():
        print("no cuda device; nothing to probe")
        sys.exit(1)

    # ------------------------------------------------------------------
    # _fused_swiglu: silu(gate) * up, one launch
    # ------------------------------------------------------------------
    print("== swiglu parity matrix (vs eager decomposition) ==")
    g = torch.Generator(device="cpu").manual_seed(1)
    for name, shape, dtype, seed, tol in [
        ("decode b16 f3072 fp16", (16, 3072), torch.float16, 1, 0.02),
        ("decode b1 f3072 fp16", (1, 3072), torch.float16, 2, 0.02),
        ("prefill b2 s3 f1024 fp16", (2, 3, 1024), torch.float16, 3, 0.02),
        ("non-pow2 width 1000 fp16", (4, 1000), torch.float16, 4, 0.02),
        ("f3072 fp32", (8, 3072), torch.float32, 5, 1e-5),
    ]:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        gate = torch.randn(*shape, generator=gen).to(dtype).to(DEVICE)
        up = torch.randn(*shape, generator=gen).to(dtype).to(DEVICE)
        swiglu_parity_case(name, gate, up, dtype, tol)

    # the projection-pair layout: one packed (rows, 2F) tensor sliced into
    # last-dim halves — non-contiguous rows with a doubled row stride
    packed = torch.randn(16, 6144, generator=g).to(torch.float16).to(DEVICE)
    swiglu_parity_case(
        "projection-pair slice views b16 f3072 fp16",
        packed[..., :3072],
        packed[..., 3072:],
        torch.float16,
        0.02,
    )

    print("== swiglu loud-raise contract ==")
    gate16 = torch.randn(4, 64, device=DEVICE, dtype=torch.float16)
    up16 = torch.randn(4, 64, device=DEVICE, dtype=torch.float16)
    raise_case(
        "swiglu dtype mismatch",
        lambda: triton_fused_swiglu(gate16, up16.to(torch.float32)),
        "same dtype",
    )
    raise_case(
        "swiglu shape mismatch",
        lambda: triton_fused_swiglu(gate16, torch.randn(2, 64, device=DEVICE, dtype=torch.float16)),
        "exact shape",
    )
    strided = torch.randn(4, 128, device=DEVICE, dtype=torch.float16)[..., ::2]
    raise_case(
        "swiglu non-unit last-dim stride",
        lambda: triton_fused_swiglu(strided, strided.clone()),
        "last dimension",
    )
    permuted = torch.randn(3, 16, 5, device=DEVICE, dtype=torch.float16).permute(1, 0, 2)
    raise_case(
        "swiglu permuted leading dims",
        lambda: triton_fused_swiglu(permuted, permuted.clone()),
        "leading dimensions",
    )
    raise_case(
        "swiglu width over 16384",
        lambda: triton_fused_swiglu(
            torch.randn(1, 16385, device=DEVICE, dtype=torch.float16),
            torch.randn(1, 16385, device=DEVICE, dtype=torch.float16),
        ),
        "[1, 16384]",
    )
    raise_case(
        "swiglu bf16",
        lambda: triton_fused_swiglu(gate16.to(torch.bfloat16), gate16.to(torch.bfloat16)),
        "float16/float32",
    )
    raise_case(
        "swiglu cpu tensors",
        lambda: triton_fused_swiglu(torch.randn(2, 8), torch.randn(2, 8)),
        "requires cuda",
    )

    print("== swiglu cuda-graph capture replay ==")
    batch, ffn = 16, 3072
    gate_buf = torch.randn(batch, ffn, generator=g).to(torch.float16).to(DEVICE)
    up_buf = torch.randn(batch, ffn, generator=g).to(torch.float16).to(DEVICE)

    triton_fused_swiglu(gate_buf, up_buf)  # warm the compile BEFORE capture
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph):
            out_c = triton_fused_swiglu(gate_buf, up_buf)
    torch.cuda.current_stream().wait_stream(stream)

    ok = True
    for step in range(3):
        gate_new = torch.randn(batch, ffn, generator=g).to(torch.float16).to(DEVICE)
        up_new = torch.randn(batch, ffn, generator=g).to(torch.float16).to(DEVICE)
        gate_buf.copy_(gate_new)
        up_buf.copy_(up_new)
        graph.replay()
        torch.cuda.synchronize()
        diff = (out_c - eager_fused_swiglu_reference(gate_buf, up_buf)).abs().max().item()
        ok &= diff <= 0.02
        print(f"    replay {step}: max|diff|={diff:.2e}")
    check("swiglu capture replay matches fresh eager reference", ok)

    print("== swiglu sustained per-call timing (decode shape b16 f3072 fp16) ==")
    swiglu_kernel_us = timeit(lambda: triton_fused_swiglu(gate_buf, up_buf), 2000)
    swiglu_eager_us = timeit(lambda: eager_fused_swiglu_reference(gate_buf, up_buf), 2000)
    check(
        "swiglu timing reported",
        True,
        f"triton {swiglu_kernel_us:.1f} us vs eager {swiglu_eager_us:.1f} us "
        f"({swiglu_eager_us / swiglu_kernel_us:.2f}x) — per site, host-launch inclusive",
    )
    swiglu_kernel_gus = graph_timeit(lambda: triton_fused_swiglu(gate_buf, up_buf))
    swiglu_eager_gus = graph_timeit(lambda: eager_fused_swiglu_reference(gate_buf, up_buf))
    check(
        "swiglu in-graph timing reported",
        True,
        f"triton {swiglu_kernel_gus:.1f} us vs eager {swiglu_eager_gus:.1f} us "
        f"({swiglu_eager_gus / swiglu_kernel_gus:.2f}x) — per site inside a captured "
        "CUDA graph (the serving decode context; no host dispatch)",
    )

    # ------------------------------------------------------------------
    # _fused_softmax_topk: fp32 softmax + top-k + renorm, one launch
    # ------------------------------------------------------------------
    print()
    print("== router parity matrix (vs eager decomposition, index-mapped) ==")
    router_parity_case("decode b16 e128 k8 fp16", 16, 128, 8, torch.float16, 11)
    router_parity_case("decode b1 e128 k8 fp16", 1, 128, 8, torch.float16, 12)
    router_parity_case("e64 k8 fp16", 4, 64, 8, torch.float16, 13)
    router_parity_case("e16 k4 fp16", 8, 16, 4, torch.float16, 14)
    router_parity_case("e7 non-pow2 k2 fp16", 5, 7, 2, torch.float16, 15)
    router_parity_case("e128 k8 fp32", 16, 128, 8, torch.float32, 16)

    print("== router exact-tie rule (documented: lowest index first) ==")
    tie_logits = torch.tensor(
        [[1.0, 3.0, 3.0, 2.0], [0.0, 0.0, 5.0, 0.0]], device=DEVICE, dtype=torch.float32
    )
    _tie_w, tie_i = triton_fused_softmax_topk(tie_logits, 2)
    expected = [[1, 2], [2, 0]]
    got = tie_i.tolist()
    check("router exact ties select the lowest index", got == expected, f"{got} vs {expected}")

    print("== router loud-raise contract ==")
    logits16 = torch.randn(4, 32, device=DEVICE, dtype=torch.float16)
    raise_case(
        "router cpu logits",
        lambda: triton_fused_softmax_topk(torch.randn(2, 8), 2),
        "requires cuda",
    )
    raise_case(
        "router bf16",
        lambda: triton_fused_softmax_topk(logits16.to(torch.bfloat16), 4),
        "float16/float32",
    )
    raise_case(
        "router non-contiguous logits",
        lambda: triton_fused_softmax_topk(
            torch.randn(4, 64, device=DEVICE, dtype=torch.float16)[:, ::2], 4
        ),
        "contiguous logits",
    )
    raise_case(
        "router k over 32",
        lambda: triton_fused_softmax_topk(logits16, 33),
        "supports k in",
    )
    raise_case(
        "router k over n_cols",
        lambda: triton_fused_softmax_topk(logits16, 64),
        "supports k in",
    )
    raise_case(
        "router k zero",
        lambda: triton_fused_softmax_topk(logits16, 0),
        "supports k in",
    )
    raise_case(
        "router cols over 4096",
        lambda: triton_fused_softmax_topk(
            torch.randn(2, 4097, device=DEVICE, dtype=torch.float16), 4
        ),
        "[1, 4096]",
    )
    raise_case(
        "router non-integer k",
        lambda: triton_fused_softmax_topk(logits16, 2.5),
        "integer k",
    )

    print("== router cuda-graph capture replay ==")
    experts, topk = 128, 8
    logits_buf = torch.randn(batch, experts, generator=g).to(torch.float16).to(DEVICE)

    triton_fused_softmax_topk(logits_buf, topk)  # warm the compile BEFORE capture
    torch.cuda.synchronize()

    router_graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with torch.cuda.graph(router_graph):
            w_c, i_c = triton_fused_softmax_topk(logits_buf, topk)
    torch.cuda.current_stream().wait_stream(stream)

    ok = True
    for step in range(3):
        logits_new = torch.randn(batch, experts, generator=g).to(torch.float16).to(DEVICE)
        logits_buf.copy_(logits_new)
        router_graph.replay()
        torch.cuda.synchronize()
        ref_w, ref_i = eager_fused_softmax_topk_reference(logits_buf, topk)
        step_ok, detail = router_rows_match(w_c, i_c, ref_w, ref_i)
        ok &= step_ok
        print(f"    replay {step}: {'index-mapped match' if step_ok else detail}")
    check("router capture replay matches fresh eager reference", ok)

    print("== router sustained per-call timing (decode shape b16 e128 k8 fp16 logits) ==")
    router_kernel_us = timeit(lambda: triton_fused_softmax_topk(logits_buf, topk), 2000)
    router_eager_us = timeit(
        lambda: eager_fused_softmax_topk_reference(logits_buf, topk), 2000
    )
    check(
        "router timing reported",
        True,
        f"triton {router_kernel_us:.1f} us vs eager {router_eager_us:.1f} us "
        f"({router_eager_us / router_kernel_us:.2f}x) — per site "
        "(softmax+topk+cumsum+narrow+div chain vs 1 launch), host-launch inclusive",
    )
    router_kernel_gus = graph_timeit(lambda: triton_fused_softmax_topk(logits_buf, topk))
    router_eager_gus = graph_timeit(
        lambda: eager_fused_softmax_topk_reference(logits_buf, topk)
    )
    check(
        "router in-graph timing reported",
        True,
        f"triton {router_kernel_gus:.1f} us vs eager {router_eager_gus:.1f} us "
        f"({router_eager_gus / router_kernel_gus:.2f}x) — per site inside a captured "
        "CUDA graph (the serving decode context; no host dispatch)",
    )

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
