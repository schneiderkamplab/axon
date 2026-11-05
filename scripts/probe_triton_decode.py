"""Correctness + capture probe for the opt-in Triton paged-decode kernel.

Matrix-compares ``triton_decode_paged_sdpa`` against the composed
``decode_paged_sdpa`` reference over geometries, block sizes, dtypes, and
over-declared inputs (``-1``-padded block tables, an over-max
``context_lens_max``, scratch-parked rows over a garbage block), then proves
CUDA-graph capture replays the kernel faithfully when ``context_lens``
change between replays (the engine's decode-capture pattern). Ends with
sustained per-call timings kernel vs composed.

Prints one PASS/FAIL line per check; exit code 0 only if everything passes.
Run on a CUDA device, e.g. CUDA_VISIBLE_DEVICES=2 python scripts/probe_triton_decode.py
"""

import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch

from synapse.axon.codegen2_torch.paged_attention import (
    decode_paged_sdpa,
    triton_decode_paged_sdpa,
)

DEVICE = torch.device("cuda")
FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


def build_case(
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int,
    lens: list[int],
    dtype: torch.dtype,
    seed: int,
    extra_pad_blocks: int = 0,
    garbage_scratch: bool = False,
):
    """Random paged pool + tables mirroring the engine's metadata contract.

    Rows own ``ceil(len/block_size)`` distinct blocks; table tails are ``-1``
    (plus ``extra_pad_blocks`` whole extra columns of ``-1`` to over-declare
    width). With ``garbage_scratch``, rows with ``len == 1`` are parked on one
    shared scratch block filled with large finite junk, like the engine's
    batch-padding scratch block.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    needed = [math.ceil(L / block_size) for L in lens]
    max_blocks = max(needed) + extra_pad_blocks
    num_pool_blocks = sum(needed) + 4 + (1 if garbage_scratch else 0)
    scratch_block = num_pool_blocks - 1 if garbage_scratch else None

    tables = torch.full((batch, max_blocks), -1, dtype=torch.int64)
    next_block = 0
    for row, (n, L) in enumerate(zip(needed, lens)):
        if garbage_scratch and L == 1:
            tables[row, 0] = scratch_block
            continue
        blocks = torch.arange(next_block, next_block + n)
        next_block += n
        tables[row, :n] = blocks

    k_cache = torch.randn(
        num_pool_blocks, block_size, num_kv_heads, head_dim, generator=g
    ).to(dtype)
    v_cache = torch.randn(
        num_pool_blocks, block_size, num_kv_heads, head_dim, generator=g
    ).to(dtype)
    if garbage_scratch:
        k_cache[scratch_block] = 100.0
        v_cache[scratch_block] = -100.0
    q = torch.randn(batch, num_heads, head_dim, generator=g).to(dtype)

    tables = tables.to(DEVICE)
    context_lens = torch.tensor(lens, dtype=torch.int64, device=DEVICE)
    return (
        q.to(DEVICE),
        k_cache.to(DEVICE),
        v_cache.to(DEVICE),
        tables,
        context_lens,
    )


def compare(
    name: str,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    lens: list[int],
    dtype: torch.dtype,
    block_size: int,
    seed: int,
    extra_pad_blocks: int = 0,
    over_max: int = 0,
    garbage_scratch: bool = False,
) -> None:
    q, k_cache, v_cache, tables, context_lens = build_case(
        len(lens), num_heads, num_kv_heads, head_dim, block_size, lens, dtype,
        seed, extra_pad_blocks, garbage_scratch,
    )
    true_max = max(lens)
    kwargs = dict(
        num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
        context_lens=context_lens, block_tables=tables,
    )
    ref = decode_paged_sdpa(q, k_cache, v_cache, **kwargs)
    got = triton_decode_paged_sdpa(q, k_cache, v_cache, **kwargs)
    diff = (got - ref).abs().max().item()

    # The kernel must be bit-identical regardless of the baked upper bound.
    got_over = triton_decode_paged_sdpa(
        q, k_cache, v_cache, **kwargs, context_lens_max=true_max + over_max
    )
    bound_invariant = torch.equal(got, got_over)

    if dtype == torch.float16:
        tol, tol_txt = 5e-3, "5e-3"
    else:
        tol, tol_txt = 2e-4, "2e-4"
    ok = diff <= tol and bound_invariant
    check(
        f"{name} [{dtype}] bs={block_size} b={len(lens)} "
        f"heads={num_heads}/{num_kv_heads} d={head_dim}",
        ok,
        f"max|triton-composed|={diff:.2e} tol={tol_txt}, "
        f"bound-invariant={bound_invariant}",
    )


def capture_replay_check() -> None:
    """Capture the kernel in a CUDA graph; replay with mutated context_lens."""
    lens_a = [7, 256, 130, 1]
    lens_b = [300, 33, 1, 511]
    assert max(lens_b) <= 2 * 256  # stays inside the captured table width
    q, k_cache, v_cache, tables, lens = build_case(
        4, 16, 8, 128, 256, lens_a, torch.float16, seed=77,
        extra_pad_blocks=1, garbage_scratch=True,
    )
    kwargs = dict(
        num_heads=16, num_kv_heads=8, head_dim=128,
        context_lens=lens, block_tables=tables,
    )

    def step():
        return triton_decode_paged_sdpa(q, k_cache, v_cache, **kwargs)

    step()  # eager JIT warmup outside any capture
    scratch = torch.cuda.Stream()
    scratch.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(scratch):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(scratch)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_static = step()

    # Replay 1: the captured lens values; must equal a fresh eager run.
    graph.replay()
    torch.cuda.synchronize()
    eager_a = step()
    d_a = (out_static - eager_a).abs().max().item()

    # Replay 2: mutate context_lens in place (the engine's per-step update)
    # and replay again; must equal eager on the new values.
    lens.copy_(torch.tensor(lens_b, dtype=torch.int64, device=DEVICE))
    graph.replay()
    torch.cuda.synchronize()
    eager_b = step()
    d_b = (out_static - eager_b).abs().max().item()

    check(
        "cuda-graph capture replays triton kernel (static lens)",
        d_a <= 5e-3, f"max|replay-eager|={d_a:.2e}",
    )
    check(
        "cuda-graph replay follows mutated context_lens",
        d_b <= 5e-3, f"max|replay-eager|={d_b:.2e}",
    )


def time_kernel() -> None:
    """Sustained per-call latency: composed vs triton (3 rounds x 200 calls)."""
    print("\ntiming (fp16, qwen3-like 16q/8kv heads, head_dim 128, block_size 256):")
    for batch, ctx in ((1, 256), (1, 2048), (8, 1024), (16, 2048)):
        lens = [ctx] * batch
        q, k_cache, v_cache, tables, context_lens = build_case(
            batch, 16, 8, 128, 256, lens, torch.float16, seed=5,
        )
        kwargs = dict(
            num_heads=16, num_kv_heads=8, head_dim=128,
            context_lens=context_lens, block_tables=tables,
        )
        rows = []
        for label, fn in (
            ("composed", lambda: decode_paged_sdpa(q, k_cache, v_cache, **kwargs)),
            ("triton  ", lambda: triton_decode_paged_sdpa(q, k_cache, v_cache, **kwargs)),
        ):
            for _ in range(20):
                fn()
            torch.cuda.synchronize()
            best = float("inf")
            for _ in range(3):
                t0 = time.perf_counter()
                for _ in range(200):
                    fn()
                torch.cuda.synchronize()
                best = min(best, (time.perf_counter() - t0) / 200)
            rows.append(f"{label} {best * 1e6:7.1f} µs/call")
        print(f"  b={batch:2d} ctx={ctx:5d}: " + " | ".join(rows))


def main() -> None:
    print(f"torch {torch.__version__}, device {torch.cuda.get_device_name()}")
    for dtype in (torch.float16, torch.float32):
        # Fleet-realistic: block_size 256, qwen3 geometry, mixed lens.
        compare("mixed lens", 16, 8, 128, [1, 5, 255, 256, 257, 1000, 1023, 1024],
                dtype, 256, seed=1)
        # Block-boundary-heavy + over-declared width and bound.
        compare("boundary+overdecl", 16, 8, 128, [256, 512, 768, 511],
                dtype, 256, seed=2, extra_pad_blocks=2, over_max=37)
        # Solo row.
        compare("solo", 16, 8, 128, [1], dtype, 256, seed=3, over_max=255)
        # GQA ratio 1 and 4, other head dims.
        compare("mha d64", 16, 16, 64, [3, 300, 700], dtype, 256, seed=4)
        compare("gqa4 d64", 8, 2, 64, [17, 33, 64], dtype, 256, seed=5)
        # Non-power-of-two block size (multiple of 16).
        compare("bs48", 16, 8, 128, [1, 47, 48, 49, 100], dtype, 48, seed=6)
        # Scratch-parked rows over a garbage block (batch-padding pattern).
        compare("parked rows", 16, 8, 128, [1, 1, 300, 1, 512, 1],
                dtype, 256, seed=7, garbage_scratch=True)
        # Every row parked (fully padded batch).
        compare("all parked", 16, 8, 128, [1, 1, 1, 1], dtype, 256, seed=8,
                garbage_scratch=True)

    print()
    capture_replay_check()
    time_kernel()

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
