#!/usr/bin/env python3
"""Profile the fleet decode step: where does the per-step time go?

Runs one warmup generation, then profiles a second one with torch.profiler
and reports: wall time per step, CUDA kernel launch counts, and the top
CPU/CUDA operators by time. Reads batch size and prompt count from --batch
(drives that many concurrent sequences through the engine in-process).

Usage:
    CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=8 python scripts/profile_fleet_step.py \
        --axon synapse/models/qwen3/generic-qwen3.axon --batch 1 [--tokens 16]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axon", default="synapse/models/qwen3/generic-qwen3.axon")
    parser.add_argument("--checkpoint", default="models/qwen3")
    parser.add_argument("--batch", type=int, default=1, help="concurrent sequences to drive")
    parser.add_argument("--tokens", type=int, default=16, help="decode steps to profile")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--kv-kernel", default=None, choices=["torch", "metal", "triton"],
                        help="decode-attention kernel over the paged pool (default torch)")
    parser.add_argument("--norm-kernel", default=None, choices=["torch", "triton"],
                        help="kernel for the fused residual-add+rmsnorm sites (default torch)")
    parser.add_argument("--act-kernel", default=None, choices=["torch", "triton"],
                        help="kernel for the fused swiglu + MoE-router sites (default torch)")
    parser.add_argument("--cache-kernel", default=None, choices=["torch", "triton"],
                        help="kernel for the K/V store stage (default torch)")
    parser.add_argument("--intrinsics", default=None,
                        help="graph backend intrinsics spec (e.g. 'codegen2-torch:*,__torch_paged_attention'; default: paged attention only)")
    args = parser.parse_args()

    import torch
    from server.engine import GenerateParams
    from server.server import _fleet_session

    session = _fleet_session(
        Path(args.axon),
        checkpoint_dir=args.checkpoint,
        dtype=args.dtype,
        device=args.device,
        kv_kernel=args.kv_kernel,
        norm_kernel=args.norm_kernel,
        act_kernel=args.act_kernel,
        cache_kernel=args.cache_kernel,
        backend_intrinsics=args.intrinsics,
    )
    params = GenerateParams(max_new_tokens=args.tokens, temperature=0.0)

    # Drive `batch` sequences concurrently in-process (threads, like HTTP would).
    import threading

    def run(prompt: str) -> None:
        list(session.generate(prompt, params))

    def run_batch() -> float:
        prompts = [f"Prompt number {i} asks about the future of AI." for i in range(args.batch)]
        start = time.perf_counter()
        threads = [threading.Thread(target=run, args=(p,)) for p in prompts]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return time.perf_counter() - start

    run_batch()  # warmup (compile caches, allocator pools, cudnn autotune)
    warm = run_batch()
    steps = args.tokens
    print(f"warm run: {warm * 1000:.0f} ms total -> {warm / steps * 1000:.1f} ms/step "
          f"({args.batch * args.tokens / warm:.0f} tok/s aggregate)")

    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        wall = run_batch()
    print(f"profiled run: {wall * 1000:.0f} ms total -> {wall / steps * 1000:.1f} ms/step "
          f"({args.batch * args.tokens / wall:.0f} tok/s aggregate)")

    events = prof.key_averages()
    cuda_kernels = [e for e in events if e.device_type == torch.autograd.DeviceType.CUDA]
    total_launches = sum(e.count for e in cuda_kernels)
    per_step = total_launches / (args.batch and steps) / max(1, args.batch)
    print(f"\nCUDA kernel launches: {total_launches} total "
          f"(~{total_launches / steps:.0f} per decode step at batch {args.batch})")

    def device_time(event) -> float:
        for attr in ("device_time_total", "cuda_time_total"):
            value = getattr(event, attr, None)
            if value:
                return value
        return 0.0

    print("\n== top 14 by device (CUDA) time ==")
    top_cuda = sorted((e for e in events if device_time(e) > 0), key=lambda e: -device_time(e))[:14]
    print(f"{'name':<58}{'count':>8}{'dev ms':>10}{'cpu ms':>9}")
    for e in top_cuda:
        name = e.key if len(e.key) <= 57 else e.key[:54] + "..."
        print(f"{name:<58}{e.count:>8}{device_time(e) / 1000:>10.1f}{e.cpu_time_total / 1000:>9.1f}")

    print("\n== top 14 by CPU total (includes dispatch overhead) ==")
    top_cpu = sorted(events, key=lambda e: -e.cpu_time_total)[:14]
    print(f"{'name':<58}{'count':>8}{'cpu ms':>9}{'dev ms':>10}")
    for e in top_cpu:
        name = e.key if len(e.key) <= 57 else e.key[:54] + "..."
        print(f"{name:<58}{e.count:>8}{e.cpu_time_total / 1000:>9.1f}{device_time(e) / 1000:>10.1f}")


if __name__ == "__main__":
    main()
