#!/usr/bin/env python3
"""Serving A/B probe for the neutral fused-op tier (stages 1+2+3).

Three configurations of the SAME fleet serving path (real checkpoint, fp16):

- ``baseline``: the fused-op registry emptied — plain add -> NN.rmsnorm,
  norm -> rope, swiglu, and router decompositions everywhere (what shipped
  before the fused-op tier),
- ``eager``: fusion active (``_fused_add_rmsnorm``,
  ``_fused_qk_norm_rope``, ``_fused_swiglu``, ``_fused_softmax_topk``),
  eager decomposition lowering (the parity point; same kernels, different
  graph shape),
- ``triton``: fusion active + the opt-in Triton fused-norm and
  fused-activation kernels.

Each run greedy-generates a fixed prompt set (parity hash), measures
aggregate decode throughput at batch 1 and batch 4, and profiles CUDA
kernel launches per decode step at batch 1. One process per configuration
(the engine's CUDA-graph pools do not free in-process); ``--compare`` runs
all three as subprocesses and writes ``summary.md`` + JSON under the log
directory (repo policy: run artifacts below ``log/<run-id>``).

Usage:
    CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=8 python scripts/probe_fused_ops.py \
        --compare [--log-dir log/fused_ops_stage3_run1] [--tokens 24]
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

PROMPTS = [
    "The capital of France is",
    "Write a haiku about rain.",
    "Explain fusion in one sentence:",
    "List three colors:",
]

AXON = REPO_ROOT / "synapse/models/qwen3/generic-qwen3.axon"
CHECKPOINT = REPO_ROOT / "models/qwen3"
SERVING_SPEC = "codegen2-torch:__torch_paged_attention"


def measure(config: str, tokens: int) -> dict:
    import torch
    from torch.profiler import ProfilerActivity, profile

    import synapse.axon.graph_ir.optimize as optimize_module
    from server.engine import GenerateParams
    from server.server import _fleet_session

    real_registry = optimize_module._NEUTRAL_FUSED_OPS_BY_TARGET
    optimize_module._NEUTRAL_FUSED_OPS_BY_TARGET = (
        real_registry if config != "baseline" else {}
    )
    try:
        # ONE session per process: each engine owns a multi-GiB KV pool and
        # CUDA-graph capture pools that do not free for a successor.
        session = _fleet_session(
            AXON,
            checkpoint_dir=str(CHECKPOINT),
            dtype="float16",
            device="cuda",
            kv_kernel="torch",
            norm_kernel="triton" if config == "triton" else "torch",
            act_kernel="triton" if config == "triton" else "torch",
            backend_intrinsics=SERVING_SPEC,
        )
    finally:
        optimize_module._NEUTRAL_FUSED_OPS_BY_TARGET = real_registry

    params = GenerateParams(max_new_tokens=tokens, temperature=0.0)

    def run_batch(batch: int) -> tuple[str, float]:
        outputs: list[str] = [""] * batch
        prompts = [PROMPTS[i % len(PROMPTS)] for i in range(batch)]

        def run(i: int, prompt: str) -> None:
            outputs[i] = "".join(session.generate(prompt, params))

        start = time.perf_counter()
        threads = [threading.Thread(target=run, args=(i, p)) for i, p in enumerate(prompts)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - start
        digest = hashlib.sha256("\n".join(outputs).encode()).hexdigest()[:16]
        return digest, wall

    try:
        result: dict = {"config": config, "tokens": tokens}
        run_batch(1)  # warmup (compile caches, capture buckets, allocator pools)
        digest, wall_b1 = run_batch(1)
        result["parity_sha"] = digest
        result["batch1_tok_s"] = tokens / wall_b1
        _digest, wall_b4 = run_batch(4)
        result["batch4_tok_s"] = 4 * tokens / wall_b4
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            _digest, wall_prof = run_batch(1)
        events = prof.key_averages()
        launches = sum(
            e.count for e in events if e.device_type == torch.autograd.DeviceType.CUDA
        )
        result["launches_per_step_b1"] = launches / tokens
        result["profiled_batch1_tok_s"] = tokens / wall_prof
        return result
    finally:
        del session
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=["baseline", "eager", "triton"])
    parser.add_argument("--compare", action="store_true", help="run all three configs and write summary.md")
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--log-dir", default=None, help="output dir for --compare (default log/fused_ops)")
    args = parser.parse_args()

    if args.compare:
        log_dir = Path(args.log_dir or "log/fused_ops")
        log_dir.mkdir(parents=True, exist_ok=True)
        results = []
        for config in ("baseline", "eager", "triton"):
            print(f"=== {config} ===", flush=True)
            subprocess.run(
                [
                    sys.executable, __file__,
                    "--config", config,
                    "--tokens", str(args.tokens),
                    "--log-dir", str(log_dir),
                ],
                check=True,
                cwd=REPO_ROOT,
            )
            results.append(json.loads((log_dir / f"{config}.json").read_text()))
        _write_summary(log_dir, results)
        return

    assert args.config is not None
    result = measure(args.config, args.tokens)
    out = Path(args.log_dir or "log/fused_ops") / f"{args.config}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def _write_summary(log_dir: Path, results: list[dict]) -> None:
    by_config = {r["config"]: r for r in results}
    hashes = {config: by_config[config]["parity_sha"] for config in ("baseline", "eager", "triton")}
    parity_ok = len(set(hashes.values())) == 1
    b1 = {config: by_config[config]["batch1_tok_s"] for config in by_config}
    b4 = {config: by_config[config]["batch4_tok_s"] for config in by_config}
    launches = {config: by_config[config]["launches_per_step_b1"] for config in by_config}
    base_b1, base_launches = b1["baseline"], launches["baseline"]

    lines = [
        "# Neutral fused-op tier (stages 1+2+3): serving A/B (qwen3-0.6B fp16, fleet engine)",
        "",
        f"Greedy parity across configurations: {'IDENTICAL' if parity_ok else 'DIFFERS'} "
        f"(sha {hashes['baseline']}/{hashes['eager']}/{hashes['triton']})",
        "",
        "| config | batch1 tok/s | batch4 tok/s | launches/step (b1) |",
        "|---|---|---|---|",
    ]
    for config in ("baseline", "eager", "triton"):
        lines.append(
            f"| {config} | {b1[config]:.0f} | {b4[config]:.0f} | {launches[config]:.0f} |"
        )
    lines += [
        "",
        f"- eager vs baseline: batch1 {b1['eager'] / base_b1:.2f}x, "
        f"launches {launches['eager'] - base_launches:+.0f}/step",
        f"- triton vs baseline: batch1 {b1['triton'] / base_b1:.2f}x, "
        f"launches {launches['triton'] - base_launches:+.0f}/step",
        "",
        "Aggregate decode throughput includes prefill and the engine's batching; "
        "launch counts are per decode step at batch 1 over the profiled window.",
    ]
    (log_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {log_dir / 'summary.md'}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
