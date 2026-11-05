#!/usr/bin/env python3
"""Feasibility probe: capture one fleet decode step in a CUDA graph.

Answers, with measurements, whether the fleet decode step can be captured
and replayed faithfully:

  1. capture works on this model/backend (or names the blocker),
  2. replayed logits match eager twins (padded-shape bitwise + unpadded
     ambient-context argmax),
  3. the captured token stream matches the pure-eager stream (greedy),
  4. per-step wall time: eager run_model vs replay, plus the raw replay
     floor (graph alone, and with the input copies).

Mechanics: patches ``ModelRunner.run_model`` in-process. On the first
decode call it allocates static input buffers (input_ids/positions
``[B,1]``, slot_mapping/context_lens ``[B]``, block_tables ``[B, W_cap]``
with the ``-1`` tail the paged gather already clamps to block-0 garbage),
warms up eagerly, then captures ``model(input_ids, positions) +
compute_logits`` under ``torch.cuda.graph``. Every later decode call
copies the fresh per-step values into the static buffers and replays;
``context_lens_max`` is baked to the bucket bound ``W_cap * block_size``
— the decode mask (``k_index < lens``) tolerates the over-max, so real
per-row lengths stay dynamic in the ``context_lens`` tensor.

Usage:
    CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=8 python scripts/probe_cudagraph_decode.py \
        --axon synapse/models/qwen3/generic-qwen3.axon [--tokens 32]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axon", default="synapse/models/qwen3/generic-qwen3.axon")
    parser.add_argument("--checkpoint", default="models/qwen3")
    parser.add_argument("--tokens", type=int, default=32, help="decode steps per timed generation")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prompt", default="The future of AI is")
    args = parser.parse_args()

    import torch

    from server.engine import GenerateParams
    from server.server import _fleet_session
    from server.fleet.utils.context import get_context, set_context

    print(f"torch {torch.__version__} | {torch.cuda.get_device_name(0)}")
    session = _fleet_session(
        Path(args.axon), checkpoint_dir=args.checkpoint,
        dtype=args.dtype, device=args.device,
    )
    runner = session.engine.model_runner
    block_size = runner.block_size
    max_model_len = runner.config.max_model_len
    print(f"block_size={block_size} max_model_len={max_model_len} "
          f"-> capture bucket: batch=1, table_width=natural (re-capture on growth)")

    params = GenerateParams(max_new_tokens=args.tokens, temperature=0.0)

    # ── the capture/replay wrapper ────────────────────────────────────────
    state: dict = {
        "enabled": False, "graph": None, "warm": 0, "step": 0,
        "replay_ms": [], "copy_ms": [], "eager_ms": [], "capture_ms": None,
        "checks": [], "fallback": None, "capture_error": None,
        "recaptures": 0, "width": None,
    }
    orig_run_model = runner.run_model

    def forward_static(s):
        out = runner.model(s["ids"], positions=s["pos"])
        logits = runner.model.compute_logits(out)
        return logits.reshape(-1, logits.shape[-1])

    def capture(width: int, ctx, input_ids, positions) -> None:
        """Capture at table width ``width`` (the natural block-table width).

        Statics are seeded with the live step's values: the warmup and the
        post-capture replay execute real forwards, so the KV store writes
        the real token's k/v into the real slot (idempotent) and the step
        returns its correct logits.
        """
        ctx_bound = width * block_size
        s = {
            "ids": input_ids.view(1, 1).clone(),
            "pos": positions.view(1, 1).clone(),
            "slot": ctx.slot_mapping.clone(),
            "lens": ctx.context_lens.clone(),
            "bt": torch.full((1, width), -1, dtype=torch.int64,
                             device=ctx.block_tables.device),
            "width": width, "ctx_bound": ctx_bound,
        }
        s["bt"][:, : ctx.block_tables.shape[1]] = ctx.block_tables
        t1 = time.perf_counter()
        with torch.inference_mode():
            set_context(False, slot_mapping=s["slot"], context_lens=s["lens"],
                        block_tables=s["bt"], context_lens_max=ctx_bound)
            for _ in range(3):
                forward_static(s)  # warmup: kernels/autotune on capture shapes
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                s["logits"] = forward_static(s)
            graph.replay()
            torch.cuda.synchronize()
        state["graph"] = graph
        state["static"] = s
        state["width"] = width
        state["capture_ms"] = (time.perf_counter() - t1) * 1000

    def wrapped(input_ids, positions, is_prefill):
        if is_prefill or not state["enabled"]:
            t0 = time.perf_counter()
            result = orig_run_model(input_ids, positions, is_prefill)
            if not is_prefill:
                state["eager_ms"].append((time.perf_counter() - t0) * 1000)
            return result
        ctx = get_context()
        if input_ids.shape[0] != 1 or ctx.block_tables is None or state["fallback"]:
            return orig_run_model(input_ids, positions, is_prefill)
        w = ctx.block_tables.shape[1]
        if state["graph"] is None and state["capture_error"] is None:
            try:
                capture(w, ctx, input_ids, positions)
            except Exception as exc:  # capture blocked: name the blocker
                state["capture_error"] = f"{type(exc).__name__}: {exc}"
                state["graph"] = None
                return orig_run_model(input_ids, positions, is_prefill)
        elif w > state["width"] and state["capture_error"] is None:
            # sequence crossed a block boundary: re-capture at the new width
            try:
                capture(w, ctx, input_ids, positions)
                state["recaptures"] += 1
            except Exception as exc:
                state["capture_error"] = f"re-capture: {type(exc).__name__}: {exc}"
                state["graph"] = None
                return orig_run_model(input_ids, positions, is_prefill)
        if state["graph"] is None:
            return orig_run_model(input_ids, positions, is_prefill)
        s = state["static"]

        t0 = time.perf_counter()
        s["ids"].copy_(input_ids.view(1, 1))
        s["pos"].copy_(positions.view(1, 1))
        s["slot"].copy_(ctx.slot_mapping)
        s["lens"].copy_(ctx.context_lens)
        s["bt"][:, :w].copy_(ctx.block_tables)
        copy_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        # replay enqueues asynchronously (like eager); the engine's sampler
        # readback right after run() provides the per-step sync for both paths.
        state["graph"].replay()
        replay_ms = (time.perf_counter() - t1) * 1000
        state["copy_ms"].append(copy_ms)
        state["replay_ms"].append(replay_ms)

        step = state["step"]
        state["step"] += 1
        if step in (0, 1, 8, 16):
            with torch.inference_mode():
                # twin 1: eager on the SAME static (padded) shapes -> expect bitwise
                set_context(False, slot_mapping=s["slot"], context_lens=s["lens"],
                            block_tables=s["bt"], context_lens_max=s["ctx_bound"])
                lg_padded = forward_static(s)
                d_pad = (lg_padded.float() - s["logits"].float()).abs().max().item()
                # twin 2: eager on the ambient UNPADDED context -> semantic check
                set_context(False, slot_mapping=ctx.slot_mapping, context_lens=ctx.context_lens,
                            block_tables=ctx.block_tables, context_lens_max=None)
                lg_eager = orig_run_model(input_ids, positions, False)
                a1 = lg_padded.argmax(-1).tolist()
                a2 = lg_eager.argmax(-1).tolist()
                d_unpad = (lg_padded.float() - lg_eager.float()).abs().max().item()
            state["checks"].append({
                "step": step, "bitwise_padded": d_pad == 0.0, "max_diff_padded": d_pad,
                "argmax_unpadded_match": a1 == a2, "max_diff_unpadded": d_unpad,
            })
        return s["logits"]

    runner.run_model = wrapped

    def generate(tag: str) -> tuple[list[int], float]:
        t0 = time.perf_counter()
        ids = list(session.generate_ids(args.prompt, params))
        wall = time.perf_counter() - t0
        print(f"[{tag}] {len(ids)} tokens in {wall * 1000:.0f} ms "
              f"({len(ids) / wall:.1f} tok/s): {ids[:12]}{'...' if len(ids) > 12 else ''}")
        return ids, wall

    # ── run the phases ────────────────────────────────────────────────────
    generate("warmup (eager, discarded)")
    ids_eager, wall_eager = generate(f"eager baseline ({args.tokens} tokens)")

    state["enabled"] = True
    state["step"] = 0
    ids_graph, wall_graph1 = generate(f"captured (incl. capture) ({args.tokens} tokens)")
    state["replay_ms"].clear(); state["copy_ms"].clear(); state["step"] = 0
    ids_graph2, wall_graph2 = generate(f"captured steady-state ({args.tokens} tokens)")

    # raw replay floor on the last step's statics
    if state["graph"] is not None:
        graph = state["graph"]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            graph.replay()
        torch.cuda.synchronize()
        floor = (time.perf_counter() - t0) / 200 * 1000
        print(f"raw replay floor (no copies, same inputs): {floor:.2f} ms/replay")

    # ── verdict ───────────────────────────────────────────────────────────
    print("\n== verdict ==")
    if state["capture_error"]:
        print(f"CAPTURE FAILED: {state['capture_error']}")
    else:
        print(f"capture: OK in {state['capture_ms']:.0f} ms at natural width "
              f"{state['width']} block(s); re-captures during run: {state['recaptures']}")
    match1 = ids_graph == ids_eager
    match2 = ids_graph2 == ids_eager
    print(f"token stream vs eager: first={match1} steady={match2}")
    for c in state["checks"]:
        print(f"  step {c['step']}: padded-twin bitwise={c['bitwise_padded']} "
              f"max_diff={c['max_diff_padded']:.2e} | unpadded argmax_match="
              f"{c['argmax_unpadded_match']} max_diff={c['max_diff_unpadded']:.2e}")
    if state["fallback"]:
        print(f"fallback engaged: {state['fallback']}")
    if state["replay_ms"]:
        r = statistics.median(state["replay_ms"])
        e = statistics.median(state["eager_ms"]) if state["eager_ms"] else float("nan")
        c = statistics.median(state["copy_ms"])
        print(f"run_model wall/step: eager {e:.2f} ms -> replay {r:.2f} ms "
              f"(+copies {c:.2f} ms) = {e / r:.1f}x on the forward")
    print(f"end-to-end: eager {args.tokens / wall_eager:.1f} tok/s -> "
          f"captured steady {args.tokens / wall_graph2:.1f} tok/s")


if __name__ == "__main__":
    main()
