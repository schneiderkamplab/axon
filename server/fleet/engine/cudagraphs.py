# Bucketed CUDA-graph capture for the fleet decode step.
#
# The eager decode step is dispatch-bound: ~2600 kernel launches per step
# (Qwen3-0.6B, batch 1) with ~11 ms spent inside cudaLaunchKernel alone
# against ~8-10 ms of actual GPU work. Capturing the whole step — the
# generated model forward plus compute_logits — as one CUDA graph collapses
# that to a single replay (~0.5 ms CPU, GPU-bound thereafter); measured
# 2.8x end-to-end solo, larger under load.
#
# The capture is possible because every per-step dynamic is a device tensor:
# input_ids/positions/slot_mapping/context_lens/block_tables live in fixed
# static buffers that hold the step's values at replay time. On CUDA the
# runner stages them in ONE persistent pinned buffer and uploads it with a
# single non_blocking copy; the statics are then VIEWS of that device
# staging (matched by data_ptr identity), so a staged step replays with
# zero per-step device-side copies — the bucket padding was already written
# host-side. Tensors from outside the staging (foreign callers) fall back
# to per-field copies into the statics before replay. In both cases the
# paged decode mask
# (``k_index < lens``) tolerates an over-max ``context_lens_max`` — so the
# host-side scalar is BAKED at capture time to the bucket bound while real
# per-row lengths stay live in the ``context_lens`` tensor. Extra gathered
# KV columns are masked out per row, so a bucket wider than the current
# context is correct, just slightly more work.
#
# Backend-agnostic placement: this is a torch-RUNTIME capability gated on
# device support, not a backend branch in compiler layers. The artifact
# contract (ambient context singleton + engine-owned tensors) is unchanged;
# a backend with an equivalent graph-replay feature can hook the same
# runner seam. ``enforce_eager`` disables the cache; any capture failure
# disables it permanently for the process (loud, one line) and the engine
# degrades to the eager path it shipped with.
#
# Padding semantics (written HOST-side into the runner's pinned staging for
# staged steps; device-side into the statics for foreign callers):
# - batch padding: rows ``B_real..B_bucket`` point at ONE reserved scratch
#   block (the pool carries one extra physical block the block manager
#   never allocates). Their slot_mapping writes land in the scratch block,
#   their block tables read it, and ``context_lens=1`` keeps their
#   attention finite (they read the garbage k/v they just wrote); their
#   logits rows are sliced off before sampling.
# - width padding: real rows' table tails hold ``-1``, which the paged
#   gather already clamps to block 0 ("block-0 garbage"); the mask drops
#   those columns because a row's context never exceeds its table width.
# - capture warmup runs the REAL step's values: the KV store is idempotent
#   (same token, same slot, same k/v), so warming up and capturing during
#   a live step is safe and the step returns its correct logits.
from __future__ import annotations

import threading

import torch

from ..utils.context import get_context, set_context

__all__ = ["DecodeGraphCache", "BATCH_BUCKETS", "WIDTH_BUCKETS"]

BATCH_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
WIDTH_BUCKETS = (1, 2, 4, 8, 16, 32, 64)


def _bucket(value: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if value <= b:
            return b
    return value  # beyond the bucket table: use the exact size


class DecodeGraphCache:
    """Captures and replays the decode step per (batch bucket, width bucket).

    Owned by ``ModelRunner``; ``run`` replaces the eager decode forward.
    Prefill always runs eager (varlen shapes are unbounded).
    """

    def __init__(self, runner, *, max_graphs: int = 8):
        self.runner = runner
        self.model = runner.model
        self.block_size = runner.block_size
        self.scratch_block = runner.scratch_block
        self.scratch_slot = self.scratch_block * self.block_size
        # The runner's pinned+device decode staging (cuda), or None. When
        # present, the per-step statics are VIEWS of its device regions:
        # the runner writes this step's values (and the bucket padding)
        # host-side and uploads once, so replay needs no per-step copies.
        self.staging = runner.decode_staging
        self.max_graphs = max_graphs
        self._graphs: dict[tuple[int, int], dict] = {}
        self._order: list[tuple[int, int]] = []
        # Steps are serialized through the session adapter; the lock only
        # guards capture/replay against any future concurrent caller.
        self._lock = threading.Lock()
        self.disabled_reason: str | None = None

    # ── entry point ───────────────────────────────────────────────────────

    def run(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Replay (or capture-then-replay) the decode step for one batch.

        ``input_ids``/``positions`` are ``[B, 1]`` device int64; the ambient
        context carries this step's slot_mapping/context_lens/block_tables.
        Returns ``[B, V]`` logits (bucket padding sliced off).
        """
        with self._lock:
            if self.disabled_reason is not None:
                return self._eager(input_ids, positions)
            try:
                return self._run(input_ids, positions)
            except Exception as exc:
                # A failed replay would corrupt the step; fall back eagerly
                # for THIS step and disable the cache permanently — a graph
                # that captured but cannot replay is a hard contract breach.
                self.disabled_reason = f"{type(exc).__name__}: {exc}"
                self._graphs.clear()
                self._order.clear()
                print(f"fleet: decode CUDA-graph cache DISABLED after failure: {self.disabled_reason}")
                return self._eager(input_ids, positions)

    def _eager(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        logits = self.model.compute_logits(self.model(input_ids, positions=positions))
        return logits.reshape(-1, logits.shape[-1])

    def _run(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        ctx = get_context()
        b_real = input_ids.shape[0]
        w = ctx.block_tables.shape[1]
        b = _bucket(b_real, BATCH_BUCKETS)
        wb = _bucket(w, WIDTH_BUCKETS)
        entry = self._graphs.get((b, wb))
        if entry is None:
            entry = self._capture(b, wb, input_ids, positions, ctx)
        s = entry

        if not (
            input_ids.data_ptr() == s["ids"].data_ptr()
            and positions.data_ptr() == s["pos"].data_ptr()
            and ctx.slot_mapping.data_ptr() == s["slot"].data_ptr()
            and ctx.context_lens.data_ptr() == s["lens"].data_ptr()
            and ctx.block_tables.data_ptr() == s["bt"].data_ptr()
        ):
            # Foreign caller (tensors outside the runner's staging): copy
            # the step's values into the statics, padding exactly as
            # capture did. Staged steps skip this entirely: the statics
            # ARE the staging regions and the runner's single HtoD upload
            # has already settled the step's values on this stream.
            s["ids"][:b_real].copy_(input_ids)
            s["pos"][:b_real].copy_(positions)
            s["slot"][:b_real].copy_(ctx.slot_mapping)
            s["lens"][:b_real].copy_(ctx.context_lens)
            s["bt"][:b_real, :w].copy_(ctx.block_tables)
            if w < wb:
                s["bt"][:b_real, w:] = -1
            if b_real < b:
                # rows beyond the live batch stay parked on the scratch block
                s["ids"][b_real:] = 0
                s["pos"][b_real:] = 0
                s["slot"][b_real:] = self.scratch_slot
                s["lens"][b_real:] = 1
                s["bt"][b_real:] = self.scratch_block
        s["graph"].replay()
        return s["logits"][:b_real]

    # ── capture ───────────────────────────────────────────────────────────

    def _capture(self, b: int, wb: int, input_ids, positions, ctx) -> dict:
        b_real = input_ids.shape[0]
        w_real = ctx.block_tables.shape[1]
        device = ctx.block_tables.device
        ctx_bound = wb * self.block_size
        st = self.staging
        if st is not None and (
            input_ids.data_ptr() == st["ids2d"].data_ptr()
            and positions.data_ptr() == st["pos2d"].data_ptr()
            and ctx.slot_mapping.data_ptr() == st["slot"].data_ptr()
            and ctx.context_lens.data_ptr() == st["lens"].data_ptr()
            and ctx.block_tables.data_ptr() == st["bt"].data_ptr()
        ):
            # Statics ARE the runner's staging regions: the host has
            # already written this step's values, parked rows
            # b_real..b on the scratch block, and the -1 width tails.
            # The graph reads staging in place on every replay; staging
            # outlives every graph (runner-owned), so eviction is safe.
            s = {
                "ids": st["ids2d"][:b],
                "pos": st["pos2d"][:b],
                "slot": st["slot"][:b],
                "lens": st["lens"][:b],
                "bt": st["bt"][:b, :wb],
                "graph": None,
            }
        else:
            s = {
                "ids": torch.zeros((b, 1), dtype=torch.int64, device=device),
                "pos": torch.zeros((b, 1), dtype=torch.int64, device=device),
                "slot": torch.full((b,), self.scratch_slot, dtype=torch.int64, device=device),
                "lens": torch.ones((b,), dtype=torch.int64, device=device),
                "bt": torch.full((b, wb), self.scratch_block, dtype=torch.int64, device=device),
                "graph": None,
            }
            s["ids"][:b_real].copy_(input_ids)
            s["pos"][:b_real].copy_(positions)
            s["slot"][:b_real].copy_(ctx.slot_mapping)
            s["lens"][:b_real].copy_(ctx.context_lens)
            s["bt"][:b_real, :w_real].copy_(ctx.block_tables)
            s["bt"][:b_real, w_real:] = -1

        with torch.inference_mode():
            set_context(False, slot_mapping=s["slot"], context_lens=s["lens"],
                        block_tables=s["bt"], context_lens_max=ctx_bound)
            for _ in range(3):
                self._forward(s)  # warmup on capture shapes (idempotent KV store)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                s["logits"] = self._forward(s)
            graph.replay()  # the live step's result (statics hold its values)
            torch.cuda.synchronize()
        s["graph"] = graph

        if len(self._order) >= self.max_graphs:
            evict = self._order.pop(0)
            self._graphs.pop(evict, None)
        self._graphs[(b, wb)] = s
        self._order.append((b, wb))
        return s

    def _forward(self, s: dict) -> torch.Tensor:
        out = self.model(s["ids"], positions=s["pos"])
        logits = self.model.compute_logits(out)
        return logits.reshape(-1, logits.shape[-1])
