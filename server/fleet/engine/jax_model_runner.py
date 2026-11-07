# Fleet model runner for Axon-generated JAX serving artifacts.
#
# Same scheduler seam as ``ModelRunner`` (``run(seqs, is_prefill) -> tokens``,
# ``prepare_*`` batching, block-table slot arithmetic), but the model is a
# codegen2-jax serving artifact and the runtime conventions differ where jit
# forces them:
#
# - the paged pool is a FUNCTIONAL jnp value threaded through ``forward``
#   explicitly (a jit-traced function cannot read ambient context globals),
#   so every step passes (kv_pool, block_tables, context_lens, slot_mapping,
#   positions) and rebinds the returned pool. The jit boundary DONATES the
#   pool (the artifact's contract): the input buffer is consumed by the call
#   and the output aliases it, so the pool costs one copy of device memory,
#   not two — ``self.kv_pool`` must never be reused after a forward, only
#   rebound from ``new_kv`` (this runner does exactly that);
# - all metadata crosses the jit boundary as int32 arrays;
# - decode runs bucketed ``[B, 1]`` jit calls (one compile per bucket pair)
#   instead of CUDA-graph replay; padded rows park on the reserved
#   scratch block exactly like the torch graph path (ids 0, position 0,
#   context_len 1, scratch table/slot — the kernel's uniform mask keeps no
#   row fully masked);
# - the pipelined decode scheduler runs on this runner too
#   (``stage_booking``/``launch_booked`` mirror the torch seam; the pool
#   threading makes the in-flight step's output the next launch's input,
#   which the stream orders correctly without any event beyond the resolve
#   gate).
# - prefill runs one sequence at a time (``[1, S]``): the jax kernel's
#   uniform per-row mask addresses keys by absolute position, which a packed
#   varlen ``[1, N]`` row (the torch prefill shape) cannot express per row.
#   The scheduler's token budget still batches scheduling; this runner fans
#   the batch out per sequence.
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..config import Config
from ..layers.jax_sampler import JaxSampler
from .cudagraphs import BATCH_BUCKETS, WIDTH_BUCKETS, _bucket
from .sequence import Sequence, SequenceStatus

__all__ = ["JaxModelRunner"]


def _enable_persistent_compile_cache() -> None:
    """Cache XLA compilations across server restarts.

    Every jit shape is a seconds-long compile on first use; the serving
    protocol starts a fresh server per measured run, and without this cache
    each start pays the whole decode/prefill compile matrix again — the
    misses that land after the listener opens show up directly as benchmark
    latency. Set ``AXON_JAX_COMPILE_CACHE=off`` to disable (jax's own
    ``JAX_COMPILATION_CACHE_DIR`` environment variable overrides the
    location).
    """
    if os.environ.get("AXON_JAX_COMPILE_CACHE", "").lower() == "off":
        return
    if os.environ.get("JAX_COMPILATION_CACHE_DIR", ""):
        cache_dir = Path(os.environ["JAX_COMPILATION_CACHE_DIR"])
    else:
        cache_dir = Path.home() / ".cache" / "axon" / "jax-compile"
    cache_dir.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_enable_compilation_cache", True)
    jax.config.update("jax_compilation_cache_dir", str(cache_dir))
    # Default is 1.0 s: anything cheaper wouldn't be cached, and the small
    # shape compiles (sub-second) are exactly the ones that recur.
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.1)


_enable_persistent_compile_cache()

# Prefill sequence-length buckets: every distinct [1, S] shape is a fresh XLA
# compile, so scheduled prefill pads up to the next bucket (padded token
# slots park on the scratch block exactly like decode-bucket padding). The
# table bounds compile count for the common short-prompt regime; beyond it
# _bucket falls through to the exact size (a 700-token prompt pads to 1024,
# a 5000-token one compiles exactly rather than padding to 8192).
PREFILL_LENGTH_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)


class _JaxEvent:
    """The pipelined scheduler's resolve gate (torch-event shape).

    ``LLMEngine._collect_inflight`` calls ``event.synchronize()`` once per
    tick and then reads ``out[:n].tolist()``; for the jax runner the event
    is the step's token array itself — blocking on it proves the whole step
    (KV writes included) completed, which is what the resolve's deferred
    deallocations rely on.
    """

    __slots__ = ("_array",)

    def __init__(self, array: Any) -> None:
        self._array = array

    def synchronize(self) -> None:
        jax.block_until_ready(self._array)


class JaxModelRunner:
    """Scheduler seam for a codegen2-jax serving artifact."""

    def __init__(self, config: Config, model: Any) -> None:
        self.config = config
        self.block_size = config.kvcache_block_size
        self.model = model
        self.sampler = JaxSampler()
        # Fused greedy decode step (forward + head + argmax in one jit
        # dispatch); built lazily on the first greedy decode or warmup.
        self._decode_step: Any = None
        self.allocate_kv_cache()

    # ── pool ────────────────────────────────────────────────────────────────

    def allocate_kv_cache(self) -> None:
        config = self.config
        hf_config = config.hf_config
        # Pool dtype follows the model's COMPUTE dtype (see ModelRunner):
        # attention composes q/k/v (model dtype) with pool reads (pool dtype)
        # inside one kernel, so a mismatch is rejected at the first request.
        # The jax artifact holds its weights in ``_flat_tensors``.
        flat = getattr(self.model, "_flat_tensors", None) or {}
        weight = next((t for t in flat.values() if hasattr(t, "dtype")), None)
        if weight is None:
            raise ValueError(
                "the jax serving artifact exposes no parameter arrays "
                "(_flat_tensors is empty); the pool dtype cannot follow the "
                "model compute dtype"
            )
        self.pool_dtype = weight.dtype
        num_kv_heads = hf_config.num_key_value_heads
        head_dim = (
            getattr(hf_config, "head_dim", None)
            or hf_config.hidden_size // hf_config.num_attention_heads
        )
        if config.num_kvcache_blocks < 0:
            config.num_kvcache_blocks = self._autosize_num_blocks(
                hf_config.num_hidden_layers, num_kv_heads, head_dim
            )
        assert config.num_kvcache_blocks > 0
        # One extra physical block for decode bucket padding: padded rows'
        # slot writes and block-table entries point at it. The block manager
        # manages exactly num_kvcache_blocks ids, so it can never hand the
        # scratch block to a real sequence. (JAX decode always pads to
        # bucket shapes — there is no eager unpadded decode path.)
        self.num_blocks = config.num_kvcache_blocks
        self.scratch_block = config.num_kvcache_blocks
        self.scratch_slot = self.scratch_block * self.block_size
        self.kv_pool = jnp.zeros(
            (
                2,
                hf_config.num_hidden_layers,
                config.num_kvcache_blocks + 1,
                self.block_size,
                num_kv_heads,
                head_dim,
            ),
            dtype=self.pool_dtype,
        )
        print(
            f"fleet(jax): KV pool {config.num_kvcache_blocks + 1} blocks x "
            f"{self.block_size} tokens, {self.pool_dtype} "
            f"[2, {hf_config.num_hidden_layers}, {config.num_kvcache_blocks + 1}, "
            f"{self.block_size}, {num_kv_heads}, {head_dim}]; block "
            f"{self.scratch_block} reserved for decode-bucket padding"
        )

    def _autosize_num_blocks(
        self, num_layers: int, num_kv_heads: int, head_dim: int
    ) -> int:
        """Size the pool from device memory (see ModelRunner._autosize_num_blocks)."""
        bytes_per_block = (
            num_layers * 2 * num_kv_heads * head_dim * self.block_size * self.pool_dtype.itemsize
        )
        fraction = self.config.pool_memory_fraction
        budget = _jax_device_memory_budget()
        weights = sum(int(t.nbytes) for t in self.model._flat_tensors.values())
        pool_bytes = int(budget * fraction) - weights
        memory_blocks = pool_bytes // bytes_per_block
        floor_blocks = -(-self.config.max_model_len // self.block_size)
        if memory_blocks < floor_blocks:
            raise ValueError(
                f"device has no room for even one max-length sequence: "
                f"pool budget {pool_bytes / 2**30:.2f} GiB ({fraction:.0%} of "
                f"{budget / 2**30:.2f} GiB minus {weights / 2**30:.2f} GiB weights) "
                f"holds {memory_blocks} blocks of {bytes_per_block / 2**20:.1f} MiB, "
                f"but max_model_len {self.config.max_model_len} needs {floor_blocks}; "
                "lower --max-model-len or pass --num-kvcache-blocks"
            )
        worst_case = floor_blocks * self.config.max_num_seqs
        blocks = max(floor_blocks, min(worst_case, memory_blocks))
        print(
            f"fleet(jax): KV pool autosized to {blocks} blocks "
            f"({blocks * bytes_per_block / 2**30:.2f} GiB): "
            f"{fraction:.0%} of {budget / 2**30:.1f} GiB device budget "
            f"minus {weights / 2**30:.2f} GiB weights; floor {floor_blocks} blocks "
            f"(one max-length sequence), worst case {worst_case} blocks "
            f"({self.config.max_num_seqs} sequences x {self.config.max_model_len} tokens)"
        )
        return blocks

    # ── batching ────────────────────────────────────────────────────────────

    def _prepare_sample(self, seqs: list[Sequence]) -> dict[str, Any]:
        """Per-row sampling params + host-side flags (see ModelRunner.prepare_sample)."""
        temperatures = [seq.temperature for seq in seqs]
        top_ks = [seq.top_k or 0 for seq in seqs]
        top_ps = [seq.top_p if seq.top_p is not None else 1.0 for seq in seqs]
        return {
            "temperatures": np.asarray(temperatures, dtype=np.float32),
            "top_ks": np.asarray(top_ks, dtype=np.int32),
            "top_ps": np.asarray(top_ps, dtype=np.float32),
            "all_greedy": all(temperature <= 0.0 for temperature in temperatures),
            "any_greedy": any(temperature <= 0.0 for temperature in temperatures),
            "all_topk_disabled": all(top_k <= 0 for top_k in top_ks),
            "all_topp_disabled": all(top_p >= 1.0 for top_p in top_ps),
        }

    def _decode_width(self, seqs: list[Sequence]) -> int:
        return _bucket(max(len(seq.block_table) for seq in seqs), WIDTH_BUCKETS)

    def _prepare_decode(self, seqs: list[Sequence]) -> dict[str, Any]:
        """Bucket-padded decode metadata: [B, 1] ids/positions + int32 state arrays.

        Mirrors the torch graph staging's padding: rows beyond the live batch
        park on the reserved scratch block, every live row's table pads to
        the width bucket with -1 (gathered garbage is masked by
        context_lens). The returned batch is the full bucket; the caller
        samples and keeps only the live rows.
        """
        n = len(seqs)
        b = _bucket(n, BATCH_BUCKETS)
        w = self._decode_width(seqs)
        ids = np.zeros((b, 1), dtype=np.int32)
        pos = np.zeros((b, 1), dtype=np.int32)
        slot = np.zeros((b,), dtype=np.int32)
        lens = np.ones((b,), dtype=np.int32)
        bt = np.full((b, w), -1, dtype=np.int32)
        for i, seq in enumerate(seqs):
            ids[i, 0] = seq.last_token
            pos[i, 0] = len(seq) - 1
            lens[i] = len(seq)
            slot[i] = seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1
            bt[i, : len(seq.block_table)] = seq.block_table
        if n < b:
            # Parked rows: scratch block/slot, context_len 1 (one live key —
            # the uniform mask never faces a fully-masked row).
            bt[n:, :] = self.scratch_block
            slot[n:] = self.scratch_slot
        return {
            "input_ids": jnp.asarray(ids),
            "positions": jnp.asarray(pos),
            "kv_pool": self.kv_pool,
            "block_tables": jnp.asarray(bt),
            "context_lens": jnp.asarray(lens),
            "slot_mapping": jnp.asarray(slot),
            "live": n,
        }

    def _prepare_prefill_seq(self, seq: Sequence) -> dict[str, Any]:
        """One sequence's prefill state: [1, S_bucket] ids/positions + int32 state arrays.

        The slot walk mirrors ``ModelRunner.prepare_prefill`` for the
        scheduled range ``[num_cached_tokens, +num_scheduled_tokens)``;
        ``context_lens`` counts the tokens stored after this step (the
        kernel's mask bound). The length bucket pads the row: padded token
        slots park on the scratch block and padded ids/positions are 0, so
        every padded row computes identical (garbage, discarded) outputs —
        the same argument that keeps decode-bucket padding safe. The sample
        row is ``live - 1``, not ``-1``.
        """
        if not seq.block_table:
            raise ValueError(
                f"sequence {seq.seq_id} is scheduled for prefill with an empty "
                "block table; the paged runtime cannot store its K/V"
            )
        start = seq.num_cached_tokens
        end = start + seq.num_scheduled_tokens
        n = end - start
        s = _bucket(n, PREFILL_LENGTH_BUCKETS)
        ids = np.zeros((1, s), dtype=np.int32)
        pos = np.zeros((1, s), dtype=np.int32)
        ids[0, :n] = seq[start:end]
        pos[0, :n] = np.arange(start, end, dtype=np.int32)
        slots: list[int] = []
        start_block = start // self.block_size
        end_block = (end + self.block_size - 1) // self.block_size
        for i in range(start_block, end_block):
            slot_start = seq.block_table[i] * self.block_size
            if i == start_block:
                slot_start += start % self.block_size
            if i != end_block - 1:
                slot_end = seq.block_table[i] * self.block_size + self.block_size
            else:
                slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
            slots.extend(range(slot_start, slot_end))
        if len(slots) != n:
            raise RuntimeError(
                f"prefill slot walk produced {len(slots)} slots for {n} "
                f"scheduled tokens (sequence {seq.seq_id}); runner/scheduler "
                "contract breach"
            )
        slots.extend([self.scratch_slot] * (s - n))
        w = _bucket(len(seq.block_table), WIDTH_BUCKETS)
        bt = np.full((1, w), -1, dtype=np.int32)
        bt[0, : len(seq.block_table)] = seq.block_table
        return {
            "input_ids": jnp.asarray(ids),
            "positions": jnp.asarray(pos),
            "kv_pool": self.kv_pool,
            "block_tables": jnp.asarray(bt),
            "context_lens": jnp.asarray(np.asarray([end], dtype=np.int32)),
            "slot_mapping": jnp.asarray(np.asarray(slots, dtype=np.int32)),
            "live": n,
        }

    # ── forward ─────────────────────────────────────────────────────────────

    def run_model(self, state: dict[str, Any], *, sample_last_live: bool = False) -> jax.Array:
        """One jit'd forward step; rebinds the functional pool.

        Returns logits ``[B, V]`` (one row per input row; padded rows carry
        garbage the caller discards). ``sample_last_live`` slices the hidden
        state to the last LIVE row before the head: prefill sampling only
        ever reads that row, and the vocab matmul over the whole padded
        length would add real prefill FLOPs for rows that are discarded
        (the torch runner gathers ``sample_rows`` from full ``[N, V]``
        logits; here the slice happens before the head instead).
        """
        result = self.model.forward(
            input_ids=state["input_ids"],
            positions=state["positions"],
            kv_pool=state["kv_pool"],
            block_tables=state["block_tables"],
            context_lens=state["context_lens"],
            slot_mapping=state["slot_mapping"],
        )
        self.kv_pool = result["new_kv"]
        hidden = result["hidden"]
        if sample_last_live:
            hidden = hidden[:, state["live"] - 1 : state["live"], :]
        logits = self.model.compute_logits(hidden)
        return logits.reshape(-1, logits.shape[-1])

    def _build_decode_step(self) -> None:
        """Compile the fused greedy decode step: forward + head + argmax.

        One jit dispatch per decode step instead of three jax boundaries
        (forward jit, head jit, eager sampler ops) — at B=16 the two extra
        dispatches cost more wall time than the device work itself. The
        parameter dict rides along as a plain argument: closing over it
        would bake the ~1.2 GiB of weights into every per-bucket executable
        as constants (each executable materializes its own constant image,
        so five bucket shapes would copy the weights five times and exhaust
        the heap). The pool is donated exactly like the artifact's forward.

        The input ids come in as ``prev_tokens`` — the previous step's
        sampled token row. The synchronous path passes the staged ids
        column; the pipelined path passes the in-flight step's device token
        array, which removes the ids upload AND lets the engine launch the
        next step before resolving the current one (stream order keeps a
        dying row's write on its own booked slot, and its garbage token only
        feeds a discarded output row).

        Greedy-only by contract: temperature<=0 rows take the exact argmax
        (the OpenAI temperature=0 path). Non-greedy batches fall back to the
        two-jit + eager-sampler path in ``run``.
        """
        forward_state = self.model._forward_serving_state
        head = self.model._compute_logits_with_state

        def step(
            tensors, prev_tokens, positions, kv_pool, block_tables, context_lens, slot_mapping
        ):
            result = forward_state(
                tensors, prev_tokens[:, None], positions, kv_pool, block_tables,
                context_lens, slot_mapping,
            )
            logits = head(tensors, result["hidden"])  # [B, 1, V]
            tokens = jnp.argmax(
                logits[:, -1, :].astype(jnp.float32), axis=-1
            )
            return tokens, result["new_kv"]

        self._decode_step = jax.jit(step, donate_argnames=("kv_pool",))

    def _decode_step_ready(self) -> bool:
        return self._decode_step is not None

    # ── pipelined launch ────────────────────────────────────────────────────

    def stage_booking(self, booking: dict) -> None:
        """Bucket-padded numpy metadata for a booked decode step.

        Mirrors ``ModelRunner.stage_booking``: pure host work at booking
        time, so it executes during the in-flight step it follows. The ids
        column is NOT built here (the row's token does not exist until the
        previous step resolves); ``launch_booked`` fills live rows from
        ``seq.last_token`` and parks rows whose sequence died mid-flight.
        The bucket padding (rows beyond the booked batch, width tails)
        written now is final — a booking's batch never grows after booking.
        """
        n = booking["n"]
        w_live = max(len(row) for row in booking["bt_rows"])
        b = _bucket(n, BATCH_BUCKETS)
        w = _bucket(w_live, WIDTH_BUCKETS)
        booking["b"] = b
        booking["w"] = w
        pos = np.zeros((b, 1), dtype=np.int32)
        slot = np.zeros((b,), dtype=np.int32)
        lens = np.ones((b,), dtype=np.int32)
        bt = np.full((b, w), -1, dtype=np.int32)
        for i in range(n):
            pos[i, 0] = booking["positions"][i]
            slot[i] = booking["slots"][i]
            lens[i] = booking["lens"][i]
            row = booking["bt_rows"][i]
            bt[i, : len(row)] = row
        if n < b:
            bt[n:, :] = self.scratch_block
            slot[n:] = self.scratch_slot
        booking["jax_stage"] = {"ids": None, "pos": pos, "slot": slot, "lens": lens, "bt": bt}

    def can_launch_early(self, booking: dict | None) -> bool:
        """Whether ``launch_booked`` can run before the in-flight resolve.

        True when the booked batch is all-greedy and the fused step is
        compiled: the booked step's ids are the in-flight step's device
        tokens, so no host token values are needed at launch time (the
        engine's collect-then-launch order exists only to read them).
        """
        if booking is None:
            return False
        params = self._prepare_sample(booking["seqs"])
        return params["all_greedy"] and self._decode_step_ready()

    def launch_booked(
        self,
        booking: dict | None,
        *,
        prev_tokens: Any = None,
        prev_seqs: list[Sequence] | None = None,
    ) -> dict | None:
        """Launch a booked decode step; returns the flight record to resolve.

        Two launch modes:

        - ``prev_tokens`` (early launch, greedy): the ids come from the
          in-flight step's device token row, mapped onto this booking's rows
          (the batch may have shrunk across the previous resolve — dead rows
          leave holes, so rows map by sequence identity, not position). The
          launch happens BEFORE the in-flight resolve, so its enqueue hides
          inside the in-flight flight; the booking invariant is pre-resolve:
          ``len(seq) + 1 == lens[i]``.
        - ``prev_tokens is None`` (collect-first launch): ids are read from
          ``seq.last_token`` after the resolve appended them (the torch
          seam's order); the invariant is ``len(seq) == lens[i]``.

        Rows whose sequence is not RUNNING at launch park on the scratch
        block BEFORE the upload: the resolve just deallocated their blocks.
        Parking rewrites the staged numpy arrays, so nothing stale reaches
        the device. Greedy batches launch the fused step asynchronously
        (the record's event is the resolve gate); non-greedy batches run
        the two-jit + eager-sampler fallback synchronously and return
        materialized tokens.
        """
        if booking is None:
            return None
        seqs = booking["seqs"]
        n = booking["n"]
        st = booking.get("jax_stage")
        if st is None:
            raise RuntimeError(
                "launch_booked on a booking that was never staged; "
                "the engine stages every booking at booking time"
            )
        chained = prev_tokens is not None
        if chained:
            if prev_seqs is None:
                raise RuntimeError(
                    "launch_booked with prev_tokens requires prev_seqs "
                    "(the in-flight step's booked rows) to map tokens onto "
                    "this booking's rows"
                )
            index = {id(seq): i for i, seq in enumerate(prev_seqs)}
            map_rows: list[int] = []
            for seq in seqs:
                i = index.get(id(seq))
                if i is None:
                    raise RuntimeError(
                        f"booked sequence {seq.seq_id} is not in the previous "
                        "flight's rows; the pipelined scheduler must book the "
                        "next step from the same running set the in-flight "
                        "step was booked from"
                    )
                map_rows.append(i)
            identical = (
                map_rows == list(range(n))
                and int(prev_tokens.shape[0]) == booking["b"]
            )
        ids = np.zeros((booking["b"], 1), dtype=np.int32)
        for i, seq in enumerate(seqs):
            if seq.status is not SequenceStatus.RUNNING:
                st["pos"][i, 0] = 0
                st["slot"][i] = self.scratch_slot
                st["lens"][i] = 1
                st["bt"][i, :] = self.scratch_block
            elif chained:
                if len(seq) + 1 != booking["lens"][i]:
                    raise RuntimeError(
                        f"pipelined launch invariant breached: sequence "
                        f"{seq.seq_id} has {len(seq)} tokens but the booking "
                        f"anticipated {booking['lens'][i]}; this is a "
                        f"scheduler/resolve contract breach"
                    )
            else:
                if len(seq) != booking["lens"][i]:
                    raise RuntimeError(
                        f"pipelined launch invariant breached: sequence "
                        f"{seq.seq_id} has {len(seq)} tokens but the booking "
                        f"anticipated {booking['lens'][i]}; this is a "
                        f"scheduler/resolve contract breach"
                    )
                ids[i, 0] = seq.last_token
        params = self._prepare_sample(seqs)
        if chained and not (params["all_greedy"] and self._decode_step_ready()):
            # The ids column was never built in this mode: a chained launch
            # of a non-greedy batch would silently feed zeros.
            raise RuntimeError(
                "chained launch_booked requires an all-greedy booked batch "
                "and the fused decode step; the engine's can_launch_early "
                "must gate every early launch"
            )
        if params["all_greedy"] and self._decode_step_ready():
            if chained:
                if identical:
                    ids_src = prev_tokens
                else:
                    idx = np.zeros((booking["b"],), dtype=np.int32)
                    idx[:n] = map_rows
                    ids_src = prev_tokens[jnp.asarray(idx)]
            else:
                ids_src = ids[:, 0]
            tokens_arr, self.kv_pool = self._decode_step(
                self.model._flat_tensors,
                ids_src,
                jnp.asarray(st["pos"]),
                self.kv_pool,
                jnp.asarray(st["bt"]),
                jnp.asarray(st["lens"]),
                jnp.asarray(st["slot"]),
            )
            return {
                "seqs": seqs, "n": n, "rows": None, "tokens": None,
                "event": _JaxEvent(tokens_arr), "out": tokens_arr,
            }
        result = self.model.forward(
            input_ids=jnp.asarray(ids),
            positions=jnp.asarray(st["pos"]),
            kv_pool=self.kv_pool,
            block_tables=jnp.asarray(st["bt"]),
            context_lens=jnp.asarray(st["lens"]),
            slot_mapping=jnp.asarray(st["slot"]),
        )
        self.kv_pool = result["new_kv"]
        logits = self.model.compute_logits(result["hidden"])
        logits = logits.reshape(-1, logits.shape[-1])
        token_ids = self.sampler(
            logits[:n],
            params["temperatures"],
            params["top_ks"],
            params["top_ps"],
            all_greedy=params["all_greedy"],
            any_greedy=params["any_greedy"],
            all_topk_disabled=params["all_topk_disabled"],
            all_topp_disabled=params["all_topp_disabled"],
        )
        tokens = np.asarray(token_ids).tolist()
        return {
            "seqs": seqs, "n": n, "rows": None, "tokens": tokens,
            "event": None, "out": None,
        }

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        if is_prefill:
            # One sequence per jit call: [1, S] with per-row absolute
            # positions (see module docstring). The last scheduled row is
            # the sample row (the scheduler discards partial-chunk samples
            # in postprocess, mirroring the torch fleet fix).
            tokens: list[int] = []
            for seq in seqs:
                state = self._prepare_prefill_seq(seq)
                logits = self.run_model(state, sample_last_live=True)  # [1, V]
                params = self._prepare_sample([seq])
                token_ids = self.sampler(
                    logits,
                    params["temperatures"],
                    params["top_ks"],
                    params["top_ps"],
                    all_greedy=params["all_greedy"],
                    any_greedy=params["any_greedy"],
                    all_topk_disabled=params["all_topk_disabled"],
                    all_topp_disabled=params["all_topp_disabled"],
                )
                tokens.append(int(token_ids[0]))
            return tokens
        state = self._prepare_decode(seqs)
        params = self._prepare_sample(seqs)
        n = state["live"]
        if params["all_greedy"] and self._decode_step_ready():
            # One dispatch for forward + head + greedy argmax (see
            # _build_decode_step). Padded rows produce garbage argmaxes the
            # slice discards.
            tokens_arr, self.kv_pool = self._decode_step(
                self.model._flat_tensors,
                state["input_ids"][:, 0],
                state["positions"],
                state["kv_pool"],
                state["block_tables"],
                state["context_lens"],
                state["slot_mapping"],
            )
            return np.asarray(tokens_arr)[:n].tolist()
        logits = self.run_model(state)  # [b, V], bucket order
        token_ids = self.sampler(
            logits[:n],
            params["temperatures"],
            params["top_ks"],
            params["top_ps"],
            all_greedy=params["all_greedy"],
            any_greedy=params["any_greedy"],
            all_topk_disabled=params["all_topk_disabled"],
            all_topp_disabled=params["all_topp_disabled"],
        )
        return np.asarray(token_ids).tolist()

    # ── warmup ──────────────────────────────────────────────────────────────

    def warmup_decode_buckets(
        self, batch_buckets: tuple[int, ...] = (1, 2, 4, 8, 16)
    ) -> None:
        """Compile the decode jits for every (batch bucket, width bucket) shape.

        The decode jit boundary is the padded ``[B, W]`` state: ``B`` from
        BATCH_BUCKETS, ``W`` from WIDTH_BUCKETS up to what ``max_model_len``
        can reach (a row's block table grows one column per full block). A
        completion of a few hundred tokens crosses several width buckets
        mid-flight — every one of them is a fresh seconds-long XLA compile
        if it first happens inside traffic, so the sweep warms the cross
        product for BOTH decode paths: the fused greedy step (the hot
        battery path) and the separate forward/head jits (any non-greedy
        row in the batch forces that fallback).

        Every call here runs on scratch-only rows (ids 0, context_len 1),
        so the pool state only gains scratch-block garbage no live row ever
        reads. The persistent compile cache (see module head) amortizes the
        sweep across server restarts.
        """
        max_blocks = -(-self.config.max_model_len // self.block_size)
        widths = [w for w in WIDTH_BUCKETS if w <= max_blocks]
        compiles = 0
        for b in batch_buckets:
            ids = np.zeros((b, 1), dtype=np.int32)
            pos = np.zeros((b, 1), dtype=np.int32)
            slot = np.full((b,), self.scratch_slot, dtype=np.int32)
            lens = np.ones((b,), dtype=np.int32)
            for w in widths:
                bt = np.full((b, w), self.scratch_block, dtype=np.int32)
                # Fused greedy step first (the hot battery path), then the
                # separate forward/head jits for the non-greedy fallback.
                if not self._decode_step_ready():
                    self._build_decode_step()
                tokens, self.kv_pool = self._decode_step(
                    self.model._flat_tensors,
                    jnp.asarray(np.zeros((b,), dtype=np.int32)),
                    jnp.asarray(pos),
                    self.kv_pool,
                    jnp.asarray(bt),
                    jnp.asarray(lens),
                    jnp.asarray(slot),
                )
                np.asarray(tokens)
                result = self.model.forward(
                    input_ids=jnp.asarray(ids),
                    positions=jnp.asarray(pos),
                    kv_pool=self.kv_pool,
                    block_tables=jnp.asarray(bt),
                    context_lens=jnp.asarray(lens),
                    slot_mapping=jnp.asarray(slot),
                )
                self.kv_pool = result["new_kv"]
                # Warm the head for this decode shape too (its jit boundary is
                # separate from the forward's).
                self.model.compute_logits(result["hidden"])
                compiles += 1
        print(
            f"fleet(jax): decode buckets warmed {batch_buckets} x widths "
            f"{widths} ({compiles} shapes, block_size {self.block_size}, "
            f"max_model_len {self.config.max_model_len})"
        )

    def warmup_prefill_buckets(
        self, length_buckets: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
    ) -> None:
        """Compile the prefill jit for the common short-prompt length buckets.

        Each distinct ``[1, S]`` shape is a fresh XLA compile; real requests
        pad to ``PREFILL_LENGTH_BUCKETS`` (see ``_prepare_prefill_seq``), so
        warming the small buckets keeps those compiles out of the first
        requests. The default covers every bucket a short prompt can reach
        (a 5-token prompt pads to 8, NOT 16 — the bucket table is dense).
        Longer buckets (128+) compile on first use — rarer, and their pad
        waste would be the price even if warmed. Warmup state is
        scratch-only (context_len 1), so no live pool state is touched.
        """
        w = 1
        for s in length_buckets:
            ids = np.zeros((1, s), dtype=np.int32)
            pos = np.zeros((1, s), dtype=np.int32)
            slot = np.full((s,), self.scratch_slot, dtype=np.int32)
            bt = np.full((1, w), self.scratch_block, dtype=np.int32)
            result = self.model.forward(
                input_ids=jnp.asarray(ids),
                positions=jnp.asarray(pos),
                kv_pool=self.kv_pool,
                block_tables=jnp.asarray(bt),
                context_lens=jnp.asarray(np.ones((1,), dtype=np.int32)),
                slot_mapping=jnp.asarray(slot),
            )
            self.kv_pool = result["new_kv"]
            # [1, 1, D] hidden — the same head shape every prefill slice
            # produces, so this also warms the prefill head jit.
            self.model.compute_logits(result["hidden"][:, -1:, :])
        print(f"fleet(jax): prefill length buckets warmed {length_buckets} at width {w}")


def _jax_device_memory_budget() -> int:
    """The jax default device's memory ceiling in bytes (see _device_memory_budget).

    jax 0.10 devices expose no total-memory attribute, so this queries the
    CUDA runtime directly (``cudaMemGetInfo`` via ctypes). jax gpu devices
    map 1:1 onto the CUDA_VISIBLE_DEVICES runtime devices, so the jax device
    index selects the runtime device. Reports TOTAL device memory, matching
    the torch runner's cuda budget source (torch.cuda...total_memory).
    """
    import ctypes
    import ctypes.util

    devices = jax.devices()
    if len(devices) != 1:
        raise ValueError(
            f"expected exactly one jax device for pool sizing, got {devices}; "
            "pass num_kvcache_blocks explicitly"
        )
    device = devices[0]
    if device.platform not in ("gpu", "cuda"):
        raise ValueError(
            f"jax device {device} is not a GPU; pass num_kvcache_blocks explicitly"
        )
    index = getattr(device, "index", None)
    if index is None:
        index = getattr(device, "id", 0)
    cudart = None
    for name in ("libcudart.so.12", "libcudart.so", ctypes.util.find_library("cudart")):
        if not name:
            continue
        try:
            cudart = ctypes.CDLL(name)
            break
        except OSError:
            continue
    if cudart is None:
        raise ValueError(
            "cannot load libcudart for pool sizing; pass num_kvcache_blocks explicitly"
        )
    free = ctypes.c_size_t()
    total = ctypes.c_size_t()
    if cudart.cudaSetDevice(ctypes.c_int(int(index))) != 0:
        raise ValueError(
            f"cudaSetDevice({index}) failed during pool sizing; "
            "pass num_kvcache_blocks explicitly"
        )
    if cudart.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)) != 0:
        raise ValueError(
            "cudaMemGetInfo failed during pool sizing; "
            "pass num_kvcache_blocks explicitly"
        )
    return int(total.value)
