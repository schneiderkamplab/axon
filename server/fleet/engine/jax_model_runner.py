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
# - decode runs bucketed ``[B, 1]`` eager jit calls (one compile per bucket
#   pair) instead of CUDA-graph replay; padded rows park on the reserved
#   scratch block exactly like the torch graph path (ids 0, position 0,
#   context_len 1, scratch table/slot — the kernel's uniform mask keeps no
#   row fully masked);
# - prefill runs one sequence at a time (``[1, S]``): the jax kernel's
#   uniform per-row mask addresses keys by absolute position, which a packed
#   varlen ``[1, N]`` row (the torch prefill shape) cannot express per row.
#   The scheduler's token budget still batches scheduling; this runner fans
#   the batch out per sequence.
from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..config import Config
from ..layers.jax_sampler import JaxSampler
from .cudagraphs import BATCH_BUCKETS, WIDTH_BUCKETS, _bucket
from .sequence import Sequence

__all__ = ["JaxModelRunner"]

# Prefill sequence-length buckets: every distinct [1, S] shape is a fresh XLA
# compile, so scheduled prefill pads up to the next bucket (padded token
# slots park on the scratch block exactly like decode-bucket padding). The
# table bounds compile count for the common short-prompt regime; beyond it
# _bucket falls through to the exact size (a 700-token prompt pads to 1024,
# a 5000-token one compiles exactly rather than padding to 8192).
PREFILL_LENGTH_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)


class JaxModelRunner:
    """Scheduler seam for a codegen2-jax serving artifact."""

    def __init__(self, config: Config, model: Any) -> None:
        self.config = config
        self.block_size = config.kvcache_block_size
        self.model = model
        self.sampler = JaxSampler()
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
        logits = self.run_model(state)  # [b, V], bucket order
        n = state["live"]
        params = self._prepare_sample(seqs)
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
        """Compile the decode jit for each batch bucket at the initial width.

        Each distinct (batch, width) shape is a fresh XLA compile (~seconds);
        warming the buckets up front keeps them out of the measured steady
        state. Later width buckets still compile on first use (the pool grows
        with context) — bounded by WIDTH_BUCKETS over the run. Every call
        here runs on scratch-only rows (ids 0, context_len 1), so the pool
        state only gains scratch-block garbage no live row ever reads.
        """
        w = 1
        for b in batch_buckets:
            ids = np.zeros((b, 1), dtype=np.int32)
            pos = np.zeros((b, 1), dtype=np.int32)
            slot = np.full((b,), self.scratch_slot, dtype=np.int32)
            lens = np.ones((b,), dtype=np.int32)
            bt = np.full((b, w), self.scratch_block, dtype=np.int32)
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
        print(f"fleet(jax): decode buckets warmed {batch_buckets} at width {w}")

    def warmup_prefill_buckets(
        self, length_buckets: tuple[int, ...] = (1, 16, 32, 64)
    ) -> None:
        """Compile the prefill jit for the common short-prompt length buckets.

        Each distinct ``[1, S]`` shape is a fresh XLA compile; real requests
        pad to ``PREFILL_LENGTH_BUCKETS`` (see ``_prepare_prefill_seq``), so
        warming the small buckets keeps those compiles out of the first
        requests. Longer buckets (128+) compile on first use — rarer, and
        their pad waste would be the price even if warmed. Warmup state is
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
