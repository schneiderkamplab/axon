# Fleet model runner: the seam between the vendored scheduler core and
# Axon-generated context-driven torch models.
#
# Adapted from nano-vllm (https://github.com/GeeeekExplorer/nano-vllm)
# Copyright (c) 2025 Xingkai Yu — MIT License. Rewritten for the Axon serving
# layer:
# - device-parametric (upstream hardcodes CUDA); no nccl / SharedMemory TP
#   machinery in v1 (tensor_parallel_size=1; the upstream structure returns
#   when TP lands, using the vendored linear.py as the reference)
# - the pool is sized from ``config.num_kvcache_blocks``; -1 sizes from the
#   device's recommended memory minus resident weights (the upstream
#   max_model_len x max_num_seqs worst case asks hundreds of GiB on laptops)
# - CUDA-graph capture of the decode step (bucketed, engine/cudagraphs.py);
#   prefill always eager; ``enforce_eager`` keeps the pure-eager path
# - warmup forward dropped (it exists upstream to size CUDA memory)
# - DIVERGENCE FIX: prefill sampling gathers each sequence's LAST scheduled
#   row. Upstream feeds the full [N, V] logits to the sampler with [B]
#   temperatures, which only broadcasts when N == B — multi-sequence prefill
#   batches crash (and mis-sample if they did not).
from __future__ import annotations

import os
from typing import Any

import torch

from ..config import Config
from ..layers.sampler import Sampler
from ..utils.context import get_context, reset_context, set_context
from .cudagraphs import BATCH_BUCKETS, WIDTH_BUCKETS, DecodeGraphCache, _bucket
from .sequence import Sequence, SequenceStatus

__all__ = ["ModelRunner"]


def _device_memory_budget(device: torch.device) -> int:
    """The device's recommended memory ceiling in bytes, for pool sizing.

    MPS reports its recommended max working set (the number macOS actually
    enforces); CUDA reports total device memory; CPU falls back to installed
    RAM. No silent fallbacks: an unknown or unqueryable device raises.
    """
    if device.type == "mps":
        return int(torch.mps.recommended_max_memory())
    if device.type == "cuda":
        return int(torch.cuda.get_device_properties(device).total_memory)
    if device.type == "cpu":
        page_size = os.sysconf("SC_PAGE_SIZE")
        page_count = os.sysconf("SC_PHYS_PAGES")
        if page_size <= 0 or page_count <= 0:
            raise ValueError(
                "cannot determine installed RAM for CPU pool sizing; "
                "pass num_kvcache_blocks explicitly"
            )
        return page_size * page_count
    raise ValueError(
        f"no memory budget known for device {device}; pass num_kvcache_blocks explicitly"
    )


class ModelRunner:

    def __init__(self, config: Config, model: Any) -> None:
        self.config = config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size  # v1: 1
        self.model = model
        self.device = torch.device(config.device)
        if config.kv_kernel == "metal" and self.device.type != "mps":
            raise ValueError(
                f"kv_kernel=metal requires device mps; got {config.device!r} "
                "(the Metal decode kernel is Apple-silicon only)"
            )
        if config.kv_kernel == "triton" and self.device.type != "cuda":
            raise ValueError(
                f"kv_kernel=triton requires device cuda; got {config.device!r} "
                "(the Triton decode kernel is CUDA-only; use kv_kernel=metal "
                "on mps)"
            )
        if config.norm_kernel == "triton" and self.device.type != "cuda":
            raise ValueError(
                f"norm_kernel=triton requires device cuda; got {config.device!r} "
                "(the Triton fused-norm kernel is CUDA-only)"
            )
        if config.cache_kernel == "triton" and self.device.type != "cuda":
            raise ValueError(
                f"cache_kernel=triton requires device cuda; got {config.device!r} "
                "(the Triton fused KV-scatter kernel is CUDA-only)"
            )
        if config.act_kernel == "triton" and self.device.type != "cuda":
            raise ValueError(
                f"act_kernel=triton requires device cuda; got {config.device!r} "
                "(the Triton fused-activation/router kernels are CUDA-only)"
            )
        # Same explicit opt-in pattern as the decode kernel: the artifact
        # ships with the eager decomposition ("torch"); the runner rebinds the
        # model's fused-norm / fused-act kernel choices before any CUDA-graph
        # capture, and per-call shape/dtype rules raise loudly inside the
        # kernel wrappers.
        self.model.fused_norm_kernel = config.norm_kernel
        self.model.act_kernel = config.act_kernel
        self.sampler = Sampler()
        # Decode-step CUDA-graph capture: a torch-RUNTIME capability gated on
        # device support, not a backend branch (see engine/cudagraphs.py).
        # ``enforce_eager`` or a non-CUDA device keeps the eager step.
        self.capture_decode = self.device.type == "cuda" and not self.enforce_eager
        self.scratch_block: int | None = None
        self.decode_graphs: "DecodeGraphCache | None" = None
        self.pipeline_out: Any = None
        self.pipeline_event: Any = None
        self._stage_pi = 0
        self.allocate_kv_cache()
        self._init_decode_staging()
        if self.capture_decode:
            self.decode_graphs = DecodeGraphCache(self)
            print(
                "fleet: decode CUDA-graph capture enabled "
                "(batch buckets 1..512, width buckets 1..64 blocks; "
                "prefill stays eager; enforce_eager=True disables)"
            )

    # ── pool ────────────────────────────────────────────────────────────────

    def allocate_kv_cache(self) -> None:
        config = self.config
        hf_config = config.hf_config
        # The pool dtype follows the model's COMPUTE dtype, not the
        # checkpoint's hf_config.dtype: attention composes q/k/v (model
        # dtype) with pool reads (pool dtype) inside one SDPA call, so a
        # mismatch — e.g. --dtype float16 over a bfloat16 checkpoint — is
        # rejected by SDPA at the first request. The two only coincide when
        # no dtype override is given. Serving artifacts carry their weights
        # in ``state_dict_tensors`` rather than registered parameters, so
        # probe whichever holds the weights.
        state = getattr(self.model, "state_dict_tensors", None)
        weight_tensor = (
            next((t for t in state.values() if torch.is_tensor(t)), None)
            if state
            else next(self.model.parameters(), None)
        )
        self.pool_dtype = (
            weight_tensor.dtype if weight_tensor is not None else hf_config.dtype
        )
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = (
            getattr(hf_config, "head_dim", None)
            or hf_config.hidden_size // hf_config.num_attention_heads
        )
        if config.num_kvcache_blocks < 0:
            config.num_kvcache_blocks = self._autosize_num_blocks(
                hf_config.num_hidden_layers, num_kv_heads, head_dim
            )
        assert config.num_kvcache_blocks > 0
        # One extra physical block when decode graphs are enabled: padded
        # rows' slot writes and block-table entries point at it. The block
        # manager manages exactly num_kvcache_blocks ids, so it can never
        # hand the scratch block to a real sequence.
        extra = 1 if self.capture_decode else 0
        self.scratch_block = config.num_kvcache_blocks if extra else None
        self.kv_cache = torch.empty(
            2,
            hf_config.num_hidden_layers,
            config.num_kvcache_blocks + extra,
            self.block_size,
            num_kv_heads,
            head_dim,
            dtype=self.pool_dtype,
            device=self.device,
        )
        bound = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                # Cache-carrying modules receive the FULL [L, blocks, bs, H, D]
                # stacks and address their layer through layer_idx at call
                # time: the Axon serving artifact registers one PagedAttention
                # per head geometry (shared across the layer stack), not one
                # module per layer.
                module.k_cache = self.kv_cache[0]
                module.v_cache = self.kv_cache[1]
                # Same post-instantiation binding for the decode-kernel choice:
                # the generated artifact leaves PagedAttention at the "torch"
                # default; the server's kv_kernel config opts into a fused
                # decode kernel here (the runner already raised if the chosen
                # kernel was requested off its device; per-call shape/dtype
                # rules raise loudly inside the kernel wrappers).
                module.accelerator = self.config.kv_kernel
                # Same binding for the K/V store stage (cache_kernel config).
                module.store_kernel = self.config.cache_kernel
                bound += 1
        if bound == 0:
            raise ValueError(
                "the model exposes no KV-cache modules (k_cache/v_cache attributes); "
                "the serving contract requires paged attention modules to bind"
            )

    def _autosize_num_blocks(
        self, num_layers: int, num_kv_heads: int, head_dim: int
    ) -> int:
        """Size the pool from device memory, not from a worst-case shape.

        The upstream formula (every sequence at max_model_len simultaneously)
        asks e.g. 224 GiB on a laptop: a request that either fails loudly or,
        worse, drives the machine into swap. Instead: budget
        ``config.pool_memory_fraction`` of the device's recommended memory
        (the ceiling macOS actually enforces on unified memory) minus the
        resident weights, floor at one full-length sequence, and print the
        derivation. Pass ``num_kvcache_blocks`` explicitly to opt out.
        """
        bytes_per_block = (
            num_layers * 2 * num_kv_heads * head_dim * self.block_size
            * self.pool_dtype.itemsize
        )
        fraction = self.config.pool_memory_fraction
        budget = _device_memory_budget(self.device)
        weights = sum(p.numel() * p.element_size() for p in self.model.parameters())
        state = getattr(self.model, "state_dict_tensors", None)
        if state:
            weights += sum(
                t.numel() * t.element_size() for t in state.values() if torch.is_tensor(t)
            )
        pool_bytes = int(budget * fraction) - weights
        memory_blocks = pool_bytes // bytes_per_block
        floor_blocks = -(-self.config.max_model_len // self.block_size)
        if memory_blocks < floor_blocks:
            raise ValueError(
                f"device {self.device} has no room for even one max-length sequence: "
                f"pool budget {pool_bytes / 2**30:.2f} GiB ({fraction:.0%} of "
                f"{budget / 2**30:.2f} GiB minus {weights / 2**30:.2f} GiB weights) "
                f"holds {memory_blocks} blocks of {bytes_per_block / 2**20:.1f} MiB, "
                f"but max_model_len {self.config.max_model_len} needs {floor_blocks}; "
                "lower --max-model-len or pass --num-kvcache-blocks on a larger device"
            )
        worst_case = floor_blocks * self.config.max_num_seqs
        blocks = max(floor_blocks, min(worst_case, memory_blocks))
        print(
            f"fleet: KV pool autosized to {blocks} blocks "
            f"({blocks * bytes_per_block / 2**30:.2f} GiB): "
            f"{fraction:.0%} of {budget / 2**30:.1f} GiB device budget "
            f"minus {weights / 2**30:.2f} GiB weights; floor {floor_blocks} blocks "
            f"(one max-length sequence), worst case {worst_case} blocks "
            f"({self.config.max_num_seqs} sequences x {self.config.max_model_len} tokens)"
        )
        return blocks

    # ── batching ────────────────────────────────────────────────────────────

    def _to_device(self, values: list, dtype: torch.dtype) -> torch.Tensor:
        tensor = torch.tensor(values, dtype=dtype, pin_memory=self.device.type == "cuda")
        if self.device.type != "cpu":
            # non_blocking is only sound where the source is pinned (CUDA);
            # CPU->MPS async copies without pinned memory fail with
            # "Placeholder storage has not been allocated on MPS device".
            return tensor.to(self.device, non_blocking=self.device.type == "cuda")
        return tensor

    def _init_decode_staging(self) -> None:
        """Persistent pinned+device staging for the decode step's metadata.

        One flat int64 layout, field-major so every per-field view is
        contiguous (an interleaved layout would leave slot/context views
        strided, breaking the kernels' ``ptr + row`` indexing):

            [ ids(max) | pos(max) | slot(max) | lens(max) | bt(max x ws) ]

        Each decode step writes the pinned buffer host-side through numpy
        views (no per-step tensor allocation) and issues ONE non_blocking
        upload of the whole buffer; ``prepare_sample`` reuses three
        persistent parameter buffers and re-uploads only when the ordered
        per-row parameter tuple changes. ``DecodeGraphCache`` then holds
        views of the device staging as its statics, so a staged step
        replays with zero per-step device-side copies. mps/cpu keep the
        per-field ``_to_device`` path above (pinned staging is a CUDA
        feature; non_blocking copies are not sound elsewhere).
        """
        self.decode_staging = None
        self.sample_staging = None
        self.pipeline_out = None
        self.pipeline_event = None
        if self.device.type != "cuda":
            return
        config = self.config
        if self.capture_decode:
            # The graph statics run full buckets, so the staging must hold
            # _bucket(max_num_seqs) rows even though the scheduler never
            # schedules more than max_num_seqs live sequences.
            max_batch = _bucket(config.max_num_seqs, BATCH_BUCKETS)
            # Width: one max-length table plus one allocation-ahead block;
            # with capture, also the widest width bucket the graphs pad to.
            ws = max(-(-config.max_model_len // self.block_size) + 1, WIDTH_BUCKETS[-1])
        else:
            max_batch = config.max_num_seqs
            ws = -(-config.max_model_len // self.block_size) + 1
        total = 4 * max_batch + max_batch * ws
        pin = torch.empty(total, dtype=torch.int64, pin_memory=True)
        dev = torch.empty(total, dtype=torch.int64, device=self.device)
        np_pin = pin.numpy()
        m = max_batch
        self.decode_staging = {
            "pin": pin,
            "dev": dev,
            "ids": dev[:m],
            "pos": dev[m:2 * m],
            "slot": dev[2 * m:3 * m],
            "lens": dev[3 * m:4 * m],
            "ids2d": dev[:m].view(m, 1),
            "pos2d": dev[m:2 * m].view(m, 1),
            "bt": dev[4 * m:].view(m, ws),
            "np_ids": np_pin[:m],
            "np_pos": np_pin[m:2 * m],
            "np_slot": np_pin[2 * m:3 * m],
            "np_lens": np_pin[3 * m:4 * m],
            "np_bt": np_pin[4 * m:].reshape(m, ws),
            "ws": ws,
            # Park targets for the graph bucket padding (capture mode only;
            # the pool reserves one extra physical block for this).
            "scratch_block": self.scratch_block if self.scratch_block is not None else 0,
            "scratch_slot": (
                self.scratch_block * self.block_size if self.scratch_block is not None else 0
            ),
        }
        # Sample parameters: three persistent (pinned, device) pairs keyed
        # by a per-step signature; see prepare_sample.
        sample: dict = {"sig": None}
        for name, dtype in (("t", torch.float32), ("k", torch.int64), ("p", torch.float32)):
            p = torch.empty(config.max_num_seqs, dtype=dtype, pin_memory=True)
            sample[f"pin_{name}"] = p
            sample[f"dev_{name}"] = torch.empty(
                config.max_num_seqs, dtype=dtype, device=self.device
            )
            sample[f"np_{name}"] = p.numpy()
        self.sample_staging = sample
        # Pipelined-scheduler rotation: a second pinned twin of the staging
        # layout. Booking j+1 stages into (j+1)%2 while step j's upload
        # (j%2) may still be queued behind step j-1's replay; a buffer is
        # only rewritten once the upload that reads it has been passed by
        # the device (its replay in flight => its HtoD completed). Set 0 IS
        # the legacy buffer above: the synchronous path keeps using it.
        pin2 = torch.empty(total, dtype=torch.int64, pin_memory=True)
        np_pin2 = pin2.numpy()
        st = self.decode_staging
        st["pins"] = [pin, pin2]
        st["pin_sets"] = [
            {
                "ids": np_pin[:m], "pos": np_pin[m:2 * m], "slot": np_pin[2 * m:3 * m],
                "lens": np_pin[3 * m:4 * m], "bt": np_pin[4 * m:].reshape(m, ws),
            },
            {
                "ids": np_pin2[:m], "pos": np_pin2[m:2 * m], "slot": np_pin2[2 * m:3 * m],
                "lens": np_pin2[3 * m:4 * m], "bt": np_pin2[4 * m:].reshape(m, ws),
            },
        ]
        # Async token readback (pipelined scheduler, cuda): the sampled
        # tokens go DtoH into a pinned buffer and an event is recorded per
        # launch; the next tick synchronizes the event before resolving the
        # step, so the host stays exactly one step behind the device.
        self.pipeline_out = torch.empty(
            config.max_num_seqs, dtype=torch.int64, pin_memory=True
        )
        self.pipeline_event = torch.cuda.Event()
        self._stage_pi = 1
        print(
            f"fleet: decode step staged into one pinned upload "
            f"(ids/pos/slot/lens/bt, {total * 8 / 1024:.0f} KiB pinned + device, "
            f"{max_batch} rows x {ws} table columns)"
        )

    def _stage_decode(self, seqs: list[Sequence]):
        """Stage one decode step: host-side fill + ONE HtoD upload.

        Same contract as the ``_to_device`` decode path (returns 1-D
        ``input_ids``/``positions``; the rest rides in the ambient
        context), but the five metadata fields are written into the
        pinned staging and uploaded together. The returned tensors are
        offset-0 views of the device staging, so ``DecodeGraphCache``
        detects staged steps by data_ptr identity and replays without
        any per-step copies.
        """
        st = self.decode_staging
        n = len(seqs)
        input_ids: list[int] = []
        positions: list[int] = []
        slot_mapping: list[int] = []
        context_lens: list[int] = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(
                seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1
            )
        np_ids = st["np_ids"]
        np_pos = st["np_pos"]
        np_slot = st["np_slot"]
        np_lens = st["np_lens"]
        np_bt = st["np_bt"]
        np_ids[:n] = input_ids
        np_pos[:n] = positions
        np_slot[:n] = slot_mapping
        np_lens[:n] = context_lens
        tables = [seq.block_table for seq in seqs]
        w_live = max(len(table) for table in tables)
        if w_live > st["ws"]:
            raise RuntimeError(
                f"decode staging sized for {st['ws']} table columns "
                f"(max_model_len {self.config.max_model_len} / block_size "
                f"{self.block_size} + 1) but a sequence's block table is "
                f"{w_live} blocks; this is a staging-sizing contract breach"
            )
        if self.capture_decode:
            # Bucket padding happens host-side: rows beyond the live batch
            # are parked on the reserved scratch block (the replayed graph
            # runs the full bucket), and every live row's table is padded
            # to the width bucket with -1. DecodeGraphCache computes the
            # identical buckets, so replay needs no device-side padding.
            b = _bucket(n, BATCH_BUCKETS)
            w = _bucket(w_live, WIDTH_BUCKETS)
            for i, table in enumerate(tables):
                row = np_bt[i]
                row[:len(table)] = table
                row[len(table):w] = -1
            if n < b:
                np_ids[n:b] = 0
                np_pos[n:b] = 0
                np_slot[n:b] = st["scratch_slot"]
                np_lens[n:b] = 1
                np_bt[n:b, :w] = st["scratch_block"]
        else:
            w = w_live
            for i, table in enumerate(tables):
                row = np_bt[i]
                row[:len(table)] = table
                row[len(table):w] = -1
        st["dev"].copy_(st["pin"], non_blocking=True)
        # The pinned staging is refilled only after this step's tail (the
        # sampler's .tolist() readback) has synchronized the stream, so
        # the async upload above always reads settled bytes; the async
        # token readback must re-establish that ordering with an event.
        set_context(
            False, slot_mapping=st["slot"][:n], context_lens=st["lens"][:n],
            block_tables=st["bt"][:n, :w],
            # max(context_lens) is already known host-side; carrying it saves
            # one pipeline sync per layer in the decode kernel.
            context_lens_max=max(context_lens) if context_lens else 0,
        )
        return st["ids"][:n], st["pos"][:n]

    def prepare_block_tables(self, seqs: list[Sequence]) -> torch.Tensor:
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        # int64: the paged kernels index through these every layer; a narrower
        # dtype would make each layer's .to(torch.long) a real conversion
        # (a tiny kernel launch per layer, 28 per step).
        return self._to_device(block_tables, torch.int64)

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids: list[int] = []
        positions: list[int] = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping: list[int] = []
        block_tables = None
        sample_rows: list[int] = []  # per-seq last scheduled row (fleet fix)
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:  # warmup
                continue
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
                slot_mapping.extend(range(slot_start, slot_end))
            sample_rows.append(len(input_ids) - 1)
        # The paged kernel reads history through the pool, so block tables
        # are required on every prefill — not only with a cached prefix
        # (each scheduled sequence's blocks are allocated by the scheduler
        # before this runs).
        block_tables = self.prepare_block_tables(seqs)
        input_ids = self._to_device(input_ids, torch.int64)
        positions = self._to_device(positions, torch.int64)
        # Host lists must be captured BEFORE the names are rebound to device
        # tensors below: the context's *_host fields are the kernel's fast
        # path, and a device tensor smuggled through them would sync the
        # pipeline once per layer (bool()/int() on tensor elements bypass
        # .item()-style instrumentation, so this bug hid from the sync
        # counters until a profiler with aten-level visibility ran).
        cu_seqlens_q_host = cu_seqlens_q
        cu_seqlens_k_host = cu_seqlens_k
        cu_seqlens_q = self._to_device(cu_seqlens_q, torch.int64)
        cu_seqlens_k = self._to_device(cu_seqlens_k, torch.int64)
        slot_mapping = self._to_device(slot_mapping, torch.int64)
        # PrefixLM artifacts carry the per-sequence prompt boundary so the
        # paged kernel builds the two-region mask (prompt rows bidirectional,
        # generated rows causal). Positions are absolute, and a preemption
        # recompute re-prefills prompt+generated with the boundary kept at
        # num_prompt_tokens.
        prefix_lens = None
        if not self.config.prefill_causal:
            prefix_lens = self._to_device([seq.num_prompt_tokens for seq in seqs], torch.int64)
        set_context(
            True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None,
            block_tables, prefix_lens,
            # The cu arrays existed as Python lists a moment ago; carry them so
            # the paged kernel does not re-extract scalars per layer (each
            # extraction is a full MPS/CUDA pipeline sync).
            cu_seqlens_q_host=cu_seqlens_q_host, cu_seqlens_k_host=cu_seqlens_k_host,
        )
        return input_ids, positions, sample_rows

    def prepare_decode(self, seqs: list[Sequence]):
        if self.decode_staging is not None:
            return self._stage_decode(seqs)
        input_ids: list[int] = []
        positions: list[int] = []
        slot_mapping: list[int] = []
        context_lens: list[int] = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(
                seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1
            )
        max_context_lens = max(context_lens) if context_lens else 0
        input_ids = self._to_device(input_ids, torch.int64)
        positions = self._to_device(positions, torch.int64)
        # int64 metadata: the decode kernel casts context_lens/slot_mapping to
        # long every layer; int64 up front makes those no-ops.
        slot_mapping = self._to_device(slot_mapping, torch.int64)
        context_lens = self._to_device(context_lens, torch.int64)
        block_tables = self.prepare_block_tables(seqs)
        set_context(
            False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables,
            # max(context_lens) is already known host-side; carrying it saves
            # one pipeline sync per layer in the decode kernel.
            context_lens_max=max_context_lens,
        )
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]) -> dict[str, torch.Tensor | bool]:
        # Sentinel convention (sampler-side): top_k <= 0 and top_p outside
        # (0, 1) disable the filter, matching the Session sampler's None.
        # The host-side decisions ride along as bools: the sampler otherwise
        # ends every step with up to three device-side all() checks, each a
        # full pipeline sync ahead of the unavoidable token readback. The
        # top_k test is deliberately conservative (only k <= 0 counts as
        # disabled host-side); a k >= vocab row simply falls back to the
        # device-side check — correct, one sync, and no silently skipped
        # filtering.
        temperatures = [seq.temperature for seq in seqs]
        top_ks = [seq.top_k or 0 for seq in seqs]
        top_ps = [seq.top_p if seq.top_p is not None else 1.0 for seq in seqs]
        st = self.sample_staging
        if st is not None:
            # The signature is the FULL ordered per-row tuple: batch order
            # is logits row order, so any composition or reorder change
            # must re-upload. At a steady decode state the tuple repeats
            # every step and the device tensors are reused as-is (zero
            # uploads). Like the decode staging above, the pinned buffers
            # are only refilled after the previous step's .tolist() tail
            # synchronized the stream, so the async uploads are ordered.
            sig = (tuple(temperatures), tuple(top_ks), tuple(top_ps))
            if sig != st["sig"]:
                n = len(seqs)
                st["np_t"][:n] = temperatures
                st["np_k"][:n] = top_ks
                st["np_p"][:n] = top_ps
                st["dev_t"].copy_(st["pin_t"], non_blocking=True)
                st["dev_k"].copy_(st["pin_k"], non_blocking=True)
                st["dev_p"].copy_(st["pin_p"], non_blocking=True)
                st["sig"] = sig
            return {
                "temperatures": st["dev_t"][:len(seqs)],
                "top_ks": st["dev_k"][:len(seqs)],
                "top_ps": st["dev_p"][:len(seqs)],
                "all_greedy": all(temperature <= 0.0 for temperature in temperatures),
                "any_greedy": any(temperature <= 0.0 for temperature in temperatures),
                "all_topk_disabled": all(top_k <= 0 for top_k in top_ks),
                "all_topp_disabled": all(top_p >= 1.0 for top_p in top_ps),
            }
        return {
            "temperatures": self._to_device(temperatures, torch.float32),
            "top_ks": self._to_device(top_ks, torch.int64),
            "top_ps": self._to_device(top_ps, torch.float32),
            "all_greedy": all(temperature <= 0.0 for temperature in temperatures),
            "any_greedy": any(temperature <= 0.0 for temperature in temperatures),
            "all_topk_disabled": all(top_k <= 0 for top_k in top_ks),
            "all_topp_disabled": all(top_p >= 1.0 for top_p in top_ps),
        }

    # ── pipelined launch ────────────────────────────────────────────────────

    def stage_booking(self, booking: dict) -> None:
        """Write a booked decode step's metadata into the pinned staging.

        Called at booking time — right after the previous launch, so the
        write overlaps the in-flight step. The ids column is NOT written
        here (the token values do not exist yet); ``launch_booked`` fills
        live rows from ``seq.last_token`` and parks dead rows. The bucket
        padding (rows beyond the booked batch, width tails) is written now,
        exactly as ``_stage_decode`` does for the synchronous path.

        Rotation: the booking lands in pinned buffer ``(pi)%2``; the only
        upload that can still be pending is the in-flight step's, which
        reads the OTHER buffer (its replay is in flight, so its HtoD has
        completed by the ordering of the stream).

        Idempotent per booking: the ``pi`` key marks a booking as staged,
        so ``_launch_and_book``'s staging of a fresh booking is a no-op for
        the pre-booked one (already staged during the previous flight).
        """
        if booking.get("pi") is not None:
            return
        st = self.decode_staging
        if st is None:
            return  # cpu/mps: launch_booked builds per-field tensors instead
        self._stage_pi = 1 - self._stage_pi
        pi = self._stage_pi
        booking["pi"] = pi
        npset = st["pin_sets"][pi]
        n = booking["n"]
        w_live = max(len(row) for row in booking["bt_rows"])
        if w_live > st["ws"]:
            raise RuntimeError(
                f"decode staging sized for {st['ws']} table columns "
                f"(max_model_len {self.config.max_model_len} / block_size "
                f"{self.block_size} + 1) but a booked sequence's block table "
                f"is {w_live} blocks; this is a staging-sizing contract breach"
            )
        b = _bucket(n, BATCH_BUCKETS)
        w = _bucket(w_live, WIDTH_BUCKETS)
        booking["b"] = b
        booking["w"] = w
        npset["pos"][:n] = booking["positions"]
        npset["slot"][:n] = booking["slots"]
        npset["lens"][:n] = booking["lens"]
        np_bt = npset["bt"]
        for i, row in enumerate(booking["bt_rows"]):
            r = np_bt[i]
            r[:len(row)] = row
            r[len(row):w] = -1
        if n < b:
            npset["ids"][n:b] = 0
            npset["pos"][n:b] = 0
            npset["slot"][n:b] = st["scratch_slot"]
            npset["lens"][n:b] = 1
            np_bt[n:b, :w] = st["scratch_block"]

    def launch_booked(self, booking: dict | None) -> dict | None:
        """Launch a booked decode step; returns the flight record to resolve.

        Live rows take ``ids = seq.last_token`` (the resolve of the previous
        step appended it — ``len(seq)`` must equal the booked anticipation,
        which is the pipeline's core invariant and is checked loudly). Rows
        whose sequence finished or was aborted after booking are parked on
        the scratch block BEFORE the upload: their booked slots may reference
        blocks the resolve just deallocated.

        On cuda the sampled tokens go DtoH into the pinned readback buffer
        and an event is recorded; the next tick synchronizes it. Elsewhere
        the tokens materialize here (``.tolist()``) and the record carries
        them directly. Parked rows' samples are computed but discarded.
        """
        if booking is None:
            return None
        seqs = booking["seqs"]
        n = booking["n"]
        rows = [i for i, seq in enumerate(seqs) if seq.status is SequenceStatus.RUNNING]
        if not rows:
            return None
        st = self.decode_staging
        if st is not None:
            npset = st["pin_sets"][booking["pi"]]
            w = booking["w"]
            for i, seq in enumerate(seqs):
                if seq.status is not SequenceStatus.RUNNING:
                    npset["ids"][i] = 0
                    npset["pos"][i] = 0
                    npset["slot"][i] = st["scratch_slot"]
                    npset["lens"][i] = 1
                    npset["bt"][i, :w] = st["scratch_block"]
                else:
                    if len(seq) != booking["lens"][i]:
                        raise RuntimeError(
                            f"pipelined launch invariant breached: sequence "
                            f"{seq.seq_id} has {len(seq)} tokens but the booking "
                            f"anticipated {booking['lens'][i]}; this is a "
                            f"scheduler/resolve contract breach"
                        )
                    npset["ids"][i] = seq.last_token
            st["dev"].copy_(st["pins"][booking["pi"]], non_blocking=True)
            input_ids = st["ids"][:n]
            positions = st["pos"][:n]
            set_context(
                False, slot_mapping=st["slot"][:n], context_lens=st["lens"][:n],
                block_tables=st["bt"][:n, :w],
                context_lens_max=max(booking["lens"]),
            )
        else:
            live_seqs = [seqs[i] for i in rows]
            for i, seq in zip(rows, live_seqs):
                if len(seq) != booking["lens"][i]:
                    raise RuntimeError(
                        f"pipelined launch invariant breached: sequence "
                        f"{seq.seq_id} has {len(seq)} tokens but the booking "
                        f"anticipated {booking['lens'][i]}; this is a "
                        f"scheduler/resolve contract breach"
                    )
            w_live = max(len(booking["bt_rows"][i]) for i in rows)
            input_ids = self._to_device([seqs[i].last_token for i in rows], torch.int64)
            positions = self._to_device([booking["positions"][i] for i in rows], torch.int64)
            slot_mapping = self._to_device([booking["slots"][i] for i in rows], torch.int64)
            context_lens = self._to_device([booking["lens"][i] for i in rows], torch.int64)
            block_tables = self._to_device(
                [
                    booking["bt_rows"][i] + [-1] * (w_live - len(booking["bt_rows"][i]))
                    for i in rows
                ],
                torch.int64,
            )
            set_context(
                False, slot_mapping=slot_mapping, context_lens=context_lens,
                block_tables=block_tables,
                context_lens_max=max(booking["lens"][i] for i in rows),
            )
        logits = self.run_model(input_ids, positions, False)
        # The sampler samples one row per logits row: the staged/graph path
        # returns every booked row (parked rows included, samples discarded),
        # the eager path only the live rows.
        temperatures = self.prepare_sample(seqs if st is not None else [seqs[i] for i in rows])
        with torch.inference_mode():
            tokens = self.sampler(logits, **temperatures)
        reset_context()
        if self.pipeline_out is not None:
            # Async readback: the DtoH lands in pinned memory; the event
            # marks its completion. The resolve pairs tokens with ALL booked
            # rows (parked rows' samples are discarded).
            self.pipeline_out[:n].copy_(tokens, non_blocking=True)
            self.pipeline_event.record()
            return {"seqs": seqs, "n": n, "rows": None, "tokens": None,
                    "event": self.pipeline_event, "out": self.pipeline_out}
        return {"seqs": seqs, "n": n, "rows": rows,
                "tokens": tokens.tolist(), "event": None, "out": None}

    # ── forward ─────────────────────────────────────────────────────────────

    @torch.inference_mode()
    def run_model(
        self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool
    ) -> Any:
        # The Axon serving artifact takes ``positions`` by keyword (its forward
        # forwards extra named inputs), and its graph contract is [B, S]:
        # prefill packs all scheduled rows into one [1, N] view, decode is
        # [num_seqs, 1].
        if is_prefill:
            # Varlen shapes are unbounded: prefill always runs eager.
            input_ids = input_ids.view(1, -1)
            positions = positions.view(1, -1)
            logits = self.model.compute_logits(self.model(input_ids, positions=positions))
            return logits.reshape(-1, logits.shape[-1])
        input_ids = input_ids.unsqueeze(-1)
        positions = positions.unsqueeze(-1)
        if self.decode_graphs is not None:
            # Bucketed CUDA-graph replay of model+compute_logits; falls back
            # to eager permanently if capture/replay ever fails.
            return self.decode_graphs.run(input_ids, positions)
        logits = self.model.compute_logits(self.model(input_ids, positions=positions))
        return logits.reshape(-1, logits.shape[-1])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        if is_prefill:
            input_ids, positions, sample_rows = self.prepare_prefill(seqs)
        else:
            input_ids, positions = self.prepare_decode(seqs)
            sample_rows = None
        temperatures = self.prepare_sample(seqs)
        logits = self.run_model(input_ids, positions, is_prefill)
        if sample_rows is not None:
            logits = logits[sample_rows]  # [B, V]: one row per scheduled seq
        with torch.inference_mode():
            token_ids = self.sampler(logits, **temperatures).tolist()
        reset_context()
        return token_ids
