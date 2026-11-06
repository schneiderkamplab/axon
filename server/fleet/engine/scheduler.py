# Vendored from nano-vllm (https://github.com/GeeeekExplorer/nano-vllm)
# Copyright (c) 2025 Xingkai Yu — MIT License.
# Unmodified except: import paths point at the server.fleet package, and
# ``abort`` is ours (per-request cancellation; upstream has no equivalent).
from collections import deque

from ..config import Config
from .sequence import Sequence, SequenceStatus
from .block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        # PrefixLM artifacts (prefill_causal=False) cannot chunk prefill and
        # cannot share prefix blocks (a prompt token's KV depends on the
        # whole prompt); both guards live here and in the block manager.
        self.prefill_causal = config.prefill_causal
        self.block_manager = BlockManager(
            config.num_kvcache_blocks,
            config.kvcache_block_size,
            enable_prefix_cache=config.prefill_causal,
        )
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def abort(self, seq_id: int, *, defer_dealloc: bool = False) -> Sequence | None:
        """Drop a sequence wherever it currently lives.

        Returns the aborted sequence, or None when no sequence with that id
        was found. Call only from the thread that owns the engine loop (the
        adapter serializes scheduling mutations through it).

        ``defer_dealloc=True`` removes and finishes the sequence but leaves
        its blocks allocated: the caller defers deallocation until the
        in-flight step that is still writing this sequence's KV has been
        collected (the pipelined resolve does it). Freeing earlier would let
        the booking pass reallocate those blocks under live device writes.
        """
        for pending in (self.waiting, self.running):
            for seq in pending:
                if seq.seq_id == seq_id:
                    pending.remove(seq)
                    seq.status = SequenceStatus.FINISHED
                    if not defer_dealloc:
                        self.block_manager.deallocate(seq)
                    return seq
        return None

    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # prefill
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                break
            if remaining < num_tokens and not self.prefill_causal:
                # The first sequence would be chunked; a PrefixLM model cannot
                # chunk prefill (an earlier prompt chunk's KV depends on later
                # prompt tokens that are not in the cache yet), so fail loudly
                # instead of computing wrong KV. Whole-sequence deferral (the
                # break above) stays fine.
                raise ValueError(
                    f"sequence {seq.seq_id} needs {num_tokens} prefill tokens but only "
                    f"{remaining} fit in this step: a non-causal (PrefixLM) model cannot "
                    "chunk prefill because bidirectional KV depends on the whole prompt; "
                    "raise max_num_batched_tokens to fit the longest prompt"
                )
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            # ``>=`` (not ==): a zero-token budget must still finish after the
            # prefill append — with ``==`` the sequence would never terminate.
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens >= seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)

    # ── pipelined scheduling: pre-advance + lagged resolve ──────────────────

    def _prefill_admissible(self) -> bool:
        """Head-of-line prefill probe, mirroring ``schedule``'s priority.

        The pipelined booking yields its step to a prefill exactly when
        ``schedule`` would have run one: the first waiting sequence is a
        chunked continuation (schedule always admits the head, chunking if
        needed) or passes ``can_allocate``. When the head fails
        ``can_allocate``, schedule falls through to decode — so does the
        booking.
        """
        if not self.waiting:
            return False
        head = self.waiting[0]
        if head.block_table:
            return True
        return self.block_manager.can_allocate(head) != -1

    def book_next(self, *, pending_append: bool) -> dict | None:
        """Pre-book the next decode step while the current one is in flight.

        Everything about a decode step except the input token's value is
        known before the previous step's sampled tokens arrive: the step
        processes the token appended at that resolve, so its position,
        context length, KV slot, and block need follow from the anticipated
        length ``N = len(seq) + pending_append``. The booking allocates the
        block step N's KV write needs (``N % block_size == 1``, the same
        decision ``schedule``'s ``may_append`` makes, in the same iteration
        order, so block ids match the synchronous scheduler) and records the
        per-row metadata for the runner's staging.

        Per-step counters (``num_scheduled_tokens``/``num_cached_tokens``)
        are NOT touched here — the resolve owns them, so consecutive live
        bookings can never double-account or double-allocate.

        Returns None (the next step then runs on the synchronous path) when:
        a prefill is admissible (prefill-priority probe above), the pool
        cannot satisfy a booked block (the pass is rolled back; the sync path
        owns preemption — preempting a sequence whose KV writes are still
        queued in flight would corrupt reallocated blocks), or nothing is
        running.
        """
        if self._prefill_admissible():
            return None
        if not self.running:
            return None
        booked: list[Sequence] = []
        lens: list[int] = []
        positions: list[int] = []
        slots: list[int] = []
        bt_rows: list[list[int]] = []
        booked_blocks: list[Sequence] = []
        for seq in self.running:
            if len(booked) >= self.max_num_seqs:
                break
            n = len(seq) + (1 if pending_append else 0)
            if n % self.block_size == 1:
                if not self.block_manager.free_block_ids:
                    for pending_seq in reversed(booked_blocks):
                        self.block_manager.unappend(pending_seq)
                    return None
                self.block_manager.append_block(seq)
                booked_blocks.append(seq)
            num_blocks = len(seq.block_table)
            booked.append(seq)
            seq.is_prefill = False
            lens.append(n)
            positions.append(n - 1)
            slots.append(
                seq.block_table[-1] * self.block_size
                + (n - (num_blocks - 1) * self.block_size) - 1
            )
            bt_rows.append(list(seq.block_table))
        return {
            "seqs": booked,
            "n": len(booked),
            "lens": lens,
            "positions": positions,
            "slots": slots,
            "bt_rows": bt_rows,
        }

    def resolve_decoded(
        self, seqs: list[Sequence], token_ids: list[int]
    ) -> tuple[list[tuple[int, list[int]]], list[tuple[int, int]]]:
        """Bookkeep one executed decode step (the pipelined resolve).

        Same per-sequence order as ``postprocess`` on a decode step:
        ``hash_blocks`` (the block completed by the token this step
        processed), ``num_cached_tokens += 1``, ``append_token``, then
        EOS/budget finish with deallocation. Sequences already finished when
        the resolve runs were aborted mid-flight with deallocation deferred —
        their token is discarded and their blocks are released here, when the
        device is provably done writing them (the readback event fired).
        """
        finished_outputs: list[tuple[int, list[int]]] = []
        new_tokens: list[tuple[int, int]] = []
        for seq, token_id in zip(seqs, token_ids):
            if seq.is_finished:
                # Aborted mid-flight with deallocation deferred: the device
                # is done with its blocks now. A sequence that finished
                # normally at an earlier resolve has an empty table (its
                # deallocation already ran) — nothing to release.
                if seq.block_table:
                    self.block_manager.deallocate(seq)
                continue
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += 1
            seq.append_token(token_id)
            new_tokens.append((seq.seq_id, seq.completion_token_ids[-1]))
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens >= seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
                finished_outputs.append((seq.seq_id, seq.completion_token_ids))
        return finished_outputs, new_tokens
