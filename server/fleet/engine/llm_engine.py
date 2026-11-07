# Fleet engine: continuous batching entry point.
#
# Adapted from nano-vllm (https://github.com/GeeeekExplorer/nano-vllm)
# Copyright (c) 2025 Xingkai Yu — MIT License. Rewritten for the Axon serving
# layer:
# - the model is passed in already loaded (Axon-generated torch model); no HF
#   AutoConfig / model-path coupling — config comes from the model_config dict
# - tokenizer injected, not loaded from ``config.model``
# - no multiprocessing spawn for TP ranks in v1 (tensor_parallel_size=1)
# - no tqdm; ``generate`` is silent (the HTTP layer owns progress reporting)
# - ``step_stream`` exposes the per-sequence newly appended tokens that the
#   streaming adapter (``server.fleet.session``) needs; ``step`` stays a
#   2-tuple wrapper over it
from __future__ import annotations

import atexit
from typing import Any

from ..config import Config
from ..sampling_params import SamplingParams
from .jax_model_runner import JaxModelRunner
from .model_runner import ModelRunner
from .scheduler import Scheduler
from .sequence import Sequence

__all__ = ["LLMEngine"]

# Runner factories per backend. The torch runner stays the default; the jax
# runner serves codegen2-jax serving artifacts over the same scheduler seam.
_RUNNER_BACKENDS: dict[str, Any] = {
    "torch": ModelRunner,
    "jax": JaxModelRunner,
}


class LLMEngine:

    def __init__(
        self,
        model: Any,
        *,
        model_config: dict[str, Any],
        tokenizer: Any | None = None,
        backend: str = "torch",
        **config_kwargs: Any,
    ) -> None:
        # ``backend`` is a named parameter on purpose: FleetSession forwards
        # **config_kwargs into Config, and a backend choice is a runtime/
        # loader fact, not a Config field — letting it ride along would
        # silently change Config's contract.
        if backend not in _RUNNER_BACKENDS:
            raise ValueError(
                f"unknown fleet backend {backend!r}; expected one of "
                f"{sorted(_RUNNER_BACKENDS)}"
            )
        config = Config(model_config, **config_kwargs)
        # The artifact must declare its prefill masking mode: the paged kernel
        # bakes causality from it, and the scheduler's chunking/prefix-cache
        # guards depend on it. No default — a missing or unknown mode is a
        # contract violation, not a configuration choice.
        masking = getattr(model, "serving_prefill_masking", None)
        if masking is None:
            raise ValueError(
                "the model artifact does not declare serving_prefill_masking "
                "('causal' or 'prefixlm'); the fleet engine cannot serve an "
                "artifact without a declared prefill masking mode"
            )
        if masking == "causal":
            config.prefill_causal = True
        elif masking == "prefixlm":
            config.prefill_causal = False
        else:
            raise ValueError(
                f"unknown serving_prefill_masking {masking!r}; expected 'causal' or 'prefixlm'"
            )
        Sequence.block_size = config.kvcache_block_size
        self.config = config
        self.backend = backend
        self.model_runner = _RUNNER_BACKENDS[backend](config, model)
        if backend == "jax":
            # Compile the decode and prefill buckets up front (each is a
            # multi-second XLA compile that would otherwise land inside the
            # first requests).
            self.model_runner.warmup_decode_buckets()
            self.model_runner.warmup_prefill_buckets()
        self.tokenizer = tokenizer
        if config.eos == -1 and tokenizer is not None:
            config.eos = getattr(tokenizer, "eos_token_id", -1)
        self.scheduler = Scheduler(config)
        # Pipelined decode scheduler (config.pipelined_scheduler): one decode
        # step in flight, the next one booked while it runs. The tick consumes
        # the booking with the in-flight step's sampled tokens, launches the
        # booked step, then books the step after it — the booking executes
        # during the flight, so the launch cadence is device-bound.
        self.pipelined = config.pipelined_scheduler
        self._inflight: dict | None = None
        self._booked: dict | None = None
        # Early-launched flight (jax runner, greedy bookings): the booked
        # step launched at the TOP of the steady tick, before the in-flight
        # resolve; it becomes the next tick's in-flight record.
        self._inflight_next: dict | None = None
        # Deferred-output emission (pipelined steady path, emitter set): the
        # tick's launch is its GIL-heavy phase, and consumer threads woken by
        # a publish right before it chop that launch into GIL slices (measured
        # at c16: launch 3.4 -> 7.3 ms with 16 text consumers). Resolved
        # outputs are therefore held and handed to ``emitter`` right AFTER the
        # next launch, so the woken consumers run during the next collect's
        # device wait instead. Without an emitter the legacy behavior holds:
        # every tick returns its own outputs.
        self.emitter: Any = None
        self._deferred_outputs: tuple[list[tuple[int, list[int]]], list[tuple[int, int]]] | None = None
        atexit.register(self.exit)

    def exit(self) -> None:
        atexit.unregister(self.exit)
        self.model_runner = None

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams) -> Sequence:
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise RuntimeError("String prompts require a tokenizer")
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)
        return seq

    def abort(self, seq_id: int) -> bool:
        """Drop a request wherever it lives (engine-thread only).

        With the pipelined scheduler, a sequence inside an in-flight step
        (or the early-launched one behind it) is still having its KV written
        by the device when the abort drains, so its deallocation is deferred
        to that step's resolve (the readback event proves the device is
        done). Everything else deallocates immediately.
        """
        defer = any(
            flight is not None
            and any(seq.seq_id == seq_id for seq in flight["seqs"])
            for flight in (self._inflight, self._inflight_next)
        )
        seq = self.scheduler.abort(seq_id, defer_dealloc=defer)
        return seq is not None

    def step_stream(
        self,
    ) -> tuple[list[tuple[int, list[int]]], list[tuple[int, int]], int]:
        """One engine step with streaming detail.

        Returns ``(finished_outputs, new_token_pairs, num_tokens)`` where
        ``new_token_pairs`` carries one ``(seq_id, token)`` for every sequence
        whose completion actually grew this step. Rows skipped by
        ``postprocess`` (chunked prefill still in flight) produced a sampled
        token that is discarded — they get no pair, matching what the
        scheduler appended.

        With ``pipelined_scheduler`` the tick is lagged: it resolves the
        previous launch (readback + bookkeeping) and launches the next one,
        which was pre-booked during the previous flight. The returned events
        are always the resolved step's, in generation order — UNLESS an
        ``emitter`` is set, in which case the resolved outputs are delivered
        through ``emitter`` one launch later (the GIL-convoy avoidance
        documented on ``_deferred_outputs``) and the tick returns empty
        lists.
        """
        if self.pipelined:
            return self._step_pipelined()
        seqs, is_prefill = self.scheduler.schedule()
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        token_ids = self.model_runner.run(seqs, is_prefill)
        lengths_before = [len(seq.completion_token_ids) for seq in seqs]
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        new_tokens = [
            (seq.seq_id, seq.completion_token_ids[-1])
            for seq, before in zip(seqs, lengths_before)
            if len(seq.completion_token_ids) > before
        ]
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, new_tokens, num_tokens

    # ── pipelined tick ──────────────────────────────────────────────────────

    def _step_pipelined(
        self,
    ) -> tuple[list[tuple[int, list[int]]], list[tuple[int, int]], int]:
        inflight = self._inflight
        if inflight is None:
            # Pipeline empty: one synchronous step fills it (a prefill, or a
            # decode after pool pressure deferred the booking). The full
            # scheduler policy — prefill priority, preemption — runs here.
            seqs, is_prefill = self.scheduler.schedule()
            num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
            if self._deferred_outputs is not None:
                # Consumers run during the fill step's device wait.
                self._flush_deferred_outputs()
            token_ids = self.model_runner.run(seqs, is_prefill)
            lengths_before = [len(seq.completion_token_ids) for seq in seqs]
            self.scheduler.postprocess(seqs, token_ids, is_prefill)
            new_tokens = [
                (seq.seq_id, seq.completion_token_ids[-1])
                for seq, before in zip(seqs, lengths_before)
                if len(seq.completion_token_ids) > before
            ]
            outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
            self._launch_and_book(self.scheduler.book_next(pending_append=False))
            if self.emitter is not None:
                self._deferred_outputs = (outputs, new_tokens)
                return [], [], num_tokens
            return outputs, new_tokens, num_tokens
        # Steady state: launch the booked step first when the runner can
        # chain it to the in-flight step's device tokens (jax greedy path) —
        # its enqueue then hides inside the in-flight flight instead of
        # stacking on the resolve wait. Collect the in-flight step's tokens,
        # resolve them, then book the step after the newly-launched one.
        booking = self._booked
        launched_next = None
        if (
            booking is not None
            and inflight["out"] is not None
            and getattr(self.model_runner, "can_launch_early", lambda _b: False)(booking)
        ):
            launched_next = self.model_runner.launch_booked(
                booking, prev_tokens=inflight["out"], prev_seqs=inflight["seqs"]
            )
            self._booked = None
        if self._deferred_outputs is not None:
            # The launch above was this tick's GIL-heavy phase: hand the
            # previous resolve's tokens to the emitter now, so the woken
            # consumer threads run during collect's device wait.
            self._flush_deferred_outputs()
        token_ids = self._collect_inflight(inflight)
        rows = inflight["rows"]
        seq_rows = inflight["seqs"] if rows is None else [inflight["seqs"][i] for i in rows]
        outputs, new_tokens = self.scheduler.resolve_decoded(seq_rows, token_ids)
        if launched_next is not None:
            self._inflight = launched_next
            nxt = self.scheduler.book_next(pending_append=True)
            if nxt is not None:
                self.model_runner.stage_booking(nxt)
            self._booked = nxt
        else:
            booking = self._booked
            if booking is None:
                # No booking survived (pool pressure deferred it, or a prefill
                # was admitted): retry now that the resolve has run — it may
                # have freed blocks or finished sequences.
                booking = self.scheduler.book_next(pending_append=False)
            self._launch_and_book(booking)
        if self.emitter is not None:
            # Defer past the next tick's launch (see _deferred_outputs).
            self._deferred_outputs = (outputs, new_tokens)
            return [], [], -inflight["n"]
        return outputs, new_tokens, -inflight["n"]

    def _flush_deferred_outputs(self) -> None:
        if self._deferred_outputs is not None and self.emitter is not None:
            outputs, new_tokens = self._deferred_outputs
            self._deferred_outputs = None
            self.emitter(outputs, new_tokens)

    def flush_deferred_outputs(self) -> None:
        """Emit any deferred resolved outputs now (the session's idle path)."""
        self._flush_deferred_outputs()

    def _launch_and_book(self, booking: dict | None) -> None:
        """Stage + launch one booking, then book the step after it.

        The end-of-tick booking happens right after the launch, so its
        host-side work (block allocation, metadata staging) executes during
        the flight it just started — that is the pipeline's overlap.
        """
        if booking is not None:
            self.model_runner.stage_booking(booking)
        self._inflight = self.model_runner.launch_booked(booking)
        self._booked = None
        if self._inflight is not None:
            nxt = self.scheduler.book_next(pending_append=True)
            if nxt is not None:
                self.model_runner.stage_booking(nxt)
            self._booked = nxt

    def _collect_inflight(self, inflight: dict) -> list[int]:
        """Materialize the in-flight step's sampled tokens (blocking once).

        On cuda this is the pipeline's only wait: the event recorded after
        the DtoH readback fires when the device has finished the step; the
        host has spent the interval publishing the previous step, draining
        commands, and booking/staging the next one. Elsewhere the tokens
        were materialized at launch.
        """
        if inflight["tokens"] is not None:
            return inflight["tokens"]
        inflight["event"].synchronize()
        inflight["tokens"] = inflight["out"][: inflight["n"]].tolist()
        return inflight["tokens"]

    def step(self) -> tuple[list[tuple[int, list[int]]], int]:
        outputs, _, num_tokens = self.step_stream()
        return outputs, num_tokens

    def is_finished(self) -> bool:
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
    ) -> list[dict[str, Any]]:
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs: dict[int, list[int]] = {}
        while not self.is_finished():
            finished, _ = self.step()
            for seq_id, token_ids in finished:
                outputs[seq_id] = token_ids
        return [
            {
                "text": None if self.tokenizer is None else self.tokenizer.decode(token_ids),
                "token_ids": token_ids,
            }
            for token_ids in (outputs[seq_id] for seq_id in sorted(outputs))
        ]
