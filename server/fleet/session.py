"""Fleet streaming adapter: per-request streams over one shared engine.

``FleetSession`` mirrors ``Session``'s per-request streaming contract
(``generate`` / ``generate_ids`` with a stats dict) on top of the vendored
continuous-batching engine (``LLMEngine``), so the HTTP layer drives either
engine through the same shape and the OpenAI surface is identical.

Concurrency model: ONE engine thread owns all scheduler state. Requests
submit ``("add", ...)`` commands through a queue and consume their own token
events from a per-request subscriber queue; the engine thread publishes the
newly sampled tokens after every step, so concurrent streams batch
continuously (the 2c gate). Aborts — the consumer closed the stream — are
commands too, and a ``_Ticket`` carries the request identity so an abort
that arrives before the scheduler has even seen the request still cancels
it (abort-before-schedule).

No silent fallbacks: unsupported request features raise loudly (``seed``),
and an engine-thread failure is pushed to every live subscriber as an error
event before the thread dies.
"""

from __future__ import annotations

import queue
import threading
from typing import Any, Iterator

from ..detokenize import stream_text, stream_text_batches
from ..engine import GenerateParams
from .engine import LLMEngine
from .engine.cudagraphs import BATCH_BUCKETS
from .sampling_params import SamplingParams

__all__ = ["FleetSession"]


class _Ticket:
    """Request identity handed to the engine thread; resolved lazily.

    ``seq_id`` is set by the engine thread when the add command runs; an
    abort that arrives earlier marks the ticket cancelled, and the add is
    skipped entirely when the engine thread reaches it.
    """

    __slots__ = ("seq_id", "cancelled", "ignore_eos")

    def __init__(self, ignore_eos: bool) -> None:
        self.seq_id: int | None = None
        self.cancelled = False
        self.ignore_eos = ignore_eos


class FleetSession:
    """Per-request streaming facade over one shared, batched ``LLMEngine``."""

    def __init__(
        self,
        model: Any,
        *,
        model_config: dict[str, Any],
        tokenizer: Any | None = None,
        **config_kwargs: Any,
    ) -> None:
        self.engine = LLMEngine(model, model_config=model_config, tokenizer=tokenizer, **config_kwargs)
        self._commands: queue.SimpleQueue = queue.SimpleQueue()
        # Subscriber queues and tickets live ONLY on the engine thread
        # (registered in _add, removed at finish/abort) — no lock needed.
        self._subscribers: dict[int, queue.SimpleQueue] = {}
        self._tickets: dict[int, _Ticket] = {}
        # Coalesced token publishing: per-subscriber buffers flushed as one
        # ("tokens", list) event every _publish_batch_limit tokens instead of
        # one ("token", int) per token. Each event wakes the request's
        # handler thread — at c16 the per-token wakes were the engine
        # thread's dominant GIL contention (measured 5-33ms step-spacing
        # oscillation); coalescing holds the wake count near 4/tick.
        self._pending_tokens: dict[int, list[int]] = {}
        self._pending = 0  # commands enqueued but not yet drained
        self._stopping = False
        self._cond = threading.Condition()
        self._thread = threading.Thread(target=self._loop, name="fleet-engine", daemon=True)
        # Resolved outputs come back through _publish at the engine's chosen
        # emit point (after each launch — see LLMEngine._deferred_outputs)
        # instead of immediately after each tick.
        self.engine.emitter = self._publish
        self._thread.start()

    @property
    def tokenizer(self) -> Any | None:
        """Uniform surface with ``Session``: the HTTP layer reads it for chat templates."""
        return self.engine.tokenizer

    # ── per-request streaming contract (mirrors Session) ────────────────────

    def generate(
        self,
        prompt: str | list[int],
        params: GenerateParams | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Iterator[str]:
        """Stream decoded completion text chunks as generation proceeds.

        Same contract as ``Session.generate``: deltas come from incremental
        decode, a stop-string truncation ends the stream (overriding
        ``finish_reason`` to ``"stop"``), and closing the generator early
        aborts the request inside the shared engine.
        """
        if self.engine.tokenizer is None:
            raise RuntimeError("FleetSession requires a tokenizer to stream text")
        params = params or GenerateParams()
        token_stream = self.generate_ids(prompt, params, stats)
        yield from stream_text(self.engine.tokenizer, token_stream, params.stop, stats)

    def generate_batches(
        self,
        prompt: str | list[int],
        params: GenerateParams | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Iterator[str]:
        """Stream decoded text deltas, one yield per drained token batch.

        The HTTP layer's per-token cost (queue hop, JSON chunk, socket
        write) is the fleet engine's bottleneck under load, so each queue
        handoff carries every token published for this request since the
        last drain and the text deltas are joined per batch. Semantics are
        ``generate``'s exactly (``stream_text_batches`` feeds per token);
        under no load each batch is a single token and the streams are
        chunk-identical.
        """
        if self.engine.tokenizer is None:
            raise RuntimeError("FleetSession requires a tokenizer to stream text")
        params = params or GenerateParams()
        batch_stream = self.generate_id_batches(prompt, params, stats)
        yield from stream_text_batches(self.engine.tokenizer, batch_stream, params.stop, stats)

    def generate_id_batches(
        self,
        prompt: str | list[int],
        params: GenerateParams | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Iterator[list[int]]:
        """Yield batches of sampled token ids (excludes the prompt).

        One blocking ``events.get()`` per batch, then a ``get_nowait`` drain
        of everything already queued behind it — one queue hop per batch
        instead of per token. Under no load the drain finds nothing and the
        batch is a single token. The stats/EOS contract is ``generate_ids``'s
        exactly (EOS and beyond-budget tokens are consumed, never yielded);
        ``generate_ids`` is this generator flattened.
        """
        params = params or GenerateParams()
        sampling = self._sampling_params(params)
        prompt_ids = self._encode(prompt)
        if stats is not None:
            stats["prompt_tokens"] = len(prompt_ids)
        ticket, events = self._submit(prompt_ids, sampling)
        completion_tokens = 0
        try:
            while True:
                kind, payload = events.get()
                batch: list[int] = []
                while kind == "tokens":
                    for token in payload:
                        if completion_tokens < sampling.max_tokens:
                            completion_tokens += 1
                            if token != self.eos or sampling.ignore_eos:
                                batch.append(token)
                    try:
                        kind, payload = events.get_nowait()
                    except queue.Empty:
                        break
                if batch:
                    yield batch
                if kind == "tokens":
                    continue  # drain ran dry; block on the next event
                if kind == "error":
                    raise RuntimeError(f"fleet engine failed: {payload}")
                # done
                if stats is not None and payload != "aborted":
                    stats["completion_tokens"] = completion_tokens
                    stats["finish_reason"] = payload
                return
        finally:
            self._cancel(ticket)

    def generate_ids(
        self,
        prompt: str | list[int],
        params: GenerateParams | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Iterator[int]:
        """Yield sampled token ids one at a time (excludes the prompt).

        Fills ``stats`` exactly like ``Session.generate_ids``:
        ``prompt_tokens`` up front; ``completion_tokens`` (including a
        terminating EOS, which is consumed, never yielded) and
        ``finish_reason`` (``"stop"`` on EOS, ``"length"`` when the budget
        is exhausted) as the request completes.
        """
        for batch in self.generate_id_batches(prompt, params, stats):
            yield from batch

    # ── lifecycle ───────────────────────────────────────────────────────────

    def warmup(
        self, concurrency: int = 16, shapes: list[int] | None = None
    ) -> None:
        """Warm the serving hot paths before the listener opens.

        Without this, the FIRST mid-flight prefill of each new varlen shape
        class pays a Triton JIT (~0.3 s) and the first decode of each batch
        bucket pays a CUDA-graph capture — both inside serving latency (the
        session engine's ``warm_compile`` contract, applied to the fleet
        engine; vLLM does the same at startup). The decode bucket set is
        bounded by the HTTP concurrency cap and ``max_num_seqs``: the
        engine's live batch never exceeds the open-stream count nor the
        configured per-step sequence ceiling, so larger buckets could never
        be used. The Triton JIT key specializes integer arguments into
        ``==1`` / ``%16==0`` / other, so the default prefill lengths (a
        typical prompt, 16, 1) cover all three classes and any later value
        in the same class is a cache hit; the width classes warm block
        tables spanning 2 / 3+ columns, capped so total captures stay
        within ``DecodeGraphCache.max_graphs``. Everything here is device-
        and kernel-neutral orchestration — the same paths real requests
        drive; prompts are all-zero ids (valid in any vocabulary) and the
        batches run with ``max_tokens=2, ignore_eos=True``.
        """
        if concurrency <= 0:
            return
        shapes = [12, 16, 1] if shapes is None else list(shapes)
        if not shapes:
            return
        block_size = self.engine.config.kvcache_block_size
        max_len = self.engine.config.max_model_len
        # The live batch never exceeds the open-stream count nor the
        # configured per-step sequence ceiling.
        cap = min(concurrency, self.engine.config.max_num_seqs)
        buckets = [b for b in BATCH_BUCKETS if b <= cap]
        # Keep total captures within DecodeGraphCache's max_graphs (8): the
        # bucket set plus the width classes must not thrash the LRU.
        widths = [w for w in (2, 4) if w * block_size + 8 <= max_len]
        if len(buckets) + len(widths) > 8:
            widths = widths[: max(8 - len(buckets), 0)]
        for b in buckets:
            self._run_warm_batch([[0] * shapes[i % len(shapes)] for i in range(b)])
        for n in shapes[1:]:  # the remaining shape classes at bucket 1
            self._run_warm_batch([[0] * n])
        for w in widths:  # block tables spanning 2 / 3+ columns
            self._run_warm_batch([[0] * (w * block_size - block_size // 2)])

    def _run_warm_batch(self, prompts: list[list[int]]) -> None:
        """Run one synthetic warm batch through the engine thread."""
        sampling = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)
        streams = []
        for prompt in prompts:
            ticket, events = self._submit(prompt, sampling)
            streams.append(events)
        for events in streams:
            while True:
                kind, payload = events.get()
                if kind == "error":
                    raise RuntimeError(f"fleet engine failed during warmup: {payload}")
                if kind == "done":
                    break

    def close(self) -> None:
        """Stop the engine thread. In-flight requests are abandoned."""
        with self._cond:
            self._stopping = True
            self._cond.notify()
        self._thread.join()

    def __enter__(self) -> FleetSession:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    @property
    def eos(self) -> int:
        return self.engine.config.eos

    # ── internals: request plumbing ─────────────────────────────────────────

    def _sampling_params(self, params: GenerateParams) -> SamplingParams:
        if params.seed is not None:
            raise ValueError("seed is not supported by the fleet engine yet")
        return SamplingParams(
            temperature=params.temperature,
            max_tokens=params.max_new_tokens,
            top_k=params.top_k,
            top_p=params.top_p,
        )

    def _encode(self, prompt: str | list[int]) -> list[int]:
        if isinstance(prompt, str):
            if self.engine.tokenizer is None:
                raise RuntimeError("String prompts require a tokenizer")
            return list(self.engine.tokenizer.encode(prompt))
        return [int(token) for token in prompt]

    def _submit(
        self, prompt_ids: list[int], sampling: SamplingParams
    ) -> tuple[_Ticket, queue.SimpleQueue]:
        # SimpleQueue, not queue.Queue: every published token crosses this
        # queue under the GIL — the C implementation's get/put is several
        # times cheaper than the Python-level Condition machinery, and the
        # drain loop in generate_id_batches hammers get_nowait.
        events: queue.SimpleQueue = queue.SimpleQueue()
        ticket = _Ticket(sampling.ignore_eos)
        with self._cond:
            self._pending += 1
            self._commands.put(("add", ticket, prompt_ids, sampling, events))
            self._cond.notify()
        return ticket, events

    def _cancel(self, ticket: _Ticket) -> None:
        with self._cond:
            self._pending += 1
            self._commands.put(("abort", ticket))
            self._cond.notify()

    # ── internals: the engine thread ────────────────────────────────────────

    def _loop(self) -> None:
        while True:
            self._drain()
            if self._stopping:
                break
            if self.engine.is_finished():
                # The last tick deferred its outputs to the emitter (past the
                # next launch, which will never come now) — hand them over
                # before idling.
                self.engine.flush_deferred_outputs()
                with self._cond:
                    if self._pending > 0 or self._stopping:
                        continue
                    self._cond.wait()
                continue
            try:
                finished, new_tokens, _ = self.engine.step_stream()
            except Exception as error:  # noqa: BLE001 — fail every live stream loudly
                self._fail_all(error)
                raise
            self._publish(finished, new_tokens)

    def _drain(self) -> None:
        while True:
            try:
                command = self._commands.get_nowait()
            except queue.Empty:
                return
            with self._cond:
                self._pending -= 1
            kind = command[0]
            if kind == "add":
                self._add(command)
            elif kind == "abort":
                self._abort(command)
            else:  # pragma: no cover — commands are internal
                raise RuntimeError(f"unknown fleet command {kind!r}")

    def _add(self, command: tuple[Any, ...]) -> None:
        _, ticket, prompt_ids, sampling, events = command
        if ticket.cancelled:
            events.put(("done", "aborted"))
            return
        seq = self.engine.add_request(prompt_ids, sampling)
        ticket.seq_id = seq.seq_id
        self._subscribers[seq.seq_id] = events
        self._tickets[seq.seq_id] = ticket

    def _abort(self, command: tuple[Any, ...]) -> None:
        _, ticket = command
        if ticket.cancelled:
            return
        if ticket.seq_id is None:
            ticket.cancelled = True  # add not drained yet; it will no-op
            return
        # Through the engine, not the scheduler directly: with the pipelined
        # scheduler the engine defers deallocation for sequences whose KV the
        # in-flight step is still writing.
        if self.engine.abort(ticket.seq_id):
            self._finish(ticket.seq_id, "aborted")

    def _publish_batch_limit(self) -> int:
        """Tokens to accumulate per subscriber before one wake event.

        Scales with the live decode batch so the TOTAL wake count per tick
        stays roughly constant (~4) as concurrency grows; capped so a very
        large batch cannot add hundreds of ms of token-delivery latency.
        """
        running = len(self.engine.scheduler.running)
        return min(8, max(1, running // 4))

    def _flush_pending(self, seq_id: int) -> None:
        """Hand a subscriber its accumulated tokens (order before 'done')."""
        pending = self._pending_tokens.pop(seq_id, None)
        if pending:
            events = self._subscribers.get(seq_id)
            if events is not None:
                events.put(("tokens", pending))

    def _publish(
        self,
        finished: list[tuple[int, list[int]]],
        new_tokens: list[tuple[int, int]],
    ) -> None:
        batch_limit = self._publish_batch_limit()
        for seq_id, token in new_tokens:
            events = self._subscribers.get(seq_id)
            if events is None:
                continue
            pending = self._pending_tokens.get(seq_id)
            if pending is None:
                pending = self._pending_tokens[seq_id] = []
            pending.append(token)
            if len(pending) >= batch_limit:
                del self._pending_tokens[seq_id]
                events.put(("tokens", pending))
        for seq_id, completion in finished:
            # The final tokens were published above through the pending
            # buffer; flush it so they precede the 'done' event.
            self._flush_pending(seq_id)
            ticket = self._tickets.get(seq_id)
            stopped_on_eos = (
                ticket is not None
                and not ticket.ignore_eos
                and completion[-1] == self.eos
            )
            self._finish(seq_id, "stop" if stopped_on_eos else "length")

    def _finish(self, seq_id: int, reason: str) -> None:
        self._flush_pending(seq_id)
        events = self._subscribers.pop(seq_id, None)
        self._tickets.pop(seq_id, None)
        if events is not None:
            events.put(("done", reason))

    def _fail_all(self, error: Exception) -> None:
        for seq_id in list(self._subscribers):
            self._flush_pending(seq_id)
            events = self._subscribers.pop(seq_id)
            events.put(("error", f"{type(error).__name__}: {error}"))
        self._tickets.clear()
