"""Minimal OpenAI-compatible HTTP server over either engine.

Deliberately thin: the substance lives in the engines. ``--engine session``
runs the per-request Session shim (one decode loop per request, serialized
through the concurrency cap); ``--engine fleet`` runs the continuous-batching
``FleetSession`` (one shared engine step carries every scheduled sequence).
Both speak the same per-request streaming contract
(``generate(prompt, params, stats) -> Iterator[str]``), so this module only
speaks HTTP/SSE and caps concurrency. Uses only the standard library so
serving adds zero dependencies.

Endpoints:
- ``GET  /health``               liveness
- ``GET  /v1/models``            minimal model listing
- ``POST /v1/completions``       text completion (``stream`` supported, SSE)
- ``POST /v1/chat/completions``  chat completion (``stream`` supported, SSE)
- ``POST /v1/classify``          token classification (classifier checkpoints)

The served kind comes from the checkpoint metadata (``id2label`` marks a
token classifier — see ``server.classify``); each kind serves its own route
and rejects the other with a 400. Classification loads the same compiled MLX
artifact forward-only and decodes label paths with the constrained Viterbi
decoder (or raw argmax on request).

Dynamic batching: session mode interleaves concurrent requests through a
bounded semaphore (each request streams its own decode over shared weights);
fleet mode batches them inside the engine — the semaphore only bounds HTTP
worker threads, not engine batching. Encoder mode drains concurrent classify
requests into real batches inside the engine (the concurrency cap does not
apply to it), so its batching is only as good as the arrival concurrency.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

from .engine import GenerateParams, Session
from .response_parsers import ParserSpec, chat_stream_events, parse_full_text


class _BacklogHTTPServer(ThreadingHTTPServer):
    # `request_queue_size` is consumed inside TCPServer.__init__ (socket.listen),
    # so it must be a class attribute — setting it on the instance is too late.
    request_queue_size = 256

if TYPE_CHECKING:
    from .fleet.session import FleetSession

    _AnySession = Session | FleetSession
else:  # the handlers treat both engines uniformly (duck-typed contract)
    _AnySession = Any

__all__ = ["serve", "main"]


def _render_chat(session: _AnySession, messages: list[dict[str, Any]]) -> str:
    """Apply the checkpoint's chat template when available, else a naive join."""
    tokenizer = session.tokenizer
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            if isinstance(rendered, str) and rendered:
                return rendered
        except Exception:
            pass
    parts = [f"{message.get('role', 'user')}: {message.get('content', '')}" for message in messages]
    return "\n".join(parts) + "\nassistant:"


def _params_from_body(body: dict[str, Any]) -> GenerateParams:
    stop = body.get("stop") or ()
    if isinstance(stop, str):
        stop = (stop,)
    return GenerateParams(
        max_new_tokens=int(body.get("max_tokens") or body.get("max_new_tokens") or 64),
        temperature=float(body.get("temperature", 1.0)),
        top_k=int(body["top_k"]) if body.get("top_k") is not None else None,
        top_p=float(body["top_p"]) if body.get("top_p") is not None else None,
        seed=int(body["seed"]) if body.get("seed") is not None else None,
        stop=tuple(str(value) for value in stop),
    )


class _ServeState:
    """Shared server state: one engine, a concurrency cap, request bookkeeping.

    ``kind`` is ``"generation"`` or ``"token_classification"``. For the
    session engine the two are mutually exclusive per server — a classifier
    never populates ``session`` and a generator never populates ``classify``;
    the encoder engine populates ``session`` with a batched token-classification
    engine (``classify`` stays ``None`` and ``/v1/classify`` takes the pooling
    contract). ``per_request_slots`` is False for engines that batch internally
    (the encoder engine): the semaphore would serialize the very requests the
    engine is trying to batch.
    """

    _TASK_NAMES = {
        "generation": "text-generation",
        "token_classification": "token-classification",
    }

    def __init__(
        self,
        session: _AnySession | None,
        model_name: str,
        max_concurrency: int,
        *,
        kind: str = "generation",
        classify: Any | None = None,
        parsers: ParserSpec | None = None,
        per_request_slots: bool = True,
    ) -> None:
        self.session = session
        self.model_name = model_name
        self.max_concurrency = max(1, int(max_concurrency))
        self.slots = threading.BoundedSemaphore(self.max_concurrency)
        self.kind = kind
        self.classify = classify
        self.parsers = parsers
        # Engines that batch internally (encoder) provide their own
        # backpressure through the queued future; a per-request slot cap would
        # throttle arrivals below the batch size and defeat batching.
        self.per_request_slots = bool(per_request_slots)

    @property
    def task(self) -> str:
        return self._TASK_NAMES.get(self.kind, self.kind)


def _sse_chunks(state: _ServeState, kind: str, prompt: str, body: dict[str, Any]) -> Iterator[str]:
    """Stream a completion as OpenAI-style SSE chunks (``kind``: chat or completion)."""
    request_id = f"cmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    object_name = "chat.completion.chunk" if kind == "chat" else "text_completion.chunk"
    params = _params_from_body(body)
    stream_options = body.get("stream_options")
    include_usage = isinstance(stream_options, dict) and bool(stream_options.get("include_usage"))

    def chunk(delta: dict[str, Any], finish_reason: str | None = None) -> str:
        payload = {
            "id": request_id,
            "object": object_name,
            "created": created,
            "model": state.model_name,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        return f"data: {json.dumps(payload)}\n\n"

    # The content chunk is the hot path (one per yield; the fleet engine
    # yields one batch per queue drain — several tokens under load), and
    # json.dumps of the whole payload re-serializes the request-constant
    # fields every time. Bake the constant prefix once and wrap only the
    # content string: byte-identical output, a fraction of the serializing
    # and dict-building work per token under the GIL.
    content_head = (
        'data: {"id": ' + json.dumps(request_id)
        + ', "object": ' + json.dumps(object_name)
        + f', "created": {created}'
        + ', "model": ' + json.dumps(state.model_name)
        + ', "choices": [{"index": 0, "delta": {"content": '
    )
    content_tail = '}, "finish_reason": null}]}\n\n'

    stats: dict[str, Any] = {}
    # Response parsers apply to the chat surface only; /v1/completions keeps
    # raw completion semantics. parser=None → plain {"content": ...} deltas,
    # byte-identical to the pre-parser behavior.
    parser = state.parsers.build() if kind == "chat" and state.parsers else None
    yield chunk({"role": "assistant"} if kind == "chat" else {})
    # The fleet engine streams in batches (one yield per queue drain — several
    # tokens under load); engines without a batch surface stream per token.
    # Parsed deltas always take the generic chunk path (the parser emits
    # variable events); raw text takes the pre-serialized fast path.
    batches = getattr(state.session, "generate_batches", None)
    source = (
        batches(prompt, params, stats)
        if batches is not None
        else state.session.generate(prompt, params, stats)
    )
    if parser is None:
        for text in source:
            yield content_head + json.dumps(text) + content_tail
    else:
        for text in source:
            for delta in chat_stream_events(parser, text):
                yield chunk(delta)
        for delta in chat_stream_events(parser, "", finish=True):
            yield chunk(delta)
    yield chunk({}, finish_reason=stats.get("finish_reason", "stop"))
    if include_usage:
        prompt_tokens = int(stats.get("prompt_tokens", 0))
        completion_tokens = int(stats.get("completion_tokens", 0))
        usage_payload = {
            "id": request_id,
            "object": object_name,
            "created": created,
            "model": state.model_name,
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
        yield f"data: {json.dumps(usage_payload)}\n\n"
    yield "data: [DONE]\n\n"


def _full_completion(state: _ServeState, prompt: str, body: dict[str, Any]) -> dict[str, Any]:
    params = _params_from_body(body)
    stats: dict[str, Any] = {}
    pieces: list[str] = []
    # Same dispatch as _sse_chunks: batch-yielding engines when available,
    # per-token engines otherwise.
    batches = getattr(state.session, "generate_batches", None)
    source = (
        batches(prompt, params, stats)
        if batches is not None
        else state.session.generate(prompt, params, stats)
    )
    for text in source:
        pieces.append(text)
    prompt_tokens = int(stats.get("prompt_tokens", 0))
    completion_tokens = int(stats.get("completion_tokens", 0))
    return {
        "object": "text_completion",
        "model": state.model_name,
        "choices": [
            {
                "index": 0,
                "text": "".join(pieces),
                "finish_reason": stats.get("finish_reason", "stop"),
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


class _Handler(BaseHTTPRequestHandler):
    server_version = "axon-serve/0.1"
    state: _ServeState

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        return  # keep stdout clean; override for access logs

    # ── routing ─────────────────────────────────────────────────────────────

    def do_GET(self) -> None:  # noqa: N802 - stdlib name
        if self.path in {"/health", "/healthz"}:
            self._send_json({"ok": True, "model": self.state.model_name, "task": self.state.task})
            return
        if self.path == "/v1/models":
            self._send_json(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.state.model_name,
                            "object": "model",
                            "owned_by": "axon",
                            "task": self.state.task,
                        }
                    ],
                }
            )
            return
        self._send_error(404, f"not found: {self.path}")

    def do_POST(self) -> None:  # noqa: N802 - stdlib name
        try:
            body = self._read_json_body()
        except ValueError as error:
            self._send_error(400, str(error))
            return
        try:
            if self.path == "/v1/completions":
                self._completion(body)
                return
            if self.path == "/v1/chat/completions":
                self._chat_completion(body)
                return
            if self.path == "/v1/classify":
                self._classify(body)
                return
        except Exception as error:  # noqa: BLE001 - convert to HTTP error
            self._send_error(500, f"{type(error).__name__}: {error}")
            return
        self._send_error(404, f"not found: {self.path}")

    # ── endpoint bodies ─────────────────────────────────────────────────────

    def _classify(self, body: dict[str, Any]) -> None:
        inputs = body.get("input")
        if not (isinstance(inputs, str) or isinstance(inputs, list)):
            self._send_error(400, "'input' must be a string or a list of strings")
            return
        if isinstance(inputs, list) and any(not isinstance(item, str) for item in inputs):
            self._send_error(400, "'input' list entries must be strings")
            return
        gate = self.state.slots if self.state.per_request_slots else nullcontext()
        with gate:
            try:
                outputs = self.state.session.classify(inputs)
            except ValueError as error:
                self._send_error(400, str(error))
                return
            except Exception as error:  # noqa: BLE001 - convert to HTTP error
                self._send_error(500, f"{type(error).__name__}: {error}")
                return
        entries = list(inputs) if isinstance(inputs, list) else [inputs]
        prompt_tokens = 0
        data = []
        for index, (rows, _text) in enumerate(zip(outputs, entries)):
            prompt_tokens += len(rows)
            data.append({"index": index, "object": "pooling", "data": rows})
        self._send_json(
            {
                "id": f"pool-{uuid.uuid4().hex[:24]}",
                "object": "list",
                "created": int(time.time()),
                "model": self.state.model_name,
                "data": data,
                "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
            }
        )

    def _completion(self, body: dict[str, Any]) -> None:
        if self.state.kind != "generation":
            self._send_error(
                400,
                f"{self.state.model_name} is a token-classification model; use /v1/classify",
            )
            return
        prompt = body.get("prompt")
        if not isinstance(prompt, str):
            self._send_error(400, "'prompt' must be a string")
            return
        self._generate_response(prompt, body, kind="text_completion")

    def _chat_completion(self, body: dict[str, Any]) -> None:
        if self.state.kind != "generation":
            self._send_error(
                400,
                f"{self.state.model_name} is a token-classification model; use /v1/classify",
            )
            return
        messages = body.get("messages")
        if not isinstance(messages, list):
            self._send_error(400, "'messages' must be a list")
            return
        prompt = _render_chat(self.state.session, messages)
        self._generate_response(prompt, body, kind="chat")

    def _classify(self, body: dict[str, Any]) -> None:
        if self.state.kind != "token_classification":
            self._send_error(
                400,
                f"{self.state.model_name} is a generation model; use /v1/completions "
                "or /v1/chat/completions",
            )
            return
        raw = body.get("input", body.get("texts", body.get("text")))
        if isinstance(raw, str):
            texts = [raw]
        elif isinstance(raw, list) and all(isinstance(item, str) for item in raw):
            texts = raw
        else:
            self._send_error(400, "'input' must be a string or a list of strings")
            return
        if not texts:
            self._send_error(400, "'input' must contain at least one text")
            return
        if self.state.classify is not None:
            decoder = body.get("decoder", "viterbi")
            if decoder not in ("viterbi", "argmax"):
                self._send_error(400, "'decoder' must be 'viterbi' or 'argmax'")
                return
            max_length = body.get("max_length")
            if max_length is not None and not isinstance(max_length, int):
                self._send_error(400, "'max_length' must be an integer")
                return
        elif body.get("decoder") is not None or body.get("max_length") is not None:
            self._send_error(
                400,
                "the batched encoder engine has no label decoder; 'decoder' and "
                "'max_length' apply to the session engine's classify path",
            )
            return
        gate = self.state.slots if self.state.per_request_slots else nullcontext()
        with gate:
            try:
                if self.state.classify is not None:
                    results = self.state.classify.classify(
                        texts, decoder=decoder, max_length=max_length
                    )
                else:
                    outputs = self.state.session.classify(texts)
            except ValueError as error:
                self._send_error(400, str(error))
                return
            except Exception as error:  # noqa: BLE001 - convert to HTTP error
                self._send_error(500, f"{type(error).__name__}: {error}")
                return
        if self.state.classify is not None:
            total = sum(int(item["usage"]["input_tokens"]) for item in results)
            self._send_json(
                {
                    "object": "list",
                    "model": self.state.model_name,
                    "data": [
                        {"index": index, **result} for index, result in enumerate(results)
                    ],
                    "usage": {"input_tokens": total},
                }
            )
            return
        # Batched encoder engine: vLLM /pooling-style payload of per-token
        # class-probability rows.
        prompt_tokens = 0
        data = []
        for index, rows in enumerate(outputs):
            prompt_tokens += len(rows)
            data.append({"index": index, "object": "pooling", "data": rows})
        self._send_json(
            {
                "id": f"pool-{uuid.uuid4().hex[:24]}",
                "object": "list",
                "model": self.state.model_name,
                "data": data,
                "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
            }
        )

    def _generate_response(self, prompt: str, body: dict[str, Any], *, kind: str) -> None:
        if body.get("stream"):
            self._respond_sse(prompt, body, kind=kind)
            return
        with self.state.slots:
            payload = _full_completion(self.state, prompt, body)
        if kind == "chat":
            text = payload["choices"][0]["text"]
            message: dict[str, Any] = {"role": "assistant", "content": text}
            if self.state.parsers:
                message = parse_full_text(self.state.parsers.build(), text)
            payload = {
                "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
                "object": "chat.completion",
                "model": self.state.model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": payload["choices"][0]["finish_reason"],
                    }
                ],
                "usage": payload["usage"],
            }
        self._send_json(payload)

    def _respond_sse(self, prompt: str, body: dict[str, Any], *, kind: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        with self.state.slots:
            for payload in _sse_chunks(self.state, kind, prompt, body):
                self.wfile.write(payload.encode("utf-8"))
                self.wfile.flush()

    # ── plumbing ────────────────────────────────────────────────────────────

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            raise ValueError("request body required")
        raw = self.rfile.read(length)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("request body must be a JSON object")
        return parsed

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_error(self, status: int, message: str) -> None:
        self._send_json({"error": {"message": message, "code": status}}, status=status)


def _fleet_session(
    axon_path: Path,
    *,
    checkpoint_dir: Path | str | None,
    dtype: str | None,
    device: str | None = None,
    max_model_len: int | None = None,
    max_num_seqs: int | None = None,
    num_kvcache_blocks: int | None = None,
    pool_memory_fraction: float | None = None,
    kv_kernel: str | None = None,
    norm_kernel: str | None = None,
    act_kernel: str | None = None,
    cache_kernel: str | None = None,
    enforce_eager: bool | None = None,
    pipelined_scheduler: bool | None = None,
    backend_intrinsics: str | None = None,
    backend: str = "torch",
) -> "FleetSession":
    """Build the continuous-batching engine over a serving-profile artifact."""
    from .engine import Session as _Session
    from .fleet.session import FleetSession
    from .loading import (
        JAX_PAGED_INTRINSICS,
        TORCH_PAGED_INTRINSICS,
        default_checkpoint_dir,
        load_jax_model,
        load_model_config,
        load_torch_model,
    )

    if backend not in ("torch", "jax"):
        raise ValueError(
            f"unknown fleet backend {backend!r}; expected 'torch' or 'jax'"
        )
    if backend == "jax" and any(
        value is not None
        for value in (kv_kernel, norm_kernel, act_kernel, cache_kernel, enforce_eager)
    ):
        raise ValueError(
            "backend='jax' accepts no torch-specific fleet options "
            "(--kv-kernel/--norm-kernel/--act-kernel/--cache-kernel/"
            "--enforce-eager are torch runner seams); "
            "the jax runner has no counterpart for them and silently ignoring "
            "them is not an option"
        )
    path = Path(axon_path)
    checkpoint = (
        Path(checkpoint_dir).resolve() if checkpoint_dir else default_checkpoint_dir(path)
    )
    target_device = device or "cpu"
    if backend == "jax":
        model = load_jax_model(
            path,
            checkpoint_dir=checkpoint,
            dtype=dtype or "float32",
            emit_profile="serving",
            # The serving profile always requires the jax paged-attention
            # intrinsic (the loader enforces the pairing in both directions);
            # None keeps the paged-only spec.
            backend_intrinsics=backend_intrinsics or JAX_PAGED_INTRINSICS,
            param_devices=(target_device,) if target_device != "cpu" else None,
        )
    else:
        model = load_torch_model(
            path,
            checkpoint_dir=checkpoint,
            dtype=dtype or "float32",
            emit_profile="serving",
            # The serving profile always requires the paged-attention intrinsic;
            # ``backend_intrinsics`` (e.g. "codegen2-torch:*,__torch_paged_attention")
            # adds the opt-in fused fast paths on top. None keeps the historical
            # paged-only spec.
            backend_intrinsics=backend_intrinsics or TORCH_PAGED_INTRINSICS,
            device=target_device,
        )
    model_config = load_model_config(checkpoint)
    # Same tokenizer path as the Session shim (one loader, one contract).
    tokenizer = _Session._load_tokenizer(None, checkpoint, path)
    sizing: dict[str, Any] = {}
    if max_model_len is not None:
        sizing["max_model_len"] = max_model_len
    if max_num_seqs is not None:
        sizing["max_num_seqs"] = max_num_seqs
    if num_kvcache_blocks is not None:
        sizing["num_kvcache_blocks"] = num_kvcache_blocks
    if pool_memory_fraction is not None:
        sizing["pool_memory_fraction"] = pool_memory_fraction
    if kv_kernel is not None:
        sizing["kv_kernel"] = kv_kernel
    if norm_kernel is not None:
        sizing["norm_kernel"] = norm_kernel
    if act_kernel is not None:
        sizing["act_kernel"] = act_kernel
    if cache_kernel is not None:
        sizing["cache_kernel"] = cache_kernel
    if enforce_eager is not None:
        sizing["enforce_eager"] = enforce_eager
    if pipelined_scheduler is not None:
        sizing["pipelined_scheduler"] = pipelined_scheduler
    return FleetSession(
        model,
        model_config=model_config,
        tokenizer=tokenizer,
        device=target_device,
        backend=backend,
        **sizing,
    )


def _encoder_session(
    axon_path: Path,
    *,
    checkpoint_dir: Path | str | None,
    dtype: str | None,
    device: str | None = None,
    max_batch_size: int | None = None,
    max_batch_wait_ms: int | None = None,
    backend: str = "torch",
) -> Any:
    """Build the batched encoder engine over an inference-profile artifact."""
    from .encoder import EncoderSession
    from .loading import default_checkpoint_dir

    if backend not in ("torch", "jax"):
        raise ValueError(
            f"unknown encoder backend {backend!r}; expected 'torch' or 'jax'"
        )
    path = Path(axon_path)
    checkpoint = (
        Path(checkpoint_dir).resolve() if checkpoint_dir else default_checkpoint_dir(path)
    )
    # dtype resolution mirrors the session engine: torch keeps its bfloat16
    # default, jax defaults to the CPU-safe float32 (pass --dtype float16 for
    # the fast path on cuda).
    dtype = dtype or ("bfloat16" if backend == "torch" else "float32")
    return EncoderSession.from_axon(
        path,
        checkpoint_dir=checkpoint,
        dtype=dtype,
        device=device or "cpu",
        max_batch_size=max_batch_size or 8,
        max_batch_wait_s=(max_batch_wait_ms or 20) / 1000.0,
        backend=backend,
    )


def serve(
    axon_path: Path | str,
    *,
    engine: str = "session",
    backend: str | None = None,
    checkpoint_dir: Path | str | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    max_concurrency: int = 2,
    dtype: str | None = None,
    warm_compile: bool = True,
    device: str | None = None,
    max_model_len: int | None = None,
    max_num_seqs: int | None = None,
    num_kvcache_blocks: int | None = None,
    pool_memory_fraction: float | None = None,
    kv_kernel: str | None = None,
    norm_kernel: str | None = None,
    act_kernel: str | None = None,
    cache_kernel: str | None = None,
    enforce_eager: bool | None = None,
    pipelined_scheduler: bool | None = None,
    backend_intrinsics: str | None = None,
    max_batch_size: int | None = None,
    max_batch_wait_ms: int | None = None,
    reasoning_parser: str | None = None,
    tool_call_parser: str | None = None,
) -> None:
    """Load the model and block serving requests (Ctrl+C to stop).

    ``engine="session"`` builds the per-request Session shim; ``engine="fleet"``
    builds the continuous-batching FleetSession over the paged serving
    artifact; ``engine="encoder"`` builds the batched token-classification
    engine over the inference-profile artifact (backend torch eager, or jax
    with bucketed shape warmup) and serves ``/v1/classify`` with the
    pooling-style per-token probability contract. A checkpoint whose metadata
    marks it a token classifier (``id2label``; see ``server.classify``) serves
    ``/v1/classify`` through the session engine instead — the fleet engine
    rejects it, since it decodes autoregressively. ``dtype`` resolution is per
    engine: MLX session float16, torch and jax paths float32 (CPU-safe) unless
    given explicitly; the classifier follows the checkpoint's declared dtype.
    ``device`` places the fleet engine's model (default cpu; for the jax fleet
    it picks the jax parameter device); the session engine selects its backend
    — and with it the device — implicitly (``--backend`` overrides the adapter:
    mlx, torch or jax), and for the torch session backend ``--device`` places
    the model (default cpu). An explicit device elsewhere in the session engine
    is rejected rather than silently ignored. ``max_model_len`` /
    ``max_num_seqs`` / ``num_kvcache_blocks`` / ``pool_memory_fraction`` /
    ``kv_kernel`` / ``norm_kernel`` / ``backend_intrinsics`` are fleet-only;
    left unset the pool sizes itself from the device's recommended memory
    minus the resident weights and decode runs the composed torch attention
    path over the eager fused-norm decomposition. ``--backend jax`` (fleet)
    compiles the jax serving artifact (paged attention over a functional
    pool, jit'd decode buckets) and runs the JaxModelRunner; the torch-only
    kernel/scheduler options are rejected with it. ``kv_kernel`` /
    ``norm_kernel`` / ``act_kernel`` / ``cache_kernel`` /
    ``backend_intrinsics`` are fleet-only;
    """
    if engine == "encoder" and backend not in (None, "mlx", "torch", "jax"):
        raise ValueError(
            f"--backend {backend!r} is not available for the encoder engine; "
            "the encoder compiles 'torch' (eager) or 'jax' (codegen2-jax "
            "inference profile) artifacts"
        )
    if engine == "fleet" and backend not in (None, "torch", "jax"):
        raise ValueError(
            f"fleet backend must be 'torch' or 'jax', got {backend!r}"
        )
    from .classify import ClassifySession, is_token_classifier
    from .loading import default_checkpoint_dir, load_model_config

    checkpoint = (
        Path(checkpoint_dir).resolve() if checkpoint_dir else default_checkpoint_dir(Path(axon_path))
    )
    is_classifier = is_token_classifier(load_model_config(checkpoint))
    model_name = Path(axon_path).stem
    parsers = (
        ParserSpec(reasoning_parser, tool_call_parser)
        if reasoning_parser or tool_call_parser
        else None
    )

    if engine == "fleet":
        if is_classifier:
            raise ValueError(
                "the fleet engine decodes autoregressively; token-classification "
                "checkpoints serve through the session engine (/v1/classify)"
            )
        session: _AnySession = _fleet_session(
            Path(axon_path),
            checkpoint_dir=checkpoint_dir,
            dtype=dtype,
            device=device,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            num_kvcache_blocks=num_kvcache_blocks,
            pool_memory_fraction=pool_memory_fraction,
            kv_kernel=kv_kernel,
            norm_kernel=norm_kernel,
            act_kernel=act_kernel,
            cache_kernel=cache_kernel,
            enforce_eager=enforce_eager,
            pipelined_scheduler=pipelined_scheduler,
            backend_intrinsics=backend_intrinsics,
            backend=backend or "torch",
        )
        if warm_compile:
            # Same build-time contract as the session engine's warm_compile:
            # pay the prefill JITs and decode-graph captures here, not inside
            # the first requests. Buckets are bounded by the concurrency cap
            # (the live batch can never exceed the open-stream count).
            warm_t0 = time.perf_counter()
            session.warmup(concurrency=max(1, int(max_concurrency)))
            print(
                f"axon-serve: fleet warmup finished in {time.perf_counter() - warm_t0:.1f}s "
                f"(prefill JIT classes + decode graphs for batch buckets <= {max_concurrency})"
            )
        state = _ServeState(session, model_name, max_concurrency, parsers=parsers)
    elif engine == "encoder":
        if backend == "mlx":
            # The session engine's default; the encoder engine resolves its
            # own documented default (torch eager).
            backend = "torch"
        fleet_only = (
            max_model_len is not None or max_num_seqs is not None
            or num_kvcache_blocks is not None or pool_memory_fraction is not None
            or kv_kernel is not None or norm_kernel is not None
            or act_kernel is not None or cache_kernel is not None
            or enforce_eager is not None or pipelined_scheduler is not None
            or backend_intrinsics is not None
        )
        if fleet_only:
            raise ValueError(
                "--max-model-len / --max-num-seqs / --num-kvcache-blocks / "
                "--pool-memory-fraction / --kv-kernel / --norm-kernel / "
                "--act-kernel / --cache-kernel / --enforce-eager / "
                "--pipelined-scheduler / --intrinsics apply to the fleet "
                "engine; the encoder engine batches plain forwards and has "
                "no KV pool"
            )
        if max_batch_size is not None and int(max_batch_size) < 1:
            raise ValueError(f"--max-batch-size must be >= 1, got {max_batch_size}")
        session = _encoder_session(
            Path(axon_path),
            checkpoint_dir=checkpoint_dir,
            dtype=dtype,
            device=device,
            max_batch_size=max_batch_size,
            max_batch_wait_ms=max_batch_wait_ms,
            backend=backend,
        )
        if warm_compile:
            warm_t0 = time.perf_counter()
            shapes = session.warmup()
            if shapes:
                print(
                    f"axon-serve: encoder warmup finished in "
                    f"{time.perf_counter() - warm_t0:.1f}s ({shapes} jax shapes)"
                )
        state = _ServeState(
            session,
            model_name,
            max_concurrency,
            kind="token_classification",
            parsers=parsers,
            per_request_slots=False,
        )
    elif engine == "session":
        if device is not None and (backend or "mlx") != "torch":
            raise ValueError(
                "--device applies to the fleet engine (or the torch session "
                "backend); the session engine otherwise picks its backend "
                "and device implicitly — pass --backend torch to "
                "place a torch session explicitly"
            )
        if backend != "mlx" and backend != "torch":
            raise ValueError(f"unknown session backend {backend!r}: expected 'mlx' or 'torch'")
        if backend == "torch" and device is None:
            raise ValueError("--backend torch requires --device (e.g. --device cuda:0)")
        fleet_only = (
            max_model_len is not None or max_num_seqs is not None
            or num_kvcache_blocks is not None or pool_memory_fraction is not None
            or kv_kernel is not None or enforce_eager is not None
            or pipelined_scheduler is not None
        )
        if fleet_only:
            raise ValueError(
                "--max-model-len / --max-num-seqs / --num-kvcache-blocks / "
                "--pool-memory-fraction / --kv-kernel / --enforce-eager / "
                "--pipelined-scheduler apply to "
                "the fleet engine; the session "
                "engine keeps a per-request cache and has no pool"
            )
        if is_classifier:
            classifier = ClassifySession.from_axon(
                axon_path,
                checkpoint_dir=checkpoint,
                dtype=dtype,
                warm_compile=warm_compile,
            )
            state = _ServeState(
                None,
                model_name,
                max_concurrency,
                kind="token_classification",
                classify=classifier,
            )
        else:
            session = Session.from_axon(
                axon_path,
                checkpoint_dir=checkpoint_dir,
                backend=backend or "mlx",
                dtype=dtype,
                emit_profile="inference",
                warm_compile=warm_compile,
                device=device or "cpu",
            )
            state = _ServeState(session, model_name, max_concurrency, parsers=parsers)
    else:
        raise ValueError(
            f"unknown engine {engine!r}: expected 'session', 'fleet' or 'encoder'"
        )
    # The engine thread's launch phase and the per-stream consumer threads
    # share the GIL; at the 5 ms default switch interval a consumer that
    # misses the device-wait window can hold the GIL a full interval and
    # push the next launch past the in-flight step's completion, which
    # drains the decode pipeline (measured as multi-ms step-time
    # oscillation at c16). A shorter interval bounds that handoff latency.
    sys.setswitchinterval(0.001)

    handler = type("_BoundHandler", (_Handler,), {"state": state})
    # socketserver's default listen backlog is 5: burst arrivals beyond that
    # get connection-reset instead of queueing. A concurrency sweep against
    # the fleet engine resets connections at >=64 simultaneous connects.
    httpd = _BacklogHTTPServer((host, port), handler)
    print(
        f"axon-serve: {model_name} on http://{host}:{port} "
        f"(engine={engine}, max_concurrency={max_concurrency})"
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m server")
    parser.add_argument("--axon", required=True, help="Path to a materialized .axon model file")
    parser.add_argument(
        "--engine",
        choices=("session", "fleet", "encoder"),
        default="session",
        help="session: per-request decode shim; fleet: continuous batching over the paged artifact; "
        "encoder: batched token-classification forwards (POST /v1/classify)",
    )
    parser.add_argument("--checkpoint", default=None, help="HF checkpoint dir (default: models/<family>)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-concurrency", type=int, default=2)
    parser.add_argument("--dtype", default=None, help="float16 on MLX, float32 on torch and jax by default")
    parser.add_argument("--backend", choices=("mlx", "torch", "jax"), default=None, help="session engine: adapter/backend to compile and serve (default mlx; the backend choice happens at compilation — each backend lowers and emits its own artifact). fleet engine: model backend (default torch; 'jax' compiles the jax serving artifact — paged attention over a functional pool — and runs the JaxModelRunner; torch-only options like --kv-kernel/--enforce-eager are rejected with it). encoder engine: 'torch' (default, eager) or 'jax' (codegen2-jax inference profile with bucketed shape warmup)")
    parser.add_argument("--device", default=None, help="fleet model placement (default cpu; for --backend jax this is the jax parameter device, e.g. cuda:0)")
    parser.add_argument("--max-model-len", type=int, default=None, help="fleet: maximum sequence length (default: 4096, capped by the checkpoint)")
    parser.add_argument("--max-num-seqs", type=int, default=None, help="fleet: maximum concurrent sequences in the engine (default 512)")
    parser.add_argument("--num-kvcache-blocks", type=int, default=None, help="fleet: KV pool blocks (default: sized from device memory minus weights)")
    parser.add_argument("--pool-memory-fraction", type=float, default=None, help="fleet: fraction of the device's recommended memory for weights + KV pool (default 0.6)")
    parser.add_argument("--kv-kernel", choices=["torch", "metal", "triton"], default=None, help="fleet: decode-attention kernel over the paged pool (default torch; metal = fused Metal kernel, mps + bf16/f32 pools + power-of-two block size; triton = fused Triton kernel, cuda + fp16/f32 pools + power-of-two head_dim)")
    parser.add_argument("--norm-kernel", choices=["torch", "triton"], default=None, help="fleet: kernel for the fused residual-add+rmsnorm sites (default torch = eager decomposition; triton = one fused Triton launch per site, cuda + fp16/f32 only)")
    parser.add_argument("--act-kernel", choices=["torch", "triton"], default=None, help="fleet: kernel for the fused swiglu + MoE-router sites (default torch = eager decomposition; triton = one fused Triton launch per site, cuda + fp16/f32 only)")
    parser.add_argument("--cache-kernel", choices=["torch", "triton"], default=None, help="fleet: K/V store stage for the paged pool (default torch = eager advanced-index put; triton = one fused Triton scatter per layer writing K and V, cuda + fp16/f32 pools + int64 slot mappings only)")
    parser.add_argument("--enforce-eager", action="store_true", help="fleet: disable decode-step CUDA-graph capture (eager decode path)")
    parser.add_argument("--pipelined-scheduler", action="store_true", help="fleet: pipelined decode scheduling — the engine keeps one decode step in flight and books the next while it runs (async token readback on cuda; removes the per-step sync stall and post-sync scheduler cost from the critical path)")
    parser.add_argument("--intrinsics", default=None, help="fleet: graph backend intrinsics spec for the serving compile (torch backend default: codegen2-torch:__torch_paged_attention only, e.g. 'codegen2-torch:*,-__torch_sdpa,__torch_paged_attention' grants the default fused fast paths minus a conflicting one plus the paged kernel; jax backend default: codegen2-jax:__jax_paged_attention only; '*' = defaults, '-name' = exclude, names may carry the __torch_/__jax_ prefix or not)")
    parser.add_argument("--max-batch-size", type=int, default=None, help="encoder: requests batched per forward (default 8)")
    parser.add_argument("--max-batch-wait-ms", type=int, default=None, help="encoder: how long the first queued request waits for company before the batch is closed (default 20)")
    parser.add_argument("--reasoning-parser", default=None, help="reasoning output format to parse (e.g. think); default: none (raw text)")
    parser.add_argument("--tool-call-parser", default=None, help="tool-call output format to parse (e.g. hermes); default: none (raw text)")
    parser.add_argument("--no-warm-compile", action="store_true")
    args = parser.parse_args(argv)
    serve(
        args.axon,
        engine=args.engine,
        backend=args.backend,
        checkpoint_dir=args.checkpoint,
        host=args.host,
        port=args.port,
        max_concurrency=args.max_concurrency,
        dtype=args.dtype,
        warm_compile=not args.no_warm_compile,
        device=args.device,
        max_batch_size=args.max_batch_size,
        max_batch_wait_ms=args.max_batch_wait_ms,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        num_kvcache_blocks=args.num_kvcache_blocks,
        pool_memory_fraction=args.pool_memory_fraction,
        kv_kernel=args.kv_kernel,
        norm_kernel=args.norm_kernel,
        act_kernel=args.act_kernel,
        cache_kernel=args.cache_kernel,
        enforce_eager=args.enforce_eager or None,
        pipelined_scheduler=args.pipelined_scheduler or None,
        backend_intrinsics=args.intrinsics,
        reasoning_parser=args.reasoning_parser,
        tool_call_parser=args.tool_call_parser,
    )


if __name__ == "__main__":
    main()
