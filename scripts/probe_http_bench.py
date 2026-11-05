#!/usr/bin/env python3
"""HTTP serving benchmark: probe an axon server or vLLM with identical traffic.

Drives one HTTP endpoint with a fixed workload at several concurrency levels
and reports request rate, token rate, and latency percentiles. Two modes:

  classify     POST per-token-classification requests. Default endpoint
               ``/v1/classify`` (axon ``--engine encoder``); pass
               ``--endpoint /pooling`` for a vLLM pooling server. Payload is
               ``{"model": ..., "input": [texts...]}`` for both — vLLM's
               ``/pooling`` and the axon ``/v1/classify`` accept the same
               shape. Tokens are counted from the response ``usage`` (falling
               back to the number of per-token rows in ``data[i].data``).
  completions  POST ``/v1/completions`` generative requests (works for both
               the axon server and ``vllm serve``). Counts output tokens from
               ``usage``; ``--stream`` also records time-to-first-token.

Each worker thread keeps one keep-alive connection (thread-local
``http.client.HTTPConnection``). Requests pull from a shared atomic counter
until the level's request budget is spent, so all concurrency levels send the
same total traffic. A few untimed warmup requests precede each level.

Every text served is drawn from a pool of distinct prompts (cycled), so
prefix-cache hits do not flatter either server beyond the first repeat.

Usage:
    CUDA_VISIBLE_DEVICES=2 python scripts/probe_http_bench.py classify \
        --url http://127.0.0.1:8000 [--endpoint /pooling] \
        [--concurrency 1 4 8 16] [--requests 48] [--num-inputs 1] \
        [--log-dir log/probe-http-<run-id>]

    CUDA_VISIBLE_DEVICES=2 python scripts/probe_http_bench.py completions \
        --url http://127.0.0.1:8000 --model qwen3 \
        [--max-tokens 128] [--stream] [--concurrency 1 4 8 16] \
        [--log-dir log/probe-http-<run-id>]
"""

from __future__ import annotations

import argparse
import http.client
import json
import statistics
import sys
import threading
import time
import urllib.parse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# PII-style prompt pool (same texts the offline bench uses, plus variants).
PROMPTS = (
    "My name is Wolfgang and I live in Berlin.",
    "Email me at wolfgang.smith@example.com or call +49 30 1234567.",
    "The patient record lists a diagnosis of hypertension on 2024-03-11.",
    "Credit card 4111 1111 1111 1111 expires 08/27, cvv 123.",
    "Please ship the order to 1600 Pennsylvania Avenue, Washington DC.",
    "Her social security number is 123-45-6789 and her IP is 192.168.1.44.",
    "Meeting notes: the API key sk-abc123 was rotated on Tuesday.",
    "Contact Dr. Anna Mueller at the clinic on Hauptstrasse 12, Munich.",
    "Invoice 4471 for customer Klaus-Dieter Weber remains unpaid since March.",
    "Forward the passport scan (passport no. C01X5T7V2P) to the compliance team.",
    "The tenant Maria Ivanova paid rent from account DE89 3704 0044 0532 0130 00.",
    "Support ticket: user j.doe@company.io cannot reset their password.",
)

GENERATIVE_PROMPTS = (
    "The future of artificial intelligence is",
    "Write a short poem about the sea.",
    "Explain recursion in one paragraph:",
    "List three uses for a paperclip:",
    "Summarize the plot of Hamlet briefly.",
    "What causes rainbows in the sky?",
    "Describe the taste of a fresh apple.",
    "How does a bicycle gear work?",
)


class _Client:
    """One worker's keep-alive connection plus the request it sends."""

    def __init__(self, host: str, port: int, timeout_s: float) -> None:
        self.host = host
        self.port = port
        self.timeout_s = timeout_s
        self._conn: http.client.HTTPConnection | None = None

    def _connection(self) -> http.client.HTTPConnection:
        if self._conn is None:
            self._conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        return self._conn

    def post(self, endpoint: str, payload: dict) -> tuple[int, dict | None, str]:
        """POST JSON; return (status, parsed-json-or-None, raw-body-snippet)."""
        body = json.dumps(payload).encode()
        for attempt in (1, 2):  # one retry on a dropped keep-alive connection
            try:
                conn = self._connection()
                conn.request(
                    "POST",
                    endpoint,
                    body=body,
                    headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
                )
                response = conn.getresponse()
                raw = response.read()
                status = response.status
                if attempt == 1 and status in (400, 408, 499, 500, 502, 503) and b"Connection" in raw[:0]:
                    pass  # statuses are real answers, not connection drops
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    parsed = None
                return status, parsed, raw[:200].decode(errors="replace")
            except (http.client.HTTPException, OSError, ConnectionError):
                self._conn = None
                if attempt == 2:
                    raise
        raise RuntimeError("unreachable")

    def post_stream(self, endpoint: str, payload: dict, on_chunk) -> tuple[int, dict | None, str]:
        """POST and consume an SSE stream, calling ``on_chunk(delta_obj)`` per event.

        The response body is consumed to its end (never abandoned mid-stream):
        leaving unread bytes on a keep-alive connection poisons the next
        request on it (``ResponseNotReady``). The final ``usage`` event wins.
        """
        body = json.dumps(payload).encode()
        try:
            conn = self._connection()
            conn.request(
                "POST",
                endpoint,
                body=body,
                headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
            )
            response = conn.getresponse()
            status = response.status
            if status != 200:
                raw = response.read()
                return status, None, raw[:200].decode(errors="replace")
            usage_event: dict | None = None
            for raw_line in response:
                line = raw_line.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    continue  # keep consuming to the end of the chunked body
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue
                on_chunk(event)
                usage = event.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens"):
                    usage_event = usage
            return status, usage_event, "" if usage_event else "stream ended without usage chunk"
        except (http.client.HTTPException, OSError, ConnectionError):
            self._conn = None
            raise


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {"p50": 0.0, "p90": 0.0, "p99": 0.0}
    ordered = sorted(values)

    def pct(fraction: float) -> float:
        index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
        return ordered[index]

    return {"p50": pct(0.50), "p90": pct(0.90), "p99": pct(0.99)}


def _run_level(
    args: argparse.Namespace,
    client_args: tuple[str, int, float],
    endpoint: str,
    payload_builder,
    concurrency: int,
    requests: int,
    warmup: int,
) -> dict:
    """Run one concurrency level; return the aggregate row."""
    counter = [0]
    lock = threading.Lock()
    stop = threading.Event()

    def next_index() -> int | None:
        with lock:
            if counter[0] >= requests:
                return None
            counter[0] += 1
            return counter[0] - 1

    latencies: list[float] = []
    ttfts: list[float] = []
    tokens_out: list[int] = []
    errors: list[str] = []
    error_lock = threading.Lock()

    def record(latency: float, tokens: int, error: str | None, ttft: float | None) -> None:
        with error_lock:
            if error:
                errors.append(error)
            else:
                latencies.append(latency)
                tokens_out.append(tokens)
                if ttft is not None:
                    ttfts.append(ttft)

    def stream_worker() -> None:
        client = _Client(*client_args)
        while not stop.is_set():
            index = next_index()
            if index is None:
                return
            payload = payload_builder(args, index, stream=True)
            first_token: list[float] = []
            output_tokens = [0]
            usage_event: list[dict] = []

            def on_chunk(event: dict) -> None:
                choices = event.get("choices") or []
                choice = choices[0] if choices else {}
                # completions streams carry choice["text"]; chat streams carry
                # choice["delta"]["content"] — accept both shapes.
                piece = choice.get("text") or (choice.get("delta") or {}).get("content")
                if piece:
                    if not first_token:
                        first_token.append(time.perf_counter())
                    output_tokens[0] += 1
                usage = event.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens"):
                    usage_event.append(usage)

            start = time.perf_counter()
            try:
                status, final_event, snippet = client.post_stream(endpoint, payload, on_chunk)
                elapsed = time.perf_counter() - start
                if status != 200:
                    record(elapsed, 0, f"HTTP {status}: {snippet}", None)
                    continue
                tokens = int(usage_event[0]["completion_tokens"]) if usage_event else output_tokens[0]
                record(elapsed, tokens, None, first_token[0] - start if first_token else None)
            except Exception as error:  # noqa: BLE001 - counted, not raised
                record(time.perf_counter() - start, 0, f"{type(error).__name__}: {error}", None)

    def plain_worker() -> None:
        client = _Client(*client_args)
        while not stop.is_set():
            index = next_index()
            if index is None:
                return
            payload = payload_builder(args, index, stream=False)
            start = time.perf_counter()
            try:
                status, parsed, snippet = client.post(endpoint, payload)
                elapsed = time.perf_counter() - start
                if status != 200:
                    record(elapsed, 0, f"HTTP {status}: {snippet}", None)
                    continue
                tokens = _response_tokens(parsed, mode=args.mode)
                if tokens is None:
                    record(elapsed, 0, f"unparseable response: {snippet}", None)
                    continue
                record(elapsed, tokens, None, None)
            except Exception as error:  # noqa: BLE001 - counted, not raised
                record(time.perf_counter() - start, 0, f"{type(error).__name__}: {error}", None)

    # warmup (untimed, single-threaded to keep the first-hit compile/caches out)
    warm_client = _Client(*client_args)
    for index in range(warmup):
        status, _parsed, snippet = warm_client.post(endpoint, payload_builder(args, index, stream=False))
        if status != 200:
            raise RuntimeError(f"warmup request failed: HTTP {status}: {snippet}")

    workers = [threading.Thread(target=stream_worker if args.stream else plain_worker) for _ in range(concurrency)]
    start = time.perf_counter()
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    wall = time.perf_counter() - start
    stop.set()

    completed = len(latencies)
    tokens = sum(tokens_out)
    latency_stats = _percentiles([t * 1000 for t in latencies])
    ttft_stats = _percentiles([t * 1000 for t in ttfts])
    row = {
        "kind": "aggregate",
        "mode": args.mode,
        "endpoint": endpoint,
        "concurrency": concurrency,
        "requested": requests,
        "completed": completed,
        "errors": len(errors),
        "wall_s": round(wall, 3),
        "req_per_s": round(completed / wall, 2) if wall > 0 else 0.0,
        "tokens": tokens,
        "tokens_per_s": round(tokens / wall, 1) if wall > 0 else 0.0,
        "latency_ms": {key: round(value, 1) for key, value in latency_stats.items()},
        "latency_mean_ms": round(statistics.fmean(latencies) * 1000, 1) if latencies else 0.0,
    }
    if args.stream and ttfts:
        row["ttft_ms"] = {key: round(value, 1) for key, value in ttft_stats.items()}
    if errors:
        row["error_samples"] = errors[:3]
    return row


def _response_tokens(parsed: dict | None, *, mode: str) -> int | None:
    """Token count from a response body (usage preferred, structure fallback)."""
    if not isinstance(parsed, dict):
        return None
    usage = parsed.get("usage")
    if isinstance(usage, dict):
        key = "prompt_tokens" if mode == "classify" else "completion_tokens"
        if isinstance(usage.get(key), int):
            return int(usage[key])
    data = parsed.get("data")
    if mode == "classify" and isinstance(data, list) and data:
        total = 0
        for entry in data:
            rows = entry.get("data") if isinstance(entry, dict) else None
            if not isinstance(rows, list):
                return None
            total += len(rows)
        return total
    if mode == "completions" and isinstance(parsed.get("choices"), list):
        text = (parsed["choices"][0] or {}).get("text", "")
        return len(text)  # crude fallback; usage normally present
    return None


def _build_classify_payload(args: argparse.Namespace, index: int, stream: bool = False) -> dict:
    inputs = [PROMPTS[(index + offset) % len(PROMPTS)] for offset in range(args.num_inputs)]
    return {"model": args.model, "input": inputs[0] if len(inputs) == 1 else inputs}  # stream ignored


def _build_completions_payload(args: argparse.Namespace, index: int, stream: bool = False) -> dict:
    payload = {
        "model": args.model,
        "prompt": GENERATIVE_PROMPTS[index % len(GENERATIVE_PROMPTS)],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }
    if stream:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("classify", "completions"))
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="server base URL")
    parser.add_argument("--endpoint", default=None, help="POST path (default: /v1/classify or /pooling for classify mode with --vllm, /v1/completions otherwise)")
    parser.add_argument("--vllm", action="store_true", help="shorthand: classify mode targets a vLLM server (/pooling endpoint)")
    parser.add_argument("--model", default="axon", help="model name to send in payloads")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--requests", type=int, default=48, help="timed requests per concurrency level")
    parser.add_argument("--warmup", type=int, default=4, help="untimed warmup requests before each level")
    parser.add_argument("--num-inputs", type=int, default=1, help="classify: strings per request")
    parser.add_argument("--max-tokens", type=int, default=128, help="completions: output budget per request")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--stream", action="store_true", help="completions: stream and record TTFT")
    parser.add_argument("--timeout", type=float, default=120.0, help="per-request timeout in seconds")
    parser.add_argument("--log-dir", default="log/probe-http", help="aggregate rows are appended to <log-dir>/results.jsonl")
    args = parser.parse_args(argv)

    parsed_url = urllib.parse.urlparse(args.url)
    if parsed_url.scheme != "http" or not parsed_url.hostname:
        parser.error(f"--url must be an http://host:port URL, got {args.url!r}")
    port = parsed_url.port or 80
    endpoint = args.endpoint or ("/pooling" if (args.mode == "classify" and args.vllm) else "/v1/completions" if args.mode == "completions" else "/v1/classify")
    client_args = (parsed_url.hostname, port, args.timeout)
    builder = _build_classify_payload if args.mode == "classify" else _build_completions_payload

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    meta = {"kind": "meta", "argv": argv, "mode": args.mode, "url": args.url, "endpoint": endpoint, "model": args.model, "started": time.time()}
    with (log_dir / "results.jsonl").open("a") as handle:
        handle.write(json.dumps(meta) + "\n")

    rows = []
    for concurrency in args.concurrency:
        print(f"[{args.mode}] concurrency={concurrency} requests={args.requests} ...", flush=True)
        row = _run_level(args, client_args, endpoint, builder, concurrency, args.requests, args.warmup)
        rows.append(row)
        with (log_dir / "results.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        ttft = f"  ttft_p50={row['ttft_ms']['p50']:.0f}ms" if "ttft_ms" in row else ""
        print(
            f"  {row['req_per_s']:.1f} req/s  {row['tokens_per_s']:.0f} tok/s"
            f"  latency p50={row['latency_ms']['p50']:.0f}ms p90={row['latency_ms']['p90']:.0f}ms"
            f"  errors={row['errors']}{ttft}",
            flush=True,
        )

    print(f"\n{'conc':>5} {'req/s':>9} {'tok/s':>10} {'p50 ms':>9} {'p90 ms':>9} {'p99 ms':>9} {'err':>4}")
    for row in rows:
        print(
            f"{row['concurrency']:>5} {row['req_per_s']:>9.1f} {row['tokens_per_s']:>10.0f}"
            f" {row['latency_ms']['p50']:>9.0f} {row['latency_ms']['p90']:>9.0f}"
            f" {row['latency_ms']['p99']:>9.0f} {row['errors']:>4}"
        )


if __name__ == "__main__":
    main()
