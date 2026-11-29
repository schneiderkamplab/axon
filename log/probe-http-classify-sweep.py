"""Online HTTP probe: classify concurrency sweep (batch-size scaling of the encoder engine).

One fixed input text per request; sweeps the number of concurrent requests and
reports aggregate + per-request tok/s (prompt tokens / wall time). Compare
against the offline single forward (batch 1): aggregate should rise with
concurrency while the engine batches requests into real forwards — that is
the point of the encoder engine.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request

BASE = "http://127.0.0.1:8123"
LEVELS = [1, 2, 4, 8, 16, 32, 64, 128]
ROUNDS = 4
TEXT = (
    "Contact entry: Maria Jonsdottir, Reykjavik City Hall, Tjarnargata 11, 101 Reykjavik. "
    "Phone +354 411 5100, email maria.jonsdottir@reykjavik.is. National id 120376-4459. "
    "The invoice from Nordurflott Hafnir ehf, kennitala 520712-2350, was paid on 3 March "
    "from account 0123-45-678910. Follow up with her manager, Jon Stefansson, at "
    "jon.stefansson@nordurflott.is regarding the overdue balance of 84,500 ISK."
)


def classify() -> dict:
    body = json.dumps({"input": TEXT, "stream": False}).encode()
    request = urllib.request.Request(
        f"{BASE}/v1/classify",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read())


def run_level(n: int, rounds: int) -> tuple[int, float]:
    results: list[dict] = []
    errors: list[Exception] = []
    lock = threading.Lock()

    def call():
        try:
            out = classify()
            with lock:
                results.append(out)
        except Exception as exc:  # noqa: BLE001 - reported below
            with lock:
                errors.append(exc)

    start = time.perf_counter()
    for _ in range(rounds):
        threads = [threading.Thread(target=call) for _ in range(n)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    seconds = time.perf_counter() - start
    if errors:
        print(f"  level {n}: {len(errors)} errors, first: {errors[0]}")
    tokens = sum(r["usage"]["prompt_tokens"] for r in results)
    return tokens, seconds


if __name__ == "__main__":
    levels = [int(x) for x in sys.argv[1:]] or LEVELS
    run_level(1, 1)  # warmup (also pays lazy compiles on the jax backend)
    print(f"{'requests':>9} {'tokens':>7} {'seconds':>8} {'agg tok/s':>10} {'per-request':>12}")
    for n in levels:
        # One untimed round per level: the jax engine compiles every new
        # (batch, sequence) bucket lazily on first use, so a timed sweep
        # without this measures XLA compile time, not serving throughput.
        run_level(n, 1)
        tokens, seconds = run_level(n, ROUNDS)
        agg = tokens / seconds
        per_request = agg / n
        print(f"{n:>9} {tokens:>7} {seconds:>8.2f} {agg:>10.0f} {per_request:>12.0f}")
