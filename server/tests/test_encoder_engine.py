"""The batched encoder engine and its /v1/classify route.

Unit level: the engine's queue/batch worker turns concurrent requests into
one padded forward, and padded-batch results must equal the unpadded singles
(the whole point of the attn_mask padding vector). Routing level: an
encoder-engine server answers /v1/classify with the vLLM /pooling-style
per-token probability contract, while the session engine's classifier keeps
its viterbi/argmax contract — the two share the route, distinguished by
whether the state carries a ClassifySession or an EncoderSession.
"""

from __future__ import annotations

import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

torch = pytest.importorskip("torch")

from server.encoder import EncoderSession, _bucket
from server.server import _Handler, _ServeState


class StubTokenizer:
    """Deterministic char-level tokenizer with a pad id (no HF dependency)."""

    pad_token_id = 0

    def __call__(self, texts, add_special_tokens=True):
        return {
            "input_ids": [[(ord(ch) % 49) + 1 for ch in text] for text in texts]
        }


class StubTokenClassifier(torch.nn.Module):
    """Logits = one-hot(token id mod L) at real positions; zeros on pads.

    Deliberately ignores ``attn_mask``: real positions must come out
    identical whether the row was padded or not, which is exactly the
    property the engine's padding has to preserve.
    """

    num_labels = 7

    def forward(self, input_ids, attn_mask=None):
        ids = input_ids
        logits = torch.zeros((*ids.shape, self.num_labels))
        real = (ids != 0) if attn_mask is None else (attn_mask > 0)
        labels = ids % self.num_labels
        logits.scatter_(-1, labels.clamp(min=0).unsqueeze(-1), 1.0)
        logits = logits * real.unsqueeze(-1)
        return logits


def _session(**kwargs) -> EncoderSession:
    return EncoderSession(
        StubTokenClassifier(),
        StubTokenizer(),
        device="cpu",
        **kwargs,
    )


def test_bucket_snaps_to_buckets_and_rejects_oversize() -> None:
    assert _bucket(1, (1, 2, 4)) == 1
    assert _bucket(3, (1, 2, 4)) == 4
    assert _bucket(4, (2, 4)) == 4
    # an input past the top bucket must raise loudly, not truncate
    with pytest.raises(ValueError, match="exceeds the largest sequence bucket"):
        _bucket(9, (2, 4))


def test_padded_batch_matches_unpadded_singles() -> None:
    session = _session(max_batch_size=8, max_batch_wait_s=0.01)
    texts = ["a", "hello there", "x" * 40]
    singles = [session.classify(t)[0] for t in texts]
    batched = session.classify(texts)
    for single_rows, batch_rows in zip(singles, batched):
        assert len(single_rows) == len(batch_rows)
        for row_single, row_batch in zip(single_rows, batch_rows):
            assert row_single == pytest.approx(row_batch, abs=1e-6)


def test_invalid_inputs_raise_loudly() -> None:
    session = _session(max_batch_size=4, max_batch_wait_s=0.01)
    with pytest.raises(ValueError, match="non-empty"):
        session.classify("")
    with pytest.raises(ValueError, match="non-empty"):
        session.classify(["ok", ""])
    with pytest.raises(ValueError, match="non-empty"):
        session.classify([])


def test_batch_worker_carries_failures_to_every_waiter() -> None:
    class Exploding(StubTokenClassifier):
        def forward(self, input_ids, attn_mask=None):
            raise RuntimeError("boom")

    session = EncoderSession(
        Exploding(), StubTokenizer(), device="cpu", max_batch_size=4, max_batch_wait_s=0.01
    )
    with pytest.raises(RuntimeError, match="boom"):
        session.classify("hello")
    # the worker survives the failure and serves the next request
    with pytest.raises(RuntimeError, match="boom"):
        session.classify("again")


# ── routing ───────────────────────────────────────────────────────────────


class FakeEncoderSession:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def classify(self, inputs):
        texts = [inputs] if isinstance(inputs, str) else list(inputs)
        self.calls.append(texts)
        return [[[0.6, 0.4]] * len(text.split()) for text in texts]


class FakeClassifySession:
    def classify(self, texts, *, decoder="viterbi", max_length=None):
        return [
            {
                "tokens": text.split(),
                "labels": ["O"] * len(text.split()),
                "entities": [],
                "usage": {"input_tokens": len(text.split())},
            }
            for text in texts
        ]


def _serve(state: _ServeState):
    handler = type("_BoundHandler", (_Handler,), {"state": state})
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd


def _post(port: int, path: str, payload: dict) -> tuple[int, dict]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    connection.request(
        "POST", path, json.dumps(payload), {"Content-Type": "application/json"}
    )
    response = connection.getresponse()
    body = json.loads(response.read().decode("utf-8"))
    connection.close()
    return response.status, body


def test_encoder_engine_serves_pooling_contract() -> None:
    fake = FakeEncoderSession()
    state = _ServeState(
        fake, "encoder-model", 2, kind="token_classification", per_request_slots=False
    )
    httpd = _serve(state)
    try:
        status, body = _post(
            httpd.server_address[1], "/v1/classify", {"input": ["one two", "three"]}
        )
        assert status == 200
        assert body["object"] == "list"
        assert body["data"][0] == {
            "index": 0,
            "object": "pooling",
            "data": [[0.6, 0.4], [0.6, 0.4]],
        }
        assert body["data"][1]["data"] == [[0.6, 0.4]]
        assert body["usage"] == {"prompt_tokens": 3, "total_tokens": 3}
        assert fake.calls == [["one two", "three"]]
    finally:
        httpd.shutdown()


def test_encoder_engine_rejects_label_decoder_options() -> None:
    fake = FakeEncoderSession()
    state = _ServeState(
        fake, "encoder-model", 2, kind="token_classification", per_request_slots=False
    )
    httpd = _serve(state)
    try:
        status, body = _post(
            httpd.server_address[1],
            "/v1/classify",
            {"input": "hello", "decoder": "viterbi"},
        )
        assert status == 400
        assert "no label decoder" in body["error"]["message"]
        assert fake.calls == []
    finally:
        httpd.shutdown()


def test_session_classifier_keeps_viterbi_contract() -> None:
    fake = FakeClassifySession()
    state = _ServeState(None, "classifier", 2, kind="token_classification", classify=fake)
    httpd = _serve(state)
    try:
        status, body = _post(
            httpd.server_address[1], "/v1/classify", {"input": ["hello world"]}
        )
        assert status == 200
        assert body["data"][0]["labels"] == ["O", "O"]
        assert body["usage"] == {"input_tokens": 2}
    finally:
        httpd.shutdown()
