"""Shared incremental detokenization for the two engine shims.

The Session shim (Track 1) and the fleet adapter (Track 2c) stream text
deltas with the same contract — incremental decode, safe-prefix emission,
stop-string truncation — so this module is the one source of truth for that
behavior and the OpenAI surface sees identical output shape from either
engine.

Decoding is byte-exact incremental: each token id maps to its raw bytes
(the byte-level BPE alphabet's inverse) and a stateful UTF-8 decoder turns
the accumulated byte stream into text, holding incomplete multi-byte
sequences until the next token completes them. For every token-id prefix
this produces exactly what ``tokenizer.decode`` produces, at O(total
bytes) instead of re-decoding the whole prefix per token — which matters
under the GIL at high concurrency.
"""

from __future__ import annotations

import codecs
from typing import Any, Iterator

# The byte-level BPE alphabet: byte value -> the unicode char the tokenizer's
# vocabulary spells it with (GPT-2 convention, shared by Qwen). Inverted once
# per tokenizer and cached on it.
_ALPHABET = (
    list(range(ord("!"), ord("~") + 1))
    + list(range(ord("¡"), ord("¬") + 1))
    + list(range(ord("®"), ord("ÿ") + 1))
)
_CHAR_TO_BYTE = None


def _char_to_byte() -> dict[str, int]:
    global _CHAR_TO_BYTE
    if _CHAR_TO_BYTE is None:
        table = _ALPHABET[:]
        extra = 0
        for b in range(256):
            if b not in table:
                table.append(b)
                extra += 1
        # the mapped chars for the non-printable bytes run 256, 257, ...
        chars = [chr(b) for b in table[: len(_ALPHABET)]] + [
            chr(256 + i) for i in range(extra)
        ]
        _CHAR_TO_BYTE = dict(zip(chars, table))
    return _CHAR_TO_BYTE


def _token_bytes_cache(tokenizer: Any) -> dict[int, bytes]:
    """The tokenizer's id -> raw bytes table, built lazily and cached on it."""
    cache = getattr(tokenizer, "_axon_token_bytes", None)
    if cache is None:
        cache = {}
        try:
            tokenizer._axon_token_bytes = cache
        except AttributeError:  # pragma: no cover — slots tokenizers
            pass
    return cache


def _token_bytes(tokenizer: Any, cache: dict[int, bytes], token: int) -> bytes:
    raw = cache.get(token)
    if raw is None:
        spelling = tokenizer.convert_ids_to_tokens([token])[0]
        char_map = _char_to_byte()
        try:
            raw = bytes(char_map[c] for c in spelling)
        except KeyError:
            # A vocabulary string outside the byte-level alphabet (added
            # tokens spell their literal text): its UTF-8 bytes are what the
            # decoder sees for it.
            raw = spelling.encode("utf-8")
        cache[token] = raw
    return raw


def truncate_at_stop(text: str, stops: tuple[str, ...]) -> str | None:
    """Return text truncated before the first stop sequence, or None."""
    for stop in stops:
        if stop and stop in text:
            return text.split(stop, 1)[0]
    return None


def stream_text(
    tokenizer: Any,
    token_stream: Iterator[int],
    stop: tuple[str, ...],
    stats: dict[str, Any] | None = None,
) -> Iterator[str]:
    """Consume a token-id iterator, yield decoded text deltas.

    The shared streaming contract: incremental decode each token, emit only
    newly decodable text, and end generation at the first stop string (the
    truncated tail is still yielded). When ``stats`` is given, a stop-string
    truncation overrides ``finish_reason`` to ``"stop"``. The token stream is
    closed deterministically so its cleanup ``finally`` runs even when a
    stop string ends generation early.
    """
    stream = TextStream(tokenizer, stop)
    for token in token_stream:
        delta = stream.feed(token)
        if delta:
            yield delta
        if stream.stopped:
            break
    close = getattr(token_stream, "close", None)
    if close is not None:
        close()
    if stats is not None and stream.stopped:
        stats["finish_reason"] = "stop"


def stream_text_batches(
    tokenizer: Any,
    token_batches: Iterator[list[int]],
    stop: tuple[str, ...],
    stats: dict[str, Any] | None = None,
) -> Iterator[str]:
    """Consume an iterator of token-id batches, yield one text delta per batch.

    ``stream_text``'s contract with each batch's per-token deltas joined into
    a single string (one SSE chunk per yield instead of one per token): every
    token is still fed and truncated individually, so safe-prefix emission
    and stop-string semantics are exactly the per-token ones — independent of
    how the engine's queue happens to batch under load. A stop hit ends
    generation; the rest of that batch is dropped.
    """
    stream = TextStream(tokenizer, stop)
    for batch in token_batches:
        piece = ""
        for token in batch:
            delta = stream.feed(token)
            if delta:
                piece += delta
            if stream.stopped:
                break
        if piece:
            yield piece
        if stream.stopped:
            break
    close = getattr(token_batches, "close", None)
    if close is not None:
        close()
    if stats is not None and stream.stopped:
        stats["finish_reason"] = "stop"


class TextStream:
    """Token ids in, safe text deltas out.

    ``feed`` appends the token's raw bytes to a stateful UTF-8 decoder and
    returns the newly decodable text ("" when the decoder is holding an
    incomplete multi-byte sequence). A ``None`` return signals a stop-string
    hit: the delta was truncated and generation must end — the same
    semantics Session's generate loop has always had.
    """

    def __init__(self, tokenizer: Any, stop: tuple[str, ...] = ()) -> None:
        self._tokenizer = tokenizer
        self._stop = tuple(stop)
        self._cache = _token_bytes_cache(tokenizer)
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._stopped = False

    def feed(self, token: int) -> str:
        raw = _token_bytes(self._tokenizer, self._cache, int(token))
        delta = self._decoder.decode(raw)
        if not delta:
            return ""
        cut = truncate_at_stop(delta, self._stop)
        if cut is not None:
            self._stopped = True
            return cut
        return delta

    @property
    def stopped(self) -> bool:
        """A stop string truncated the stream; the caller must end generation."""
        return self._stopped
