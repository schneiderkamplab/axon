"""Encoder engine: batched token-classification forwards over shared weights.

The generative engines (``Session`` / ``FleetSession``) own decode loops; an
encoder has no decode — one forward classifies every token. This engine owns
the thing that matters for serving an encoder: turning concurrent requests
into real batches. Requests queue up, the worker drains up to
``max_batch_size`` of them (waiting at most ``max_batch_wait_s`` for company),
tokenizes them, right-pads to the batch maximum, and runs ONE forward through
the generated model with an ``attn_mask`` padding vector — the same
``Tensor[B,S]`` validity vector the privacy-filter graph binds as its
optional ``attn_mask`` input.

``backend`` selects the compiled artifact ("torch" eager, or "jax" through
codegen2-jax's inference profile). The jax path buckets the batch and
sequence shapes (every distinct [B, S] is a fresh XLA compile otherwise —
the same discipline as the fleet runner's decode buckets) and pads rows and
the batch up to the bucket; padded rows carry a copy of the first real row
so their (discarded) outputs stay well-defined.

Response contract mirrors vLLM's ``/pooling`` token_classify payload (per
token, softmaxed class probabilities), so a benchmark client can treat both
servers identically. Standard-library only, like the rest of the server.
"""

from __future__ import annotations

import dataclasses
import queue
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any

__all__ = ["EncoderSession"]

# Sequence-length buckets for the jax path: a request pads to the next
# bucket, so the served shape space stays finite. Small buckets are
# pre-compiled by ``warmup``; larger ones compile lazily on first use (the
# fleet prefill-bucket pattern). The torch path pads to the exact batch
# maximum and needs no bucketing (eager forwards are shape-agnostic).
_S_BUCKETS = (32, 64, 128, 256, 512, 1024, 2048, 4096)
_WARM_S_BUCKETS = (32, 64)


def _bucket(n: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if n <= b:
            return b
    raise ValueError(
        f"input length {n} exceeds the largest sequence bucket {buckets[-1]}; "
        "shorten the input or serve this artifact with the torch backend"
    )


@dataclasses.dataclass
class _Ticket:
    texts: list[str]
    future: Future


class EncoderSession:
    """Batches concurrent classify requests into single padded forwards."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        device: str = "cpu",
        max_batch_size: int = 8,
        max_batch_wait_s: float = 0.02,
        backend: str = "torch",
    ) -> None:
        if backend not in ("torch", "jax"):
            raise ValueError(
                f"unknown encoder backend {backend!r}; expected 'torch' or 'jax'"
            )
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        self.backend = backend
        self._is_jax = backend == "jax"
        if self._is_jax:
            import jax.numpy as jnp  # noqa: F401 - fail fast on a missing jax

            # Batch buckets follow the fleet decode buckets: a queued batch of
            # n rows pads to the next bucket so the compiled shape space stays
            # finite. Every distinct (B, S) pair is otherwise a fresh compile.
            powers = [b for b in (1, 2, 4, 8, 16, 32, 64) if b < max_batch_size]
            self._b_buckets = tuple(powers + [max_batch_size])
        self.model = model
        self.device = device
        self.tokenizer = tokenizer
        self.max_batch_size = int(max_batch_size)
        self.max_batch_wait_s = float(max_batch_wait_s)
        if not self._is_jax:
            import torch

            self.model = model.to(device).eval()
            self.device = torch.device(device)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            raise ValueError(
                "the tokenizer has no pad_token_id; the encoder engine pads "
                "concurrent requests and cannot serve this tokenizer"
            )
        self.pad_token_id = int(pad_id)
        self._queue: queue.Queue[_Ticket] = queue.Queue()
        self._worker = threading.Thread(target=self._loop, name="axon-encoder-batch", daemon=True)
        self._worker.start()

    # ── construction ────────────────────────────────────────────────────────

    @classmethod
    def from_axon(
        cls,
        axon_path: Path | str,
        *,
        checkpoint_dir: Path | str | None = None,
        tokenizer_dir: Path | str | None = None,
        dtype: str = "bfloat16",
        device: str = "cpu",
        max_batch_size: int = 8,
        max_batch_wait_s: float = 0.02,
        optimize_graph: bool = True,
        backend_intrinsics: str | None = None,
        backend: str = "torch",
    ) -> "EncoderSession":
        from .engine import Session as _Session
        from .loading import default_checkpoint_dir

        if backend not in ("torch", "jax"):
            raise ValueError(
                f"unknown encoder backend {backend!r}; expected 'torch' or 'jax'"
            )
        path = Path(axon_path)
        checkpoint = (
            Path(checkpoint_dir).resolve() if checkpoint_dir else default_checkpoint_dir(path)
        )
        if backend == "jax":
            from .loading import load_jax_model

            # Inference profile (no paged KV, no decode loop); parameters
            # follow the requested device when it names an accelerator.
            model = load_jax_model(
                path,
                checkpoint_dir=checkpoint,
                dtype=dtype,
                emit_profile="inference",
                optimize_graph=optimize_graph,
                param_devices=(
                    (device,) if device and not str(device).startswith("cpu") else None
                ),
            )
        else:
            from .loading import load_torch_model

            model = load_torch_model(
                path,
                checkpoint_dir=checkpoint,
                dtype=dtype,
                device=device,
                emit_profile="inference",
                optimize_graph=optimize_graph,
                backend_intrinsics=backend_intrinsics,
            )
        # Tokenizers live in the HF-layout checkpoint; the opf-native binding
        # dir carries only weights/config. Fall back to the sibling ``hf``
        # directory when the binding dir has no tokenizer files.
        tokenizer_target = Path(tokenizer_dir) if tokenizer_dir else checkpoint
        if not (tokenizer_target / "tokenizer.json").exists() and not (
            tokenizer_target / "tokenizer_config.json"
        ).exists():
            sibling = tokenizer_target / "hf"
            if (sibling / "tokenizer.json").exists() or (sibling / "tokenizer_config.json").exists():
                tokenizer_target = sibling
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_target))
        except Exception as error:
            raise RuntimeError(
                f"the encoder engine requires a working tokenizer at "
                f"{tokenizer_target!r}: {type(error).__name__}: {error}"
            ) from error
        return cls(
            model,
            tokenizer,
            device=device,
            max_batch_size=max_batch_size,
            max_batch_wait_s=max_batch_wait_s,
            backend=backend,
        )

    # ── request side ────────────────────────────────────────────────────────

    def classify(self, inputs: str | list[str]) -> list[list[list[float]]]:
        """Classify ``inputs`` (text or list of texts).

        Returns one entry per input: the per-token class-probability matrix
        (``[num_tokens, num_labels]`` as plain floats). Raises on failure —
        no partial results, no silent fallbacks.
        """
        texts = [inputs] if isinstance(inputs, str) else list(inputs)
        if not texts or any(not isinstance(text, str) or not text for text in texts):
            raise ValueError("'input' must be a non-empty string or list of non-empty strings")
        ticket = _Ticket(texts, Future())
        self._queue.put(ticket)
        return ticket.future.result()

    # ── worker ──────────────────────────────────────────────────────────────

    def _loop(self) -> None:
        while True:
            first = self._queue.get()
            if first is None:
                return
            batch = [first]
            deadline = time.monotonic() + self.max_batch_wait_s
            while len(batch) < self.max_batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    batch.append(self._queue.get(timeout=remaining))
                except queue.Empty:
                    break
            try:
                outputs = self._forward_batch([ticket.texts for ticket in batch])
            except BaseException as error:  # noqa: BLE001 - pushed to every waiter
                for ticket in batch:
                    ticket.future.set_exception(error)
                continue
            for ticket, output in zip(batch, outputs):
                ticket.future.set_result(output)

    def _forward_batch(self, texts_per_ticket: list[list[str]]) -> list[list[list[list[float]]]]:
        """One padded forward over every text of every ticket.

        Returns one entry per ticket: the list of that ticket's per-text
        class-probability matrices (``[num_tokens, num_labels]``).
        """
        texts = [text for group in texts_per_ticket for text in group]
        encoded = self.tokenizer(texts, add_special_tokens=True)
        lengths = [len(ids) for ids in encoded["input_ids"]]
        max_len = max(lengths)
        if self._is_jax:
            probs = self._forward_batch_jax(encoded["input_ids"], lengths, max_len)
        else:
            probs = self._forward_batch_torch(encoded["input_ids"], lengths, max_len)
        per_ticket: list[list[list[list[float]]]] = []
        cursor = 0
        for group in texts_per_ticket:
            ticket_rows: list[list[list[float]]] = []
            for _text in group:
                ticket_rows.append(probs[cursor, : lengths[cursor]].tolist())
                cursor += 1
            per_ticket.append(ticket_rows)
        return per_ticket

    def _forward_batch_torch(self, id_rows, lengths, max_len):
        """Eager torch forward padded to the exact batch maximum."""
        import torch

        pad = self.pad_token_id
        input_ids = torch.tensor(
            [ids + [pad] * (max_len - len(ids)) for ids in id_rows],
            dtype=torch.long,
            device=self.device,
        )
        attn_mask = torch.tensor(
            [[1.0] * n + [0.0] * (max_len - n) for n in lengths],
            dtype=torch.float32,
            device=self.device,
        )
        with torch.inference_mode():
            out = self.model.forward(input_ids=input_ids, attn_mask=attn_mask)
            logits = out if torch.is_tensor(out) else out.get("logits", out)
            return torch.softmax(logits.float(), dim=-1)

    def _forward_batch_jax(self, id_rows, lengths, max_len):
        """Jax forward over bucketed (batch, sequence) shapes.

        Rows pad to the next sequence bucket (the ``attn_mask`` zeros keep
        padded columns out of every real row's attention); the batch pads to
        the next batch bucket with copies of the first real row, whose
        (discarded) outputs stay well-defined. Batches larger than the top
        bucket chunk into consecutive forwards — same semantics, one
        executable per bucketed shape.
        """
        import jax.numpy as jnp
        import numpy as np

        top_b = self._b_buckets[-1]
        pad = self.pad_token_id
        chunks = []
        for start in range(0, len(id_rows), top_b):
            rows = id_rows[start : start + top_b]
            chunk_lengths = lengths[start : start + top_b]
            b = _bucket(len(rows), self._b_buckets)
            s = _bucket(max_len, _S_BUCKETS)
            ids = np.zeros((b, s), dtype=np.int32)
            mask = np.zeros((b, s), dtype=np.float32)
            for i, row in enumerate(rows):
                ids[i, : len(row)] = row
                mask[i, : chunk_lengths[i]] = 1.0
            for i in range(len(rows), b):
                ids[i] = ids[0]
                mask[i] = 1.0
            out = self.model.forward(
                input_ids=jnp.asarray(ids), attn_mask=jnp.asarray(mask)
            )
            logits = np.asarray(out if not isinstance(out, dict) else out["logits"], dtype=np.float32)
            peak = logits.max(axis=-1, keepdims=True)
            ex = np.exp(logits - peak)
            chunks.append(ex / ex.sum(axis=-1, keepdims=True))
        if len(chunks) == 1:
            return chunks[0]
        return np.concatenate(chunks, axis=0)

    def warmup(self) -> int:
        """Pre-compile the jax forward for the warm shape set.

        Torch eager forwards are shape-agnostic — nothing to warm. The jax
        path compiles every (batch bucket, warm sequence bucket) pair the
        server will meet in light traffic, so first requests don't pay
        seconds-long XLA compiles; larger sequence buckets compile lazily on
        first use (the fleet prefill-bucket pattern). Returns the number of
        compiled shapes (0 for the torch backend).
        """
        if not self._is_jax:
            return 0
        import jax.numpy as jnp
        import numpy as np

        count = 0
        for b in self._b_buckets:
            for s in _WARM_S_BUCKETS:
                ids = np.zeros((b, s), dtype=np.int32)
                mask = np.ones((b, s), dtype=np.float32)
                out = self.model.forward(
                    input_ids=jnp.asarray(ids), attn_mask=jnp.asarray(mask)
                )
                _ = np.asarray(out if not isinstance(out, dict) else out["logits"])
                count += 1
        return count
