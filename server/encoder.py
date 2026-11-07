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
    ) -> None:
        import torch

        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.tokenizer = tokenizer
        self.max_batch_size = int(max_batch_size)
        self.max_batch_wait_s = float(max_batch_wait_s)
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
    ) -> "EncoderSession":
        from .engine import Session as _Session
        from .loading import default_checkpoint_dir, load_torch_model

        path = Path(axon_path)
        checkpoint = (
            Path(checkpoint_dir).resolve() if checkpoint_dir else default_checkpoint_dir(path)
        )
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
        import torch

        texts = [text for group in texts_per_ticket for text in group]
        encoded = self.tokenizer(texts, add_special_tokens=True)
        lengths = [len(ids) for ids in encoded["input_ids"]]
        max_len = max(lengths)
        pad = self.pad_token_id
        input_ids = torch.tensor(
            [ids + [pad] * (max_len - len(ids)) for ids in encoded["input_ids"]],
            dtype=torch.long,
            device=self.device,
        )
        attn_mask = torch.tensor(
            [[1.0] * length + [0.0] * (max_len - length) for length in lengths],
            dtype=torch.float32,
            device=self.device,
        )
        with torch.inference_mode():
            out = self.model.forward(input_ids=input_ids, attn_mask=attn_mask)
            logits = out if torch.is_tensor(out) else out.get("logits", out)
            probs = torch.softmax(logits.float(), dim=-1)
        per_ticket: list[list[list[list[float]]]] = []
        cursor = 0
        for group in texts_per_ticket:
            ticket_rows: list[list[list[float]]] = []
            for _text in group:
                ticket_rows.append(probs[cursor, : lengths[cursor]].tolist())
                cursor += 1
            per_ticket.append(ticket_rows)
        return per_ticket
