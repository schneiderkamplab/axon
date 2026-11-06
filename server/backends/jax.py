"""JAX adapter for the ``ModelBackend`` protocol.

Generated JAX models share the torch/MLX contract exactly:
``forward(input_ids, past_kv=..., use_cache=...)`` -> ``{'logits', 'new_kv'}``,
with the attention mask defaulting to causal when omitted. The ``Session``
decode loop runs over this adapter unmodified.

Note the per-step rejit caveat: the generated model jits its cached-decode
path, and the KV cache grows every step, so every decode step retraces until
the emitter grows fixed-size/padded KV buffers (the JAX analog of bucket
padding). Correctness is unaffected; serving throughput is a later milestone
(needs a JAX serving profile / paged kernel too).
"""

from __future__ import annotations

from typing import Any

from .protocol import extract_cache, extract_logits, last_logits

__all__ = ["JaxBackend"]


class JaxBackend:
    """Drives a generated JAX model: jax id arrays, dict/tuple results."""

    def __init__(self, model: Any) -> None:
        self.model = model

    def ids_2d(self, ids: list[int] | list[list[int]]) -> Any:
        import jax.numpy as jnp

        if ids and isinstance(ids[0], (list, tuple)):
            return jnp.asarray([list(row) for row in ids], dtype=jnp.int32)
        return jnp.asarray([list(ids)], dtype=jnp.int32)

    def step_2d(self, token: int) -> Any:
        import jax.numpy as jnp

        return jnp.asarray([[int(token)]], dtype=jnp.int32)

    def flat_ids(self, ids: Any) -> list[int]:
        import numpy as np

        return [int(value) for value in np.asarray(ids).reshape(-1).tolist()]

    def seq_len(self, ids: Any) -> int:
        return int(ids.shape[1])

    def forward(self, input_ids: Any, past_kv: Any = None, use_cache: bool = True) -> Any:
        return self.model.forward(input_ids, past_kv=past_kv, use_cache=use_cache)

    def extract_logits(self, result: Any) -> Any:
        return extract_logits(result)

    def extract_cache(self, result: Any, previous: Any = None) -> Any:
        return extract_cache(result, previous)

    def last_logits(self, logits: Any) -> Any:
        return last_logits(logits)

    def to_numpy(self, values: Any) -> Any:
        import numpy as np

        dtype = getattr(values, "dtype", None)
        if dtype is not None and "bfloat16" in str(dtype):
            # numpy has no bfloat16; the cast is lossless (bfloat16 is a
            # truncated float32) — same handling as the torch adapter.
            import jax.numpy as jnp

            values = jnp.asarray(values, dtype=jnp.float32)
        return np.asarray(values)
