# Fleet sampler for Axon-generated JAX serving artifacts.
#
# Mirrors ``layers/sampler.py`` (the torch fleet sampler — the source of
# truth for these semantics) with jnp: exact greedy for temperature <= 0
# rows (argmax, no noise — the OpenAI contract), per-row top_k / top_p
# masking with the same boundaries as the Session sampler
# (``server/sampling.py``), and categorical sampling for the rest.
#
# Sampling randomness: torch draws per-row exponential noise (the
# Gumbel-max trick) from the global torch RNG; jax requires an explicit
# key, so this sampler advances a private PRNG key per call. The two
# streams are not bit-identical — sampling decoding is distributionally
# equivalent, never token-identical, across backends. Greedy decoding (the
# parity battery) is exact on both.
from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

__all__ = ["JaxSampler"]


class JaxSampler:
    """Sample one token per row from ``[N, V]`` logits (jnp analog of ``Sampler``)."""

    def __init__(self) -> None:
        self._key = jax.random.PRNGKey(0)

    def __call__(self, *args: Any, **kwargs: Any) -> jax.Array:
        return self.forward(*args, **kwargs)

    def forward(
        self,
        logits: jax.Array,
        temperatures,
        top_ks=None,
        top_ps=None,
        *,
        all_greedy: bool | None = None,
        any_greedy: bool | None = None,
        all_topk_disabled: bool | None = None,
        all_topp_disabled: bool | None = None,
    ) -> jax.Array:
        """Mirror ``Sampler.forward``: greedy rows take the exact argmax."""
        logits = logits.astype(jnp.float32)
        temperatures = jnp.asarray(temperatures, jnp.float32)
        if all_greedy is None:
            all_greedy = bool((temperatures <= 0.0).all())
        if all_greedy:
            return logits.argmax(axis=-1)
        greedy = temperatures <= 0.0
        # Scale by temperature; greedy rows are overridden with the exact
        # argmax below (a positive divisor preserves argmax, mirroring the
        # torch sampler's clamp-to-1e-10 + override).
        safe_t = jnp.maximum(temperatures, 1e-10)[:, None]
        logits = logits / safe_t
        if top_ks is not None:
            logits = _apply_top_k(logits, jnp.asarray(top_ks, jnp.int32), all_disabled=all_topk_disabled)
        if top_ps is not None:
            logits = _apply_top_p(logits, jnp.asarray(top_ps, jnp.float32), all_disabled=all_topp_disabled)
        self._key, subkey = jax.random.split(self._key)
        sampled = jax.random.categorical(subkey, logits)
        if any_greedy is None:
            any_greedy = bool((temperatures <= 0.0).any())
        if any_greedy:
            sampled = jnp.where(greedy, logits.argmax(axis=-1), sampled)
        return sampled


def _apply_top_k(logits: jax.Array, top_ks: jax.Array, *, all_disabled: bool | None = None) -> jax.Array:
    """Per-row top-k: keep the k largest logits, mask the rest to -inf.

    Rows with ``top_k <= 0`` (or >= vocab) are untouched. Ties at the
    threshold survive (same as the torch sampler): a logit is removed iff it
    is strictly below the k-th largest value of its row.
    """
    vocab = logits.shape[-1]
    if all_disabled is None:
        ks = jnp.where(top_ks <= 0, vocab, jnp.minimum(top_ks, vocab))
        all_disabled = bool((ks >= vocab).all())
    if all_disabled:
        return logits
    sorted_logits = jnp.sort(logits, axis=-1, descending=True)
    # k-th largest value per row (ks >= 1 here: all-disabled rows returned above).
    threshold = jnp.take_along_axis(sorted_logits, (ks - 1)[:, None], axis=-1)
    remove = logits < threshold
    return jnp.where(remove, jnp.float32(-jnp.inf), logits)


def _apply_top_p(logits: jax.Array, top_ps: jax.Array, *, all_disabled: bool | None = None) -> jax.Array:
    """Per-row nucleus: keep the smallest prefix of the softmax holding >= top_p.

    Rows with ``top_p <= 0`` keep only the top token; ``top_p >= 1`` keeps
    everything (same boundaries as the torch sampler).
    """
    vocab = logits.shape[-1]
    if all_disabled is None:
        all_disabled = bool((top_ps >= 1.0).all())
    if all_disabled:
        return logits
    sorted_indices = jnp.argsort(-logits, axis=-1)
    sorted_logits = jnp.take_along_axis(logits, sorted_indices, axis=-1)
    cumulative = jnp.cumsum(jax.nn.softmax(sorted_logits, axis=-1), axis=-1)
    # Keep every position whose prefix (excluding itself) is still below
    # top_p — the first token that crosses the threshold is kept.
    keep_count = (
        (cumulative < top_ps[:, None]).sum(axis=-1, keepdims=True) + 1
    ).clip(min=1, max=vocab)
    # Inverse permutation: for each vocab position, its rank within the
    # row's descending order. A position is removed iff its rank exhausted
    # the nucleus prefix.
    ranks = jnp.argsort(sorted_indices, axis=-1)
    remove = ranks >= keep_count
    return jnp.where(remove, jnp.float32(-jnp.inf), logits)
