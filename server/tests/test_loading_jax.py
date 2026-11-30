"""``load_jax_model`` contract tests.

The JAX loader mirrors ``load_torch_model``: the backend choice lives in
compilation (JAX intrinsics lower the graph, ``codegen2-jax`` emits the
model), and unimplemented intrinsics are rejected loudly instead of emitted
as a model that raises at runtime. ``__jax_rope`` is the known unimplemented
case (rope lowers generically, which is parity-tested against the torch
reference in the spike records).
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent.parent
QWEN3_AXON = REPO / "synapse" / "models" / "qwen3" / "generic-qwen3.axon"
QWEN3_CHECKPOINT = REPO / "models" / "qwen3"


def test_jax_loader_rejects_unimplemented_intrinsics() -> None:
    from server.loading import load_jax_model

    # Declared by the harness default but not implemented by the emitter.
    with pytest.raises(ValueError, match="not implemented by the emitter"):
        load_jax_model(
            QWEN3_AXON,
            checkpoint_dir=QWEN3_CHECKPOINT,
            backend_intrinsics="codegen2-jax:__jax_sdpa,__jax_rope",
        )
    # Not a JAX intrinsic at all.
    with pytest.raises(ValueError, match="unknown codegen2-jax graph intrinsic"):
        load_jax_model(
            QWEN3_AXON,
            checkpoint_dir=QWEN3_CHECKPOINT,
            backend_intrinsics="codegen2-jax:__jax_splash_attention",
        )
    # Implemented intrinsic under the wrong profile: the paged kernel is
    # paired with the serving profile in both directions (never injected
    # implicitly into the inference profile).
    with pytest.raises(ValueError, match="paired opt-in"):
        load_jax_model(
            QWEN3_AXON,
            checkpoint_dir=QWEN3_CHECKPOINT,
            backend_intrinsics="codegen2-jax:__jax_paged_attention",
        )
    # Wrong backend target.
    with pytest.raises(ValueError, match="unsupported JAX backend intrinsics target"):
        load_jax_model(
            QWEN3_AXON,
            checkpoint_dir=QWEN3_CHECKPOINT,
            backend_intrinsics="codegen2-torch:__torch_sdpa",
        )


def test_jax_loader_default_spec_is_implemented_only() -> None:
    from server.loading import JAX_INTRINSICS_SPEC, _jax_backend_intrinsics_enabled

    enabled = _jax_backend_intrinsics_enabled(JAX_INTRINSICS_SPEC)
    from server.loading import _JAX_IMPLEMENTED_INTRINSICS

    assert enabled <= _JAX_IMPLEMENTED_INTRINSICS


def _checkpoint_has_weights() -> bool:
    """The qwen3 HF checkpoint is optional repo content (config.json only in
    some checkouts); the load tests skip without real weights."""
    return QWEN3_CHECKPOINT.exists() and any(QWEN3_CHECKPOINT.glob("*.safetensors"))


@pytest.mark.skipif(not _checkpoint_has_weights(), reason="models/qwen3 checkpoint weights not present")
def test_jax_loader_loads_qwen3_and_forwards() -> None:
    pytest.importorskip("jax")
    import numpy as np

    from server.loading import load_jax_model

    model = load_jax_model(QWEN3_AXON, checkpoint_dir=QWEN3_CHECKPOINT)
    # The generated wrapper recurses Python lists (for structured containers
    # like past_kv); input_ids must arrive as a real array.
    out = model(input_ids=np.array([[9707, 9370, 11, 1871]]), use_cache=True)
    result = out if isinstance(out, dict) else {"logits": out[0], "new_kv": out[1]}
    logits = np.asarray(result["logits"])
    assert logits.shape[-1] == 151936  # qwen3 vocab
    assert logits.shape[:2] == (1, 4)
    kv = result["new_kv"]
    assert len(kv) > 0  # per-layer cache entries


@pytest.mark.skipif(not _checkpoint_has_weights(), reason="models/qwen3 checkpoint weights not present")
def test_session_runs_over_jax_backend() -> None:
    """The Session decode loop is backend-agnostic: it drives the JAX adapter
    exactly like the torch/MLX adapters (the agnosticism proof)."""
    pytest.importorskip("jax")
    from server.engine import GenerateParams, Session

    session = Session.from_axon(
        QWEN3_AXON,
        checkpoint_dir=QWEN3_CHECKPOINT,
        backend="jax",
        tokenizer_dir=QWEN3_CHECKPOINT,
    )
    params = GenerateParams(max_new_tokens=3)
    ids = list(session.generate_ids([9707, 9370, 11, 1871], params=params))
    assert len(ids) == 3
    assert all(isinstance(token, int) for token in ids)
