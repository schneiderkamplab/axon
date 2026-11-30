"""Device→host sync hygiene for the serving paths.

A stray ``.item()`` / ``.tolist()`` / ``.cpu()`` / ``.numpy()`` in a decode
path is a full pipeline sync per call — the GPU drains while Python waits.
This pins the two contracts that keep the serving hot path clean:

1. The fleet engine's device→host materializations are enumerated and
   justified in ``_SANCTIONED_SYNC_SITES`` (AST-scanned, so docstring prose
   never triggers): the torch runner's sampler ids (or, on the pipelined
   path, the pinned readback after the recorded event), and the jax runner's
   synchronous readbacks (jax has no event mechanism). Everything else
   host-known must travel through the Context ``*_host`` fields
   (``cu_seqlens_q_host`` / ``cu_seqlens_k_host`` / ``context_lens_max``),
   computed from host lists before the step's H2D copies — see
   ``model_runner.prepare_prefill`` / ``prepare_decode``.

2. The paged kernels' ``*_host`` fast-path fields reject device tensors:
   a tensor smuggled through them degrades into per-layer element extractions
   (``int(x[i])``), which bypass ``.item()``-style sync instrumentation and
   once hid from the sync counters until an aten-level profiler ran.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from synapse.axon.codegen2_torch.paged_attention import varlen_paged_sdpa

H, H_KV, D = 4, 2, 8

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SYNC_ATTRS = {"item", "tolist", "cpu", "numpy"}

# Sanctioned device→host materializations, each with its reason. The scan is
# AST-based (real call sites only — docstring prose and comments never
# trigger it), so anything NOT listed here that calls .item()/.tolist()/
# .cpu()/.numpy() anywhere under server/fleet fails this test.
_SANCTIONED_SYNC_SITES: dict[tuple[str, int], str] = {
    # Pinned CPU tensors: .numpy() is a host-memory view of already-host
    # memory, not a device sync (staged step inputs, E1 design).
    ("server/fleet/engine/model_runner.py", 297): "pinned CPU staging view (host memory)",
    ("server/fleet/engine/model_runner.py", 331): "pinned CPU sample-param view (host memory)",
    ("server/fleet/engine/model_runner.py", 340): "pinned CPU staging twin view (host memory)",
    # The torch runner's one per-step device sync: sampler token ids needed
    # for request bookkeeping. On the pipelined path this happens after the
    # recorded event instead (see llm_engine below).
    ("server/fleet/engine/model_runner.py", 760): "sync-path token materialization (sampler ids)",
    ("server/fleet/engine/model_runner.py", 798): "sync-path sampler readback (the sanctioned per-step site)",
    # E2 async readback: the pinned pipeline_out is drained AFTER the
    # recorded event has been synchronized, so the .tolist() itself touches
    # host memory only.
    ("server/fleet/engine/llm_engine.py", 293): "async readback after event.synchronize() (pinned host buffer)",
    # JAX executes synchronously (no CUDA-event equivalent), so these
    # .tolist() calls ARE the token readback; documented in the module
    # docstring. Each is once per tick, not per layer.
    ("server/fleet/engine/jax_model_runner.py", 583): "jax sync readback (no event mechanism)",
    ("server/fleet/engine/jax_model_runner.py", 628): "jax sync readback (no event mechanism)",
    ("server/fleet/engine/jax_model_runner.py", 640): "jax sync readback (no event mechanism)",
}


def _sync_call_sites(path: Path) -> list[tuple[str, int, str]]:
    """Real .item()/.tolist()/.cpu()/.numpy() call sites, via AST."""
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    sites: list[tuple[str, int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _SYNC_ATTRS
        ):
            sites.append((path.name, node.lineno, lines[node.lineno - 1].strip()))
    return sites


def test_fleet_engine_has_a_single_sync_site() -> None:
    unexpected: list[tuple[str, int, str]] = []
    missing = sorted(_SANCTIONED_SYNC_SITES)
    for path in sorted((_REPO_ROOT / "server" / "fleet").rglob("*.py")):
        for name, lineno, line in _sync_call_sites(path):
            key = (path.relative_to(_REPO_ROOT).as_posix(), lineno)
            if key in _SANCTIONED_SYNC_SITES:
                missing.remove(key)
            else:
                unexpected.append((key[0], lineno, line))
    assert not unexpected, (
        "unexpected device→host sync in the fleet engine (each call is a "
        f"per-step pipeline sync): {unexpected}. Continuous batching "
        "materializes data on host only for request bookkeeping (the "
        "sampler's token ids); anything else host-known must be computed "
        "from host lists and carried through the Context *_host fields. "
        "If a new site is genuinely deliberate, add it to "
        "_SANCTIONED_SYNC_SITES with its reason."
    )
    assert not missing, (
        f"sanctioned sync sites disappeared; update _SANCTIONED_SYNC_SITES: {missing}"
    )


@pytest.mark.parametrize(
    "host_kwargs",
    [
        {"cu_seqlens_q_host": torch.tensor([0, 4])},
        {"cu_seqlens_k_host": torch.tensor([0, 4])},
    ],
    ids=["q_host", "k_host"],
)
def test_varlen_paged_sdpa_rejects_device_host_fields(host_kwargs: dict) -> None:
    # Shapes are irrelevant: the guard raises before the kernels run.
    with pytest.raises(TypeError, match="host-side Python ints"):
        varlen_paged_sdpa(
            torch.randn(4, H, D),
            torch.zeros(2, 2, H_KV, D),
            torch.zeros(2, 2, H_KV, D),
            num_heads=H,
            num_kv_heads=H_KV,
            head_dim=D,
            cu_seqlens_q=torch.tensor([0, 4]),
            cu_seqlens_k=torch.tensor([0, 4]),
            block_tables=torch.zeros(1, 1, dtype=torch.long),
            **host_kwargs,
        )
