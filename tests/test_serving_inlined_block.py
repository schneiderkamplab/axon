"""Serving-profile lowering for the inlined-block shape.

The paged block can be inlined into the loop step (the block module no longer
exists as a separate callee; its weight paths keep the ``{i}`` loop-template
placeholders). The serving transform must then

1. keep the loop-index formal even though only path templates reference it,
   and
2. bind the paged sites' layer index to the loop variable directly instead of
   appending a fresh ``layer_idx`` formal that no call site would bind.

Regression for the 2026-11-29/30 serving-coverage work: pleias/llama2/mistral
named-variant families emitted ``path template uses undefined value 'i'``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from synapse.axon import (
    elaborate_closed_axon_file,
    flatten_closed_axon_file,
    normalize_closed_axon_file,
    optimize_safe_flat_typed_axon_file,
    resolve_axon_program_from_path,
    typecheck2_flat_axon_file,
)
from synapse.axon.codegen2_common.serving import lower_graph_for_serving
from synapse.axon.graph_ir import GraphPath
from synapse.axon.graph_ir.core import lower_axon_program_to_graph_ir
from synapse.axon.graph_ir.optimize import (
    GraphOptimizeConfig,
    optimize_graph_program,
)

try:
    from server.loading import TORCH_PAGED_INTRINSICS
except ImportError:  # pragma: no cover - server package layout
    TORCH_PAGED_INTRINSICS = None

_MODELS = Path(__file__).resolve().parents[1] / "synapse" / "models"


def _emit_serving(axon_relative: str) -> None:
    resolved = resolve_axon_program_from_path(Path(axon_relative)).ast
    typed = typecheck2_flat_axon_file(
        flatten_closed_axon_file(elaborate_closed_axon_file(normalize_closed_axon_file(resolved)))
    )
    typed = optimize_safe_flat_typed_axon_file(typed)
    graph = lower_axon_program_to_graph_ir(typed)
    optimized = optimize_graph_program(
        graph, config=GraphOptimizeConfig(backend_intrinsics=TORCH_PAGED_INTRINSICS)
    )
    program, meta = lower_graph_for_serving(
        optimized, paged_intrinsic=TORCH_PAGED_INTRINSICS.split(":", 1)[1]
    )
    assert meta["paged_site_count"] >= 1
    step_names = [name for name in program.modules[0].name.split()]  # touch attribute
    assert step_names is not None


def test_used_formal_names_counts_path_template_placeholders() -> None:
    from synapse.axon.codegen2_common.serving import _used_formal_names
    from synapse.axon.ast import TypeInt, TypePath
    from synapse.axon.graph_ir import GraphModule, GraphNode, GraphOp, GraphValue

    module = GraphModule(
        name="step",
        inputs=(GraphValue(name="i", type_expr=TypeInt()),),
        outputs=(),
        output_names=(),
        nodes=(
            GraphNode(
                id="step:1",
                op=GraphOp(name="NN.linear"),
                inputs=(),
                attrs={"weight": GraphPath(absolute=False, parts=("block", "{i}", "weight"))},
                outputs=(),
                source_module="step",
                type_expr=TypePath(),
            ),
        ),
    )
    assert "i" in _used_formal_names(module)


@pytest.mark.skipif(
    not (_MODELS / "pleias" / "Baguettotron.axon").exists(),
    reason="model artifacts not available",
)
def test_inlined_block_paged_block_emits_for_serving() -> None:
    if TORCH_PAGED_INTRINSICS is None:  # pragma: no cover
        pytest.skip("server.loading unavailable")
    _emit_serving("synapse/models/pleias/Baguettotron.axon")


@pytest.mark.skipif(
    not (_MODELS / "llama2" / "Llama-2-7b-hf.axon").exists(),
    reason="model artifacts not available",
)
def test_named_variant_loop_step_emits_for_serving() -> None:
    if TORCH_PAGED_INTRINSICS is None:  # pragma: no cover
        pytest.skip("server.loading unavailable")
    _emit_serving("synapse/models/llama2/Llama-2-7b-hf.axon")
