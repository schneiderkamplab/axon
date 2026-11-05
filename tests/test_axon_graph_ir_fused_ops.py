"""Neutral fused-op graph passes: ``_fused_add_rmsnorm`` (stage 1).

The pass lives entirely in the graph layer: it rewrites ``add`` -> ``NN.rmsnorm``
call sites into a single multi-output ``_fused_add_rmsnorm`` node for targets
whose codegen declares the op (``_NEUTRAL_FUSED_OPS_BY_TARGET``). These tests
pin the matcher contract — what fuses, what deliberately does not — and the
rewrite count on the real qwen3 serving graph.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from synapse.axon.ast import (
    TypeBool,
    TypeFloat,
    TypeNull,
    TypeOptional,
    TypePath,
    TypeTensor,
    TypeTuple,
)
from synapse.axon.graph_ir import (
    GraphLiteral,
    GraphModule,
    GraphNode,
    GraphOp,
    GraphPath,
    GraphProgram,
    GraphValue,
    GraphValueRef,
)
from synapse.axon.graph_ir.optimize import (
    _FUSED_ADD_RMSNORM_OP,
    _FUSED_QK_NORM_ROPE_OP,
    _NEUTRAL_FUSED_OPS_BY_TARGET,
    _neutral_fused_op_enabled,
    _rewrite_neutral_fused_add_rmsnorm,
    _rewrite_neutral_fused_qk_norm_rope,
    _rmsnorm_callee_scalar_operands,
)

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parent.parent
QWEN3_AXON = REPO / "synapse" / "models" / "qwen3" / "generic-qwen3.axon"

TENSOR_T = TypeTensor("Tensor", ("B", "S", "D"))
QK_T = TypeTensor("Tensor", ("B", "H", "S", "R"))
SIN_T = TypeTensor("Tensor", ("B", "HM", "S", "R"))
SCALE_PATH_T = TypeOptional(inner=TypePath())
EPS_LITERAL = GraphLiteral(value=1e-6, type_expr=TypeFloat())
CAST_LITERAL = GraphLiteral(value=True, type_expr=TypeBool())
NULL_LITERAL = GraphLiteral(value=None, type_expr=TypeNull())


def _ref(name: str) -> GraphValueRef:
    return GraphValueRef(name, TENSOR_T, TENSOR_T.dims)


def _node(id, op, inputs, output_name, source_module):
    return GraphNode(
        id=id,
        op=GraphOp(op),
        inputs=tuple(inputs),
        attrs={},
        outputs=(GraphValue(output_name, TENSOR_T, TENSOR_T.dims),),
        source_module=source_module,
        type_expr=TENSOR_T,
        dims=TENSOR_T.dims,
    )


def _synthetic_program(*, weight_operand=None):
    """A minimal three-module graph with one add -> NN.rmsnorm site in main."""
    if weight_operand is None:
        weight_operand = GraphPath(absolute=False, parts=("w",))
    noscale = GraphModule(
        name="NN.rmsnorm_noscale",
        inputs=(GraphValue("x", TENSOR_T, TENSOR_T.dims),),
        outputs=(_ref("y"),),
        output_names=("y",),
        nodes=(
            _node(
                "noscale:0",
                "_rmsnorm",
                (_ref("x"), EPS_LITERAL, NULL_LITERAL, CAST_LITERAL),
                "y",
                "NN.rmsnorm_noscale",
            ),
        ),
    )
    rmsnorm = GraphModule(
        name="NN.rmsnorm",
        inputs=(
            GraphValue("x", TENSOR_T, TENSOR_T.dims),
            GraphValue("scale_path", SCALE_PATH_T, None),
        ),
        outputs=(_ref("ys"),),
        output_names=("ys",),
        nodes=(
            _node("rms:0", "NN.rmsnorm_noscale", (_ref("x"),), "y0", "NN.rmsnorm"),
            _node(
                "rms:1",
                "Params.param_scale",
                (_ref("y0"), GraphValueRef("scale_path", SCALE_PATH_T, None)),
                "ys",
                "NN.rmsnorm",
            ),
        ),
    )
    main = GraphModule(
        name="main",
        inputs=(
            GraphValue("x", TENSOR_T, TENSOR_T.dims),
            GraphValue("a", TENSOR_T, TENSOR_T.dims),
        ),
        outputs=(_ref("out"),),
        output_names=("out",),
        nodes=(
            _node("main:0", "core.binary.+", (_ref("x"), _ref("a")), "s", "main"),
            _node("main:1", "NN.rmsnorm", (_ref("s"), weight_operand), "n", "main"),
            _node("main:2", "core.binary.+", (_ref("n"), _ref("s")), "out", "main"),
        ),
    )
    return GraphProgram(modules=(main, rmsnorm, noscale), main_module="main", pragmas={})


def _fused_nodes(program: GraphProgram):
    return [
        node
        for module in program.modules
        for node in module.nodes
        if node.op.name == _FUSED_ADD_RMSNORM_OP
    ]


def _with_fused_add_rmsnorm_declared():
    import synapse.axon.graph_ir.optimize as optimize_module

    previous = optimize_module._NEUTRAL_FUSED_OPS_BY_TARGET
    optimize_module._NEUTRAL_FUSED_OPS_BY_TARGET = {
        **previous,
        "codegen2-torch": frozenset({_FUSED_ADD_RMSNORM_OP}),
    }

    def restore():
        optimize_module._NEUTRAL_FUSED_OPS_BY_TARGET = previous

    return restore


def test_fires_and_carries_both_outputs() -> None:
    restore = _with_fused_add_rmsnorm_declared()
    try:
        program = _synthetic_program()
        fused = _rewrite_neutral_fused_add_rmsnorm(program, target="codegen2-torch")
    finally:
        restore()
    nodes = _fused_nodes(fused)
    assert len(nodes) == 1
    node = nodes[0]
    assert [value.name for value in node.outputs] == ["n", "s"]
    assert node.type_expr.items == (TENSOR_T, TENSOR_T)
    assert [operand.name for operand in node.inputs[:2]] == ["x", "a"]
    assert isinstance(node.inputs[2], GraphPath)
    assert node.inputs[3] is EPS_LITERAL
    assert node.inputs[4] is CAST_LITERAL
    main = next(module for module in fused.modules if module.name == "main")
    assert [n.op.name for n in main.nodes] == [
        _FUSED_ADD_RMSNORM_OP,
        "core.binary.+",
    ]
    # the trailing consumer still reads both outputs by name
    consumer = main.nodes[1]
    assert [operand.name for operand in consumer.inputs] == ["n", "s"]
    # id/position of the deleted add node are kept
    assert node.id == "main:0"


def test_inert_without_target_or_declaration() -> None:
    program = _synthetic_program()
    assert _rewrite_neutral_fused_add_rmsnorm(program, target=None) is program
    assert not _neutral_fused_op_enabled(None, _FUSED_ADD_RMSNORM_OP)
    restore = _with_fused_add_rmsnorm_declared()
    try:
        import synapse.axon.graph_ir.optimize as optimize_module

        optimize_module._NEUTRAL_FUSED_OPS_BY_TARGET = {}
        other = _synthetic_program()
        assert (
            _rewrite_neutral_fused_add_rmsnorm(other, target="codegen2-torch")
            is other
        )
    finally:
        restore()


def test_callee_scalar_extraction_contract() -> None:
    # canonical body: single _rmsnorm node, carriable scalars
    noscale = GraphModule(
        name="NN.rmsnorm_noscale",
        inputs=(GraphValue("x", TENSOR_T, TENSOR_T.dims),),
        outputs=(_ref("y"),),
        output_names=("y",),
        nodes=(
            _node(
                "noscale:0",
                "_rmsnorm",
                (_ref("x"), EPS_LITERAL, NULL_LITERAL, CAST_LITERAL),
                "y",
                "NN.rmsnorm_noscale",
            ),
        ),
    )
    assert _rmsnorm_callee_scalar_operands(noscale) == (EPS_LITERAL, CAST_LITERAL)
    # a free/global reference is carriable (how the real qwen3 graph binds eps)
    free_eps = GraphValueRef("EPS", TypeFloat(), None)
    noscale_free = GraphModule(
        name="NN.rmsnorm_noscale",
        inputs=(GraphValue("x", TENSOR_T, TENSOR_T.dims),),
        outputs=(_ref("y"),),
        output_names=("y",),
        nodes=(
            _node(
                "noscale:0",
                "_rmsnorm",
                (_ref("x"), free_eps, NULL_LITERAL, CAST_LITERAL),
                "y",
                "NN.rmsnorm_noscale",
            ),
        ),
    )
    assert _rmsnorm_callee_scalar_operands(noscale_free) == (free_eps, CAST_LITERAL)
    # a reference bound to a callee parameter would dangle in the caller
    param_eps = GraphValueRef("eps", TypeFloat(), None)
    noscale_param = GraphModule(
        name="NN.rmsnorm_noscale",
        inputs=(
            GraphValue("x", TENSOR_T, TENSOR_T.dims),
            GraphValue("eps", TypeFloat(), None),
        ),
        outputs=(_ref("y"),),
        output_names=("y",),
        nodes=(
            _node(
                "noscale:0",
                "_rmsnorm",
                (_ref("x"), param_eps, NULL_LITERAL, CAST_LITERAL),
                "y",
                "NN.rmsnorm_noscale",
            ),
        ),
    )
    assert _rmsnorm_callee_scalar_operands(noscale_param) is None
    # anything but the canonical single-_rmsnorm body is rejected
    assert _rmsnorm_callee_scalar_operands(None) is None


def test_skips_unexpected_callee_body() -> None:
    from dataclasses import replace as dataclass_replace

    restore = _with_fused_add_rmsnorm_declared()
    try:
        program = _synthetic_program()
        # sabotage the callee body: two nodes is not the canonical shape
        noscale = next(
            module
            for module in program.modules
            if module.name == "NN.rmsnorm_noscale"
        )
        extra = _node(
            "noscale:1",
            "_rmsnorm",
            (_ref("x"), EPS_LITERAL, NULL_LITERAL, CAST_LITERAL),
            "y2",
            "NN.rmsnorm_noscale",
        )
        program = GraphProgram(
            modules=tuple(
                dataclass_replace(noscale, nodes=(*noscale.nodes, extra))
                if module.name == "NN.rmsnorm_noscale"
                else module
                for module in program.modules
            ),
            main_module="main",
            pragmas=program.pragmas,
        )
        fused = _rewrite_neutral_fused_add_rmsnorm(program, target="codegen2-torch")
    finally:
        restore()
    assert _fused_nodes(fused) == []
    assert fused is program


def test_skips_non_path_weight() -> None:
    restore = _with_fused_add_rmsnorm_declared()
    try:
        program = _synthetic_program(weight_operand=_ref("x"))
        fused = _rewrite_neutral_fused_add_rmsnorm(program, target="codegen2-torch")
    finally:
        restore()
    assert _fused_nodes(fused) == []
    assert fused is program


def _synthetic_inlined_program(*, via_noscale_call: bool = False):
    """The same computation after the optimizer inlines the rmsnorm body.

    ``main`` holds: add -> (_rmsnorm | NN.rmsnorm_noscale call) ->
    Params.param_scale -> trailing add consuming BOTH the scaled result and
    the sum.
    """
    norm_node = (
        _node("main:1", "NN.rmsnorm_noscale", (_ref("s"),), "n", "main")
        if via_noscale_call
        else _node(
            "main:1",
            "_rmsnorm",
            (_ref("s"), EPS_LITERAL, NULL_LITERAL, CAST_LITERAL),
            "n",
            "main",
        )
    )
    main = GraphModule(
        name="main",
        inputs=(
            GraphValue("x", TENSOR_T, TENSOR_T.dims),
            GraphValue("a", TENSOR_T, TENSOR_T.dims),
        ),
        outputs=(_ref("out"),),
        output_names=("out",),
        nodes=(
            _node("main:0", "core.binary.+", (_ref("x"), _ref("a")), "s", "main"),
            norm_node,
            _node(
                "main:2",
                "Params.param_scale",
                (_ref("n"), GraphPath(absolute=False, parts=("w",))),
                "ps",
                "main",
            ),
            _node("main:3", "core.binary.+", (_ref("ps"), _ref("s")), "out", "main"),
        ),
    )
    return GraphProgram(
        modules=(main, _synthetic_program().modules[1], _synthetic_program().modules[2]),
        main_module="main",
        pragmas={},
    )


def test_fires_on_inlined_chain() -> None:
    restore = _with_fused_add_rmsnorm_declared()
    try:
        program = _synthetic_inlined_program()
        fused = _rewrite_neutral_fused_add_rmsnorm(program, target="codegen2-torch")
    finally:
        restore()
    nodes = _fused_nodes(fused)
    assert len(nodes) == 1
    node = nodes[0]
    assert [value.name for value in node.outputs] == ["ps", "s"]
    assert [operand.name for operand in node.inputs[:2]] == ["x", "a"]
    assert node.inputs[3] is EPS_LITERAL
    assert node.inputs[4] is CAST_LITERAL
    main = next(module for module in fused.modules if module.name == "main")
    assert [n.op.name for n in main.nodes] == [
        _FUSED_ADD_RMSNORM_OP,
        "core.binary.+",
    ]
    assert [operand.name for operand in main.nodes[1].inputs] == ["ps", "s"]


def test_fires_on_partially_inlined_chain() -> None:
    restore = _with_fused_add_rmsnorm_declared()
    try:
        program = _synthetic_inlined_program(via_noscale_call=True)
        fused = _rewrite_neutral_fused_add_rmsnorm(program, target="codegen2-torch")
    finally:
        restore()
    nodes = _fused_nodes(fused)
    assert len(nodes) == 1
    node = nodes[0]
    assert [value.name for value in node.outputs] == ["ps", "s"]
    # eps comes from the noscale callee body (a carriable literal there)
    assert node.inputs[3] is EPS_LITERAL
    main = next(module for module in fused.modules if module.name == "main")
    assert [n.op.name for n in main.nodes] == [
        _FUSED_ADD_RMSNORM_OP,
        "core.binary.+",
    ]


def test_survives_the_full_optimizer() -> None:
    from synapse.axon import GraphOptimizeConfig, optimize_graph_program

    restore = _with_fused_add_rmsnorm_declared()
    try:
        program = _synthetic_program()
        optimized = optimize_graph_program(
            program,
            config=GraphOptimizeConfig(backend_intrinsics="codegen2-torch:*"),
        )
    finally:
        restore()
    nodes = _fused_nodes(optimized)
    assert len(nodes) == 1
    main = next(module for module in optimized.modules if module.name == "main")
    # every fused output stays consumed through the pipeline's renames
    fused_output_names = {value.name for value in nodes[0].outputs}
    consumed = {
        operand.name
        for node in main.nodes
        for operand in node.inputs
        if isinstance(operand, GraphValueRef)
    }
    assert fused_output_names <= consumed


def test_emitted_decomposition_matches_reference() -> None:
    from synapse.axon import GraphOptimizeConfig, optimize_graph_program
    from synapse.axon.codegen2_torch import emit_model_code_from_graph_ir

    program = _synthetic_program()
    optimized = optimize_graph_program(
        program,
        config=GraphOptimizeConfig(backend_intrinsics="codegen2-torch:*"),
    )
    assert len(_fused_nodes(optimized)) == 1
    namespace: dict[str, object] = {}
    exec(emit_model_code_from_graph_ir(optimized), namespace)
    model_cls = namespace["GeneratedAxonModel"]
    weight = torch.arange(8, dtype=torch.float32).reshape(8) / 4.0 + 0.5
    model = model_cls.from_state_dict({"w": weight})
    x = torch.randn(2, 3, 8, generator=torch.Generator().manual_seed(7))
    a = torch.randn(2, 3, 8, generator=torch.Generator().manual_seed(11))

    actual = model.forward(x=x, a=a)
    summed = x + a
    normed = weight * (
        summed * torch.rsqrt(torch.mean(summed * summed, dim=-1, keepdim=True) + 1e-6)
    )
    expected = normed + summed
    assert torch.equal(actual, expected)


def test_interpreter_fused_matches_reference_chain() -> None:
    """The interpreter executes the fused graph with chain-equal results.

    The unfused twin cannot run here: the base interpreter has no
    ``Params.param_scale`` branch (a pre-existing gap), so no graph with
    ``NN.rmsnorm`` calls executes on it. The emitted-model test already pins
    the decomposition to this same reference bitwise, which covers the
    unfused side transitively.
    """
    from synapse.axon import GraphOptimizeConfig, optimize_graph_program
    from synapse.axon.codegen2_torch import Codegen2GraphModel

    fused = optimize_graph_program(
        _synthetic_program(),
        config=GraphOptimizeConfig(backend_intrinsics="codegen2-torch:*"),
    )
    assert len(_fused_nodes(fused)) == 1

    weight = torch.randn(8, generator=torch.Generator().manual_seed(3))
    x = torch.randn(2, 3, 8, generator=torch.Generator().manual_seed(7))
    a = torch.randn(2, 3, 8, generator=torch.Generator().manual_seed(11))
    model = Codegen2GraphModel(graph=fused, state_dict={"w": weight})
    actual = model.forward(x=x, a=a)

    summed = x + a
    summed_float = summed.float()
    normed = (
        summed_float * torch.rsqrt(torch.mean(summed_float * summed_float, dim=-1, keepdim=True) + 1e-6)
    ).to(dtype=summed.dtype)
    expected = (weight * normed) + summed
    assert torch.equal(actual, expected)


@pytest.fixture(scope="module")
def qwen3_fused_program():
    from server.loading import _compile_graph_program

    restore = _with_fused_add_rmsnorm_declared()
    try:
        return _compile_graph_program(
            QWEN3_AXON,
            checkpoint_dir=None,
            optimize_ast=True,
            optimize_graph=True,
            backend_intrinsics="codegen2-torch:__torch_paged_attention",
        )
    finally:
        restore()


@pytest.fixture(scope="module")
def qwen3_qk_fused_program():
    from server.loading import _compile_graph_program

    restore = _with_fused_qk_norm_rope_declared()
    try:
        return _compile_graph_program(
            QWEN3_AXON,
            checkpoint_dir=None,
            optimize_ast=True,
            optimize_graph=True,
            backend_intrinsics="codegen2-torch:__torch_paged_attention",
        )
    finally:
        restore()


def test_qwen3_serving_graph_fuses_the_residual_norm_sites(qwen3_fused_program) -> None:
    graph, _config = qwen3_fused_program
    # layers share one qwen3_block definition: one rewrite covers all callsites
    fused_sites = [
        (module.name, node)
        for module in graph.modules
        for node in module.nodes
        if node.op.name == _FUSED_ADD_RMSNORM_OP
    ]
    assert [name for name, _node in fused_sites] == ["qwen3_block"]
    for _name, node in fused_sites:
        assert len(node.outputs) == 2
        assert node.type_expr.items == tuple(value.type_expr for value in node.outputs)
        # eps arrives as the artifact's global EPS constant, cast_float literal
        assert isinstance(node.inputs[3], GraphValueRef | GraphLiteral)
        assert isinstance(node.inputs[4], GraphLiteral)
        assert node.inputs[4].value is True


def test_qwen3_sites_are_the_post_attention_residuals(qwen3_fused_program) -> None:
    graph, _config = qwen3_fused_program
    block = next(module for module in graph.modules if module.name == "qwen3_block")
    fused = next(node for node in block.nodes if node.op.name == _FUSED_ADD_RMSNORM_OP)
    normed, sum_value = fused.outputs
    consumers = {
        operand.name
        for other in block.nodes
        for operand in other.inputs
        if isinstance(operand, GraphValueRef)
    }
    assert {normed.name, sum_value.name} <= consumers
    # no plain add -> NN.rmsnorm pair is left behind in the block
    value_to_op = {
        output.name: node.op.name
        for node in block.nodes
        for output in node.outputs
    }
    for node in block.nodes:
        if node.op.name.startswith("NN.rmsnorm"):
            x_ref = next(
                operand
                for operand in node.inputs
                if isinstance(operand, GraphValueRef)
            )
            assert value_to_op.get(x_ref.name) != "core.binary.+"


# ---------------------------------------------------------------------------
# Stage 2: ``_fused_qk_norm_rope`` — per-head q/k rmsnorm + rope-pair fusion
# ---------------------------------------------------------------------------


def _ref4(name: str, t=QK_T) -> GraphValueRef:
    return GraphValueRef(name, t, t.dims)


def _multi_node(id, op, inputs, output_names, source_module, type_expr):
    outputs = tuple(
        GraphValue(name, value_type, value_type.dims)
        for name, value_type in zip(output_names, type_expr.items)
    )
    return GraphNode(
        id=id,
        op=GraphOp(op),
        inputs=tuple(inputs),
        attrs={},
        outputs=outputs,
        source_module=source_module,
        # single-output nodes carry the bare type; multi-output nodes the tuple
        type_expr=type_expr if len(outputs) > 1 else type_expr.items[0],
        dims=None,
    )


def _qk_rope_synthetic_program(
    *,
    q_weight_operand=None,
    k_weight_operand=None,
    rope_inputs=None,
    q_extra_consumer=False,
    break_callee_body=False,
):
    """A minimal graph with one rmsnorm(q) + rmsnorm(k) -> rope-pair site."""
    if q_weight_operand is None:
        q_weight_operand = GraphPath(absolute=False, parts=("wq",))
    if k_weight_operand is None:
        k_weight_operand = GraphPath(absolute=False, parts=("wk",))
    if rope_inputs is None:
        rope_inputs = ("qn", "kn", "sin", "cos")

    noscale = GraphModule(
        name="NN.rmsnorm_noscale",
        inputs=(GraphValue("x", QK_T, QK_T.dims),),
        outputs=(_ref4("y"),),
        output_names=("y",),
        nodes=(
            _multi_node(
                "noscale:0",
                "_rmsnorm",
                (_ref4("x"), EPS_LITERAL, NULL_LITERAL, CAST_LITERAL),
                ("y",),
                "NN.rmsnorm_noscale",
                TypeTuple((QK_T,)),
            ),
        ),
    )
    rmsnorm_nodes = (
        _multi_node(
            "rms:0", "NN.rmsnorm_noscale", (_ref4("x"),), ("y0",), "NN.rmsnorm", TypeTuple((QK_T,))
        ),
        _multi_node(
            "rms:1",
            "Params.param_scale",
            (_ref4("y0"), GraphValueRef("scale_path", SCALE_PATH_T, None)),
            ("ys",),
            "NN.rmsnorm",
            TypeTuple((QK_T,)),
        ),
    )
    if break_callee_body:
        rmsnorm_nodes = (rmsnorm_nodes[0],)
    rmsnorm = GraphModule(
        name="NN.rmsnorm",
        inputs=(
            GraphValue("x", QK_T, QK_T.dims),
            GraphValue("scale_path", SCALE_PATH_T, None),
        ),
        outputs=(_ref4("ys"),),
        output_names=("ys",),
        nodes=rmsnorm_nodes,
    )
    main_nodes = [
        _multi_node(
            "main:0",
            "NN.rmsnorm",
            (_ref4("q_src"), q_weight_operand),
            ("qn",),
            "main",
            TypeTuple((QK_T,)),
        ),
        _multi_node(
            "main:1",
            "NN.rmsnorm",
            (_ref4("k_src"), k_weight_operand),
            ("kn",),
            "main",
            TypeTuple((QK_T,)),
        ),
        _multi_node(
            "main:2",
            "Positions.rope_pair_base_factors",
            tuple(_ref4(name) if name in ("qn", "kn") else _ref4(name, SIN_T) for name in rope_inputs),
            ("qr", "kr"),
            "main",
            TypeTuple((QK_T, QK_T)),
        ),
    ]
    if q_extra_consumer:
        main_nodes.append(
            _multi_node(
                "main:2b", "core.alias", (_ref4("qn"),), ("qn_alias",), "main", TypeTuple((QK_T,))
            )
        )
    main = GraphModule(
        name="main",
        inputs=(
            GraphValue("q_src", QK_T, QK_T.dims),
            GraphValue("k_src", QK_T, QK_T.dims),
            GraphValue("sin", SIN_T, SIN_T.dims),
            GraphValue("cos", SIN_T, SIN_T.dims),
        ),
        outputs=(_ref4("qr"), _ref4("kr")),
        output_names=("qr", "kr"),
        nodes=tuple(main_nodes),
    )
    return GraphProgram(modules=(main, rmsnorm, noscale), main_module="main", pragmas={})


def _with_fused_qk_norm_rope_declared():
    import synapse.axon.graph_ir.optimize as optimize_module

    previous = optimize_module._NEUTRAL_FUSED_OPS_BY_TARGET
    optimize_module._NEUTRAL_FUSED_OPS_BY_TARGET = {
        **previous,
        "codegen2-torch": previous.get("codegen2-torch", frozenset()) | {_FUSED_QK_NORM_ROPE_OP},
    }

    def restore():
        optimize_module._NEUTRAL_FUSED_OPS_BY_TARGET = previous

    return restore


def _without_fused_qk_norm_rope_declared():
    """Baseline twin: the op stays undeclared so every site keeps its decomposition."""
    import synapse.axon.graph_ir.optimize as optimize_module

    previous = optimize_module._NEUTRAL_FUSED_OPS_BY_TARGET
    optimize_module._NEUTRAL_FUSED_OPS_BY_TARGET = {
        **previous,
        "codegen2-torch": previous.get("codegen2-torch", frozenset()) - {_FUSED_QK_NORM_ROPE_OP},
    }

    def restore():
        optimize_module._NEUTRAL_FUSED_OPS_BY_TARGET = previous

    return restore


def test_qk_norm_rope_fires_and_keeps_rope_outputs() -> None:
    program = _qk_rope_synthetic_program()
    restore = _with_fused_qk_norm_rope_declared()
    try:
        rewritten = _rewrite_neutral_fused_qk_norm_rope(program, target="codegen2-torch")
    finally:
        restore()
    assert rewritten is not program
    main = next(module for module in rewritten.modules if module.name == "main")
    by_op = {}
    for node in main.nodes:
        by_op.setdefault(node.op.name, []).append(node)
    # the two norm nodes are consumed; the rope call is replaced in place
    assert "NN.rmsnorm" not in by_op
    assert "Positions.rope_pair_base_factors" not in by_op
    fused = by_op[_FUSED_QK_NORM_ROPE_OP]
    assert len(fused) == 1
    node = fused[0]
    assert [value.name for value in node.outputs] == ["qr", "kr"]
    assert [value.name for value in node.inputs[0:2]] == ["q_src", "k_src"]
    assert isinstance(node.inputs[2], GraphPath) and node.inputs[2].parts == ("wq",)
    assert isinstance(node.inputs[3], GraphPath) and node.inputs[3].parts == ("wk",)
    assert [value.name for value in node.inputs[4:6]] == ["sin", "cos"]
    assert node.inputs[6] == EPS_LITERAL and node.inputs[7] == CAST_LITERAL
    # the fused outputs are the module outputs (qr/kr consumed downstream)
    assert [value.name for value in main.outputs] == ["qr", "kr"]


def test_qk_norm_rope_inert_without_target_or_declaration() -> None:
    program = _qk_rope_synthetic_program()
    # no target: never fires
    assert _rewrite_neutral_fused_qk_norm_rope(program, target=None) is program
    # a target that has not declared the op: never fires (registry untouched)
    assert (
        _rewrite_neutral_fused_qk_norm_rope(program, target="codegen2-mlx") is program
    )


def test_qk_norm_rope_skips_norm_with_other_consumers() -> None:
    program = _qk_rope_synthetic_program(q_extra_consumer=True)
    restore = _with_fused_qk_norm_rope_declared()
    try:
        rewritten = _rewrite_neutral_fused_qk_norm_rope(program, target="codegen2-torch")
    finally:
        restore()
    assert rewritten is program  # q-norm output has a second consumer: leave it


def test_qk_norm_rope_skips_non_path_weight() -> None:
    program = _qk_rope_synthetic_program(
        q_weight_operand=_ref4("computed_scale"),
    )
    restore = _with_fused_qk_norm_rope_declared()
    try:
        rewritten = _rewrite_neutral_fused_qk_norm_rope(program, target="codegen2-torch")
    finally:
        restore()
    assert rewritten is program


def test_qk_norm_rope_skips_unexpected_callee_body() -> None:
    program = _qk_rope_synthetic_program(break_callee_body=True)
    restore = _with_fused_qk_norm_rope_declared()
    try:
        rewritten = _rewrite_neutral_fused_qk_norm_rope(program, target="codegen2-torch")
    finally:
        restore()
    assert rewritten is program


def test_qk_norm_rope_skips_explicit_interleaved_operand() -> None:
    program = _qk_rope_synthetic_program(
        rope_inputs=("qn", "kn", "sin", "cos", "interleaved"),
    )
    restore = _with_fused_qk_norm_rope_declared()
    try:
        rewritten = _rewrite_neutral_fused_qk_norm_rope(program, target="codegen2-torch")
    finally:
        restore()
    assert rewritten is program


def test_qk_norm_rope_survives_the_full_optimizer(qwen3_qk_fused_program) -> None:
    graph, _config = qwen3_qk_fused_program
    block = next(module for module in graph.modules if module.name == "qwen3_block")
    fused = [node for node in block.nodes if node.op.name == _FUSED_QK_NORM_ROPE_OP]
    assert len(fused) == 1
    node = fused[0]
    assert len(node.outputs) == 2
    assert node.type_expr.items == tuple(value.type_expr for value in node.outputs)
    # q/k inputs are the pre-norm operands; weights are parameter paths
    assert isinstance(node.inputs[0], GraphValueRef)
    assert isinstance(node.inputs[1], GraphValueRef)
    assert isinstance(node.inputs[2], GraphPath)
    assert isinstance(node.inputs[3], GraphPath)
    # sin/cos ride along as plain value refs, eps as the artifact global
    assert isinstance(node.inputs[4], GraphValueRef)
    assert isinstance(node.inputs[5], GraphValueRef)
    assert isinstance(node.inputs[6], GraphValueRef | GraphLiteral)
    assert isinstance(node.inputs[7], GraphLiteral) and node.inputs[7].value is True
    # the q/k norms are gone; the only rmsnorm left in the block is the
    # block-entry input_layernorm (its residual add lives in the caller's
    # loop — the cross-module site, deliberately out of scope here)
    remaining_norms = [n for n in block.nodes if n.op.name == "NN.rmsnorm"]
    assert len(remaining_norms) == 1
    assert isinstance(remaining_norms[0].inputs[0], GraphValueRef)
    assert remaining_norms[0].inputs[0].name == "x"
    assert not [n for n in block.nodes if n.op.name.startswith("Positions.rope_pair")]
    consumed = {
        operand.name
        for other in block.nodes
        for operand in other.inputs
        if isinstance(operand, GraphValueRef)
    }
    assert {value.name for value in node.outputs} <= consumed


def test_qk_emitted_decomposition_matches_reference_chain() -> None:
    """The torch lowering of ``_fused_qk_norm_rope`` is bitwise-equal to the
    decomposed chain it replaces (per-head rmsnorm with float32 statistics,
    cast back before the weight multiply, then the builtin's rotate-half
    rope with torch's dtype promotions).
    """
    from synapse.axon import GraphOptimizeConfig, optimize_graph_program
    from synapse.axon.codegen2_torch import emit_model_code_from_graph_ir

    restore = _with_fused_qk_norm_rope_declared()
    try:
        fused = optimize_graph_program(
            _qk_rope_synthetic_program(),
            config=GraphOptimizeConfig(backend_intrinsics="codegen2-torch:*"),
        )
    finally:
        restore()
    assert len(_qk_fused_nodes(fused)) == 1

    namespace: dict[str, object] = {}
    exec(emit_model_code_from_graph_ir(fused), namespace)
    model_cls = namespace["GeneratedAxonModel"]
    model = model_cls.from_state_dict(
        {
            "wq": torch.randn(8, generator=torch.Generator().manual_seed(5), dtype=torch.float16),
            "wk": torch.randn(8, generator=torch.Generator().manual_seed(6), dtype=torch.float16),
        }
    )
    gen = torch.Generator().manual_seed(7)
    q_src = torch.randn(2, 4, 3, 8, generator=gen, dtype=torch.float16)
    k_src = torch.randn(2, 2, 3, 8, generator=gen, dtype=torch.float16)
    sin = torch.randn(2, 1, 3, 8, generator=gen)
    cos = torch.randn(2, 1, 3, 8, generator=gen)
    result = model.forward(q_src=q_src, k_src=k_src, sin=sin, cos=cos)
    q_out, k_out = result["qr"], result["kr"]

    def chain(x, w):
        xf = x.float()
        normed = (xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + 1e-6)).to(dtype=x.dtype) * w
        half = x.shape[-1] // 2
        rotated = torch.cat((-normed[..., half:], normed[..., :half]), dim=-1)
        return (normed * cos) + (rotated * sin)

    assert torch.equal(q_out, chain(q_src, model.state_dict_tensors["wq"]))
    assert torch.equal(k_out, chain(k_src, model.state_dict_tensors["wk"]))
    # float32 sin/cos promote the rope output to float32 exactly as the
    # decomposition does (paged attention then runs in that dtype)
    assert q_out.dtype == torch.float32 and k_out.dtype == torch.float32


def test_qk_interpreter_fused_matches_reference_chain() -> None:
    from synapse.axon import GraphOptimizeConfig, optimize_graph_program
    from synapse.axon.codegen2_torch import Codegen2GraphModel

    restore = _with_fused_qk_norm_rope_declared()
    try:
        fused = optimize_graph_program(
            _qk_rope_synthetic_program(),
            config=GraphOptimizeConfig(backend_intrinsics="codegen2-torch:*"),
        )
    finally:
        restore()
    assert len(_qk_fused_nodes(fused)) == 1

    wq = torch.randn(8, generator=torch.Generator().manual_seed(5))
    wk = torch.randn(8, generator=torch.Generator().manual_seed(6))
    gen = torch.Generator().manual_seed(7)
    q_src = torch.randn(2, 4, 3, 8, generator=gen)
    k_src = torch.randn(2, 2, 3, 8, generator=gen)
    sin = torch.randn(2, 1, 3, 8, generator=gen)
    cos = torch.randn(2, 1, 3, 8, generator=gen)
    model = Codegen2GraphModel(graph=fused, state_dict={"wq": wq, "wk": wk})
    result = model.forward(q_src=q_src, k_src=k_src, sin=sin, cos=cos)
    q_out, k_out = result["qr"], result["kr"]

    def chain(x, w):
        xf = x.float()
        normed = (xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + 1e-6)).to(dtype=x.dtype) * w
        half = x.shape[-1] // 2
        rotated = torch.cat((-normed[..., half:], normed[..., :half]), dim=-1)
        return (normed * cos) + (rotated * sin)

    assert torch.equal(q_out, chain(q_src, wq))
    assert torch.equal(k_out, chain(k_src, wk))


def _qk_fused_nodes(program: GraphProgram):
    return [
        node
        for module in program.modules
        for node in module.nodes
        if node.op.name == _FUSED_QK_NORM_ROPE_OP
    ]
