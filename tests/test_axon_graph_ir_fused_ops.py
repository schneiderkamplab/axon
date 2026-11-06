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
    TypeDim,
    TypeFloat,
    TypeInt,
    TypeNull,
    TypeOptional,
    TypePath,
    TypeString,
    TypeTensor,
    TypeTuple,
)
from synapse.axon.graph_ir import (
    GraphExpr,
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
    _FUSED_SOFTMAX_TOPK_OP,
    _FUSED_SWIGLU_OP,
    _NEUTRAL_FUSED_OPS_BY_TARGET,
    _neutral_fused_op_enabled,
    _rewrite_cross_block_fused_add_rmsnorm,
    _rewrite_neutral_fused_add_rmsnorm,
    _rewrite_neutral_fused_qk_norm_rope,
    _rewrite_neutral_fused_softmax_topk,
    _rewrite_neutral_fused_swiglu,
    _rmsnorm_callee_scalar_operands,
)

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
QWEN3_AXON = REPO / "synapse" / "models" / "qwen3" / "generic-qwen3.axon"
QWEN3_MOE_AXON = REPO / "synapse" / "models" / "qwen3-moe" / "generic-qwen3-moe.axon"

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
    # stage 1 fuses each block's post-attention residual norm; stage 4 then
    # fuses the block-entry norm (reading the carried m_prev) and the final
    # epilogue norm the same way — two sites in the block, one in main
    fused_sites = [
        (module.name, node)
        for module in graph.modules
        for node in module.nodes
        if node.op.name == _FUSED_ADD_RMSNORM_OP
    ]
    assert sorted(name for name, _node in fused_sites) == ["qwen3", "qwen3_block", "qwen3_block"]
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
    # the q/k norms are gone, and stage 4 has fused the block-entry
    # input_layernorm into the carried (residual, m_prev) pair — no plain
    # rmsnorm call remains anywhere in the block
    remaining_norms = [n for n in block.nodes if n.op.name == "NN.rmsnorm"]
    assert remaining_norms == []
    head = block.nodes[0]
    assert head.op.name == _FUSED_ADD_RMSNORM_OP
    assert [operand.name for operand in head.inputs[:2]] == ["x", "m_prev"]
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


# ---------------------------------------------------------------------------
# Stage 3: ``_fused_swiglu`` + ``_fused_softmax_topk`` — activation + router
# ---------------------------------------------------------------------------


GATE_T = TypeTensor("Tensor", ("B", "S", "F"))
UP_T = GATE_T
LOGITS_T = TypeTensor("Tensor", ("B", "S", "E"))
WEIGHTS_T = TypeTensor("Tensor", ("B", "S", "MK"))
DIM_T = TypeDim()
K_REF = GraphValueRef("MK", DIM_T, None)


def _dim_ref(name: str) -> GraphValueRef:
    return GraphValueRef(name, DIM_T, None)


def _typed_ref(name: str, t: TypeExpr) -> GraphValueRef:
    return GraphValueRef(name, t, t.dims if isinstance(t, TypeTensor) else None)


def _typed_value(name: str, t: TypeExpr) -> GraphValue:
    # tuple-typed values (multi-output bodies) carry no dims
    return GraphValue(name, t, t.dims if isinstance(t, TypeTensor) else None)


def _typed_node(id, op, inputs, output_name, source_module, type_expr, output_count=1):
    """Build a node with honest types.

    ``output_count == 1``: one output named ``output_name`` typed ``type_expr``
    (which may be a ``TypeTuple`` for tuple-valued bodies — those carry no
    dims). ``output_count == 2``: ``output_name`` is ``(name, type)`` pairs
    and the node type is their ``TypeTuple`` (the multi-output call shape).
    """
    if output_count == 1:
        outputs = (_typed_value(output_name, type_expr),)
        node_type = type_expr
    else:
        outputs = tuple(_typed_value(name, t) for name, t in output_name)
        node_type = TypeTuple(tuple(t for _, t in output_name))
    return GraphNode(
        id=id,
        op=GraphOp(op),
        inputs=tuple(inputs),
        attrs={},
        outputs=outputs,
        source_module=source_module,
        type_expr=node_type,
        dims=None,
    )


def _swiglu_synthetic_program(
    *,
    inline_silu=False,
    both_silu=False,
    extra_consumer=False,
    break_callee_body=False,
    broadcast=False,
):
    """A minimal graph with one ``silu(gate) * up`` site in main."""
    silu_body_nodes = (
        _typed_node("silu:0", "_activations_silu", (_typed_ref("x", GATE_T),), "y", "Activations.silu", GATE_T),
    )
    if break_callee_body:
        silu_body_nodes = (
            silu_body_nodes[0],
            _typed_node("silu:1", "core.alias", (_typed_ref("y", GATE_T),), "y2", "Activations.silu", GATE_T),
        )
    silu_module = GraphModule(
        name="Activations.silu",
        inputs=(_typed_value("x", GATE_T),),
        outputs=(_typed_ref("y", GATE_T),),
        output_names=("y",),
        nodes=silu_body_nodes,
    )
    up_type = UP_T if not broadcast else TypeTensor("Tensor", ("B", "S", "F2"))
    main_nodes = []
    if inline_silu:
        main_nodes.append(
            _typed_node("main:0", "_activations_silu", (_typed_ref("g", GATE_T),), "s", "main", GATE_T)
        )
    else:
        main_nodes.append(
            _typed_node("main:0", "Activations.silu", (_typed_ref("g", GATE_T),), "s", "main", GATE_T)
        )
        if both_silu:
            main_nodes.append(
                _typed_node("main:0b", "Activations.silu", (_typed_ref("u_src", GATE_T),), "s2", "main", GATE_T)
            )
    mul_inputs = (
        _typed_ref("s", GATE_T),
        _typed_ref("s2", GATE_T) if both_silu else _typed_ref("u", up_type),
    )
    main_nodes.append(
        _typed_node("main:1", "_mul", mul_inputs, "m", "main", GATE_T)
    )
    main_nodes.append(
        _typed_node("main:2", "core.alias", (_typed_ref("m", GATE_T),), "out", "main", GATE_T)
    )
    if extra_consumer:
        main_nodes.append(
            _typed_node("main:2b", "core.alias", (_typed_ref("s", GATE_T),), "s_alias", "main", GATE_T)
        )
    main = GraphModule(
        name="main",
        inputs=(
            _typed_value("g", GATE_T),
            _typed_value("u", up_type),
            _typed_value("u_src", GATE_T),
        ),
        outputs=(_typed_ref("out", GATE_T),),
        output_names=("out",),
        nodes=tuple(main_nodes),
    )
    return GraphProgram(modules=(main, silu_module), main_module="main", pragmas={})


def _with_stage3_declared():
    import synapse.axon.graph_ir.optimize as optimize_module

    previous = optimize_module._NEUTRAL_FUSED_OPS_BY_TARGET
    optimize_module._NEUTRAL_FUSED_OPS_BY_TARGET = {
        **previous,
        "codegen2-torch": previous.get("codegen2-torch", frozenset())
        | {_FUSED_SWIGLU_OP, _FUSED_SOFTMAX_TOPK_OP},
    }

    def restore():
        optimize_module._NEUTRAL_FUSED_OPS_BY_TARGET = previous

    return restore


def _swiglu_fused_nodes(program: GraphProgram):
    return [
        node
        for module in program.modules
        for node in module.nodes
        if node.op.name == _FUSED_SWIGLU_OP
    ]


def test_swiglu_fires_and_keeps_mul_output() -> None:
    restore = _with_stage3_declared()
    try:
        program = _swiglu_synthetic_program()
        fused = _rewrite_neutral_fused_swiglu(program, target="codegen2-torch")
    finally:
        restore()
    nodes = _swiglu_fused_nodes(fused)
    assert len(nodes) == 1
    node = nodes[0]
    assert [operand.name for operand in node.inputs] == ["g", "u"]
    assert [value.name for value in node.outputs] == ["m"]
    assert node.type_expr == GATE_T
    # id/position of the deleted mul node are kept; the silu call is gone
    assert node.id == "main:1"
    main = next(module for module in fused.modules if module.name == "main")
    assert [n.op.name for n in main.nodes] == [
        _FUSED_SWIGLU_OP,
        "core.alias",
    ]
    # the trailing consumer still reads the mul output by name
    assert [operand.name for operand in main.nodes[1].inputs] == ["m"]


def test_swiglu_inert_without_target_or_declaration() -> None:
    program = _swiglu_synthetic_program()
    assert _rewrite_neutral_fused_swiglu(program, target=None) is program
    assert not _neutral_fused_op_enabled(None, _FUSED_SWIGLU_OP)
    import synapse.axon.graph_ir.optimize as optimize_module

    restore = _with_stage3_declared()
    try:
        optimize_module._NEUTRAL_FUSED_OPS_BY_TARGET = {}
        other = _swiglu_synthetic_program()
        assert (
            _rewrite_neutral_fused_swiglu(other, target="codegen2-torch") is other
        )
    finally:
        restore()


def test_swiglu_fires_on_inlined_silu() -> None:
    restore = _with_stage3_declared()
    try:
        fused = _rewrite_neutral_fused_swiglu(
            _swiglu_synthetic_program(inline_silu=True), target="codegen2-torch"
        )
    finally:
        restore()
    nodes = _swiglu_fused_nodes(fused)
    assert len(nodes) == 1
    assert [operand.name for operand in nodes[0].inputs] == ["g", "u"]


def test_swiglu_skips_when_both_sides_are_silu() -> None:
    restore = _with_stage3_declared()
    try:
        fused = _rewrite_neutral_fused_swiglu(
            _swiglu_synthetic_program(both_silu=True), target="codegen2-torch"
        )
    finally:
        restore()
    assert _swiglu_fused_nodes(fused) == []


def test_swiglu_skips_silu_with_other_consumers() -> None:
    restore = _with_stage3_declared()
    try:
        fused = _rewrite_neutral_fused_swiglu(
            _swiglu_synthetic_program(extra_consumer=True), target="codegen2-torch"
        )
    finally:
        restore()
    assert _swiglu_fused_nodes(fused) == []


def test_swiglu_skips_unexpected_callee_body() -> None:
    restore = _with_stage3_declared()
    try:
        fused = _rewrite_neutral_fused_swiglu(
            _swiglu_synthetic_program(break_callee_body=True), target="codegen2-torch"
        )
    finally:
        restore()
    assert _swiglu_fused_nodes(fused) == []


def test_swiglu_skips_broadcast_shapes() -> None:
    restore = _with_stage3_declared()
    try:
        fused = _rewrite_neutral_fused_swiglu(
            _swiglu_synthetic_program(broadcast=True), target="codegen2-torch"
        )
    finally:
        restore()
    assert _swiglu_fused_nodes(fused) == []


def _router_synthetic_program(
    *,
    folded_div=True,
    wrong_window=False,
    extra_values_consumer=False,
    no_div=False,
    formal_k=False,
    break_topk_body=False,
    k_literal=False,
):
    """A minimal graph with one ``softmax -> topk -> renormalize`` site.

    Mirrors the compiled ``softmax_topk_router`` shape: canonical
    ``Tensor.softmax``/``Tensor.topk``/``Tensor.cumsum``/``Tensor.slice``
    callee bodies, the topk callee returning one tuple-typed output the call
    site unpacks, and the renormalizing divide either node-shaped or folded
    into the downstream ``cast_like`` operand. ``k_literal=True`` binds the
    top-k as a literal (the constant-folded shape: the slice window becomes
    ``k-1``/``k`` literals and no k-minus-one node exists) so the fused node
    can be executed without a dim-global binding.
    """
    softmax_module = GraphModule(
        name="Tensor.softmax",
        inputs=(_typed_value("x", LOGITS_T),),
        outputs=(_typed_ref("y", LOGITS_T),),
        output_names=("y",),
        nodes=(
            _typed_node(
                "softmax:0",
                "_softmax",
                (
                    _typed_ref("x", LOGITS_T),
                    GraphLiteral(value=-1, type_expr=DIM_T),
                    GraphLiteral(value="float32", type_expr=TypeString()),
                ),
                "y",
                "Tensor.softmax",
                LOGITS_T,
            ),
        ),
    )
    weights_type = WEIGHTS_T
    topk_inputs = 1 if not formal_k else 2
    if k_literal:
        k_operand: GraphOperand = GraphLiteral(value=3, type_expr=DIM_T)
        start_operand: GraphOperand = GraphLiteral(value=2, type_expr=DIM_T)
        end_operand: GraphOperand = GraphLiteral(value=3, type_expr=DIM_T)
    else:
        k_operand = K_REF
        start_operand = None  # built per-site below
        end_operand = K_REF
    topk_body_inputs = [
        _typed_ref("x", LOGITS_T),
        _dim_ref("k") if formal_k else k_operand,
        GraphLiteral(value=-1, type_expr=DIM_T),
        GraphLiteral(value=True, type_expr=TypeBool()),
        GraphLiteral(value=False, type_expr=TypeBool()),
    ]
    if break_topk_body:
        topk_body_inputs[4] = GraphLiteral(value=True, type_expr=TypeBool())
    topk_module = GraphModule(
        name="Tensor.topk",
        inputs=tuple(
            _typed_value(name, t)
            for name, t in (("x", LOGITS_T), ("k", DIM_T))[:topk_inputs]
        ),
        outputs=(_typed_ref("_v1", TypeTuple((weights_type, weights_type))),),
        output_names=("_v1",),
        nodes=(
            _typed_node(
                "topk:0",
                "_topk",
                tuple(topk_body_inputs),
                "_v1",
                "Tensor.topk",
                TypeTuple((weights_type, weights_type)),
            ),
        ),
    )
    cumsum_module = GraphModule(
        name="Tensor.cumsum",
        inputs=(_typed_value("x", weights_type),),
        outputs=(_typed_ref("y", weights_type),),
        output_names=("y",),
        nodes=(
            _typed_node(
                "cumsum:0",
                "_cumsum",
                (_typed_ref("x", weights_type), GraphLiteral(value=-1, type_expr=DIM_T)),
                "y",
                "Tensor.cumsum",
                weights_type,
            ),
        ),
    )
    slice_module = GraphModule(
        name="Tensor.slice",
        inputs=(
            _typed_value("x", weights_type),
            _typed_value("start", DIM_T),
            _typed_value("end", DIM_T),
        ),
        outputs=(_typed_ref("y", weights_type),),
        output_names=("y",),
        nodes=(
            _typed_node(
                "slice:0",
                "_slice",
                (
                    _typed_ref("x", weights_type),
                    GraphLiteral(value=-1, type_expr=DIM_T),
                    _dim_ref("start"),
                    _dim_ref("end"),
                ),
                "y",
                "Tensor.slice",
                weights_type,
            ),
        ),
    )
    main_nodes = [
        _typed_node("main:0", "Tensor.softmax", (_typed_ref("logits", LOGITS_T),), "_v3", "main", LOGITS_T),
        _typed_node(
            "main:1",
            "Tensor.topk",
            (_typed_ref("_v3", LOGITS_T),) + ((_dim_ref("MK"),) if formal_k else ()),
            (("_v4", weights_type), ("_v5", weights_type)),
            "main",
            None,
            output_count=2,
        ),
    ]
    if no_div:
        main_nodes.append(
            _typed_node("main:2", "Tensor.cast_like", (_typed_ref("_v4", weights_type), _typed_ref("x", GATE_T)), "_v9", "main", weights_type)
        )
    else:
        main_nodes.append(
            _typed_node("main:2", "Tensor.cumsum", (_typed_ref("_v4", weights_type),), "_v6", "main", weights_type)
        )
        if k_literal:
            start = start_operand
            end = end_operand
        else:
            main_nodes.append(
                _typed_node(
                    "main:3",
                    "core.binary.-",
                    (K_REF, GraphLiteral(value=1, type_expr=TypeInt())),
                    "_v7",
                    "main",
                    DIM_T,
                )
            )
            start = _dim_ref("MK") if wrong_window else _typed_ref("_v7", DIM_T)
            end = K_REF
        main_nodes.append(
            _typed_node(
                "main:4",
                "Tensor.slice",
                (_typed_ref("_v6", weights_type), start, end),
                "_v8",
                "main",
                weights_type,
            )
        )
        if folded_div:
            divide = GraphExpr(
                op=GraphOp("core.binary./"),
                inputs=(_typed_ref("_v4", weights_type), _typed_ref("_v8", weights_type)),
                attrs={},
                type_expr=weights_type,
            )
            # Executable (k_literal) programs face the emitter/interpreter
            # directly, so the cast site is the builtin's inlined
            # ``_cast_like`` primitive: this synthetic program keeps every
            # callee single-use, the optimizer prunes those modules, and a
            # ``Tensor.cast_like`` call would dangle without its module (real
            # graphs keep the module because cast_like has many callers).
            cast_op = "_cast_like" if k_literal else "Tensor.cast_like"
            main_nodes.append(
                _typed_node("main:5", cast_op, (divide, _typed_ref("x", GATE_T)), "_v9", "main", weights_type)
            )
        else:
            main_nodes.append(
                _typed_node(
                    "main:5",
                    "core.binary./",
                    (_typed_ref("_v4", weights_type), _typed_ref("_v8", weights_type)),
                    "_vd",
                    "main",
                    weights_type,
                )
            )
            main_nodes.append(
                _typed_node("main:6", "Tensor.cast_like", (_typed_ref("_vd", weights_type), _typed_ref("x", GATE_T)), "_v9", "main", weights_type)
            )
    main_nodes.append(
        _typed_node("main:7", "core.alias", (_typed_ref("_v9", weights_type),), "out_w", "main", weights_type)
    )
    main_nodes.append(
        _typed_node("main:8", "core.alias", (_typed_ref("_v5", weights_type),), "out_i", "main", weights_type)
    )
    if extra_values_consumer:
        main_nodes.append(
            _typed_node("main:8b", "core.alias", (_typed_ref("_v4", weights_type),), "_v4_alias", "main", weights_type)
        )
    main = GraphModule(
        name="main",
        inputs=(
            _typed_value("logits", LOGITS_T),
            _typed_value("x", GATE_T),
        ),
        outputs=(_typed_ref("out_w", weights_type), _typed_ref("out_i", weights_type)),
        output_names=("out_w", "out_i"),
        nodes=tuple(main_nodes),
    )
    modules = [main, softmax_module, topk_module, cumsum_module, slice_module]
    return GraphProgram(modules=tuple(modules), main_module="main", pragmas={})


def _softmax_topk_fused_nodes(program: GraphProgram):
    return [
        node
        for module in program.modules
        for node in module.nodes
        if node.op.name == _FUSED_SOFTMAX_TOPK_OP
    ]


def test_softmax_topk_fires_and_keeps_both_outputs() -> None:
    restore = _with_stage3_declared()
    try:
        program = _router_synthetic_program()
        fused = _rewrite_neutral_fused_softmax_topk(program, target="codegen2-torch")
    finally:
        restore()
    nodes = _softmax_topk_fused_nodes(fused)
    assert len(nodes) == 1
    node = nodes[0]
    # logits + the carriable top-k scalar; both original outputs kept
    assert [operand.name for operand in node.inputs] == ["logits", "MK"]
    assert [value.name for value in node.outputs] == ["_v4", "_v5"]
    assert isinstance(node.type_expr, TypeTuple)
    assert node.id == "main:1"
    main = next(module for module in fused.modules if module.name == "main")
    # softmax/cumsum/slice/div are gone; the k-minus-one node is NOT consumed
    # by the pass (it only verified the slice window against it) and stays
    # until dead-temp elimination removes it on the next optimizer iteration;
    # the div consumer now reads the fused weights output directly
    assert [n.op.name for n in main.nodes] == [
        _FUSED_SOFTMAX_TOPK_OP,
        "core.binary.-",
        "Tensor.cast_like",
        "core.alias",
        "core.alias",
    ]
    cast_like = main.nodes[2]
    assert [operand.name for operand in cast_like.inputs] == ["_v4", "x"]


def test_softmax_topk_fires_on_node_shaped_div() -> None:
    restore = _with_stage3_declared()
    try:
        program = _router_synthetic_program(folded_div=False)
        fused = _rewrite_neutral_fused_softmax_topk(program, target="codegen2-torch")
    finally:
        restore()
    nodes = _softmax_topk_fused_nodes(fused)
    assert len(nodes) == 1
    main = next(module for module in fused.modules if module.name == "main")
    assert [n.op.name for n in main.nodes] == [
        _FUSED_SOFTMAX_TOPK_OP,
        "core.binary.-",
        "Tensor.cast_like",
        "core.alias",
        "core.alias",
    ]
    assert [operand.name for operand in main.nodes[2].inputs] == ["_v4", "x"]


def test_softmax_topk_inert_without_target_or_declaration() -> None:
    program = _router_synthetic_program()
    assert _rewrite_neutral_fused_softmax_topk(program, target=None) is program
    assert not _neutral_fused_op_enabled(None, _FUSED_SOFTMAX_TOPK_OP)
    import synapse.axon.graph_ir.optimize as optimize_module

    restore = _with_stage3_declared()
    try:
        optimize_module._NEUTRAL_FUSED_OPS_BY_TARGET = {}
        other = _router_synthetic_program()
        assert (
            _rewrite_neutral_fused_softmax_topk(other, target="codegen2-torch")
            is other
        )
    finally:
        restore()


def test_softmax_topk_skips_wrong_slice_window() -> None:
    restore = _with_stage3_declared()
    try:
        fused = _rewrite_neutral_fused_softmax_topk(
            _router_synthetic_program(wrong_window=True), target="codegen2-torch"
        )
    finally:
        restore()
    assert _softmax_topk_fused_nodes(fused) == []


def test_softmax_topk_skips_when_weights_have_other_consumers() -> None:
    restore = _with_stage3_declared()
    try:
        fused = _rewrite_neutral_fused_softmax_topk(
            _router_synthetic_program(extra_values_consumer=True), target="codegen2-torch"
        )
    finally:
        restore()
    assert _softmax_topk_fused_nodes(fused) == []


def test_softmax_topk_skips_without_normalization() -> None:
    # a topk WITHOUT the renormalizing divide never matches: the fused op
    # always renormalizes, so fusing would change semantics
    restore = _with_stage3_declared()
    try:
        fused = _rewrite_neutral_fused_softmax_topk(
            _router_synthetic_program(no_div=True), target="codegen2-torch"
        )
    finally:
        restore()
    assert _softmax_topk_fused_nodes(fused) == []


def test_softmax_topk_skips_callee_formal_k() -> None:
    restore = _with_stage3_declared()
    try:
        fused = _rewrite_neutral_fused_softmax_topk(
            _router_synthetic_program(formal_k=True), target="codegen2-torch"
        )
    finally:
        restore()
    assert _softmax_topk_fused_nodes(fused) == []


def test_softmax_topk_skips_unexpected_callee_body() -> None:
    restore = _with_stage3_declared()
    try:
        fused = _rewrite_neutral_fused_softmax_topk(
            _router_synthetic_program(break_topk_body=True), target="codegen2-torch"
        )
    finally:
        restore()
    assert _softmax_topk_fused_nodes(fused) == []


@pytest.fixture(scope="module")
def qwen3_stage3_fused_program():
    from server.loading import _compile_graph_program

    restore = _with_stage3_declared()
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
def qwen3_moe_stage3_fused_program():
    from server.loading import _compile_graph_program

    restore = _with_stage3_declared()
    try:
        return _compile_graph_program(
            QWEN3_MOE_AXON,
            checkpoint_dir=None,
            optimize_ast=True,
            optimize_graph=True,
            backend_intrinsics="codegen2-torch:",
        )
    finally:
        restore()


def test_swiglu_survives_the_full_optimizer(qwen3_stage3_fused_program) -> None:
    graph, _config = qwen3_stage3_fused_program
    fused_sites = [
        (module.name, node)
        for module in graph.modules
        for node in module.nodes
        if node.op.name == _FUSED_SWIGLU_OP
    ]
    # layers share one qwen3_block definition: one rewrite covers all callsites
    assert [name for name, _node in fused_sites] == ["qwen3_block"]
    for _name, node in fused_sites:
        assert len(node.outputs) == 1
        assert node.type_expr == node.outputs[0].type_expr
        assert [operand.name for operand in node.inputs] == ["g", "u"]
    block = next(module for module in graph.modules if module.name == "qwen3_block")
    fused = next(node for node in block.nodes if node.op.name == _FUSED_SWIGLU_OP)
    consumers = [
        other.op.name
        for other in block.nodes
        for operand in other.inputs
        if isinstance(operand, GraphValueRef) and operand.name == fused.outputs[0].name
    ]
    # the fused activation feeds the down projection directly
    assert consumers == ["NN.linear"]
    # no silu -> mul pair is left behind in the block
    value_to_op = {
        output.name: node.op.name
        for node in block.nodes
        for output in node.outputs
    }
    for node in block.nodes:
        if node.op.name in {"_mul", "core.binary.*"}:
            for operand in node.inputs:
                if isinstance(operand, GraphValueRef):
                    assert value_to_op.get(operand.name) != "Activations.silu"


def test_qwen3_moe_serving_graph_fuses_router_and_swiglu(
    qwen3_moe_stage3_fused_program,
) -> None:
    graph, _config = qwen3_moe_stage3_fused_program
    modules = {module.name: module for module in graph.modules}
    dense_sites = [
        node for node in modules["dense_ffn"].nodes if node.op.name == _FUSED_SWIGLU_OP
    ]
    sparse_sites = [
        node for node in modules["sparse_ffn"].nodes if node.op.name == _FUSED_SWIGLU_OP
    ]
    router_sites = [
        node
        for node in modules["sparse_ffn"].nodes
        if node.op.name == _FUSED_SOFTMAX_TOPK_OP
    ]
    assert len(dense_sites) == 1 and len(sparse_sites) == 1
    assert len(router_sites) == 1
    for site in (*dense_sites, *sparse_sites):
        assert len(site.inputs) == 2
        assert all(isinstance(operand, GraphValueRef) for operand in site.inputs)
        assert site.inputs[0].type_expr == site.inputs[1].type_expr
    router = router_sites[0]
    # logits feed the fused op; k arrives as the artifact's MK dim global
    assert [operand.name for operand in router.inputs] == ["_v2", "MK"]
    assert [value.name for value in router.outputs] == ["_v4", "_v5"]
    # the renormalizing divide is gone: cast_like reads the fused weights
    cast_like = next(
        node
        for node in modules["sparse_ffn"].nodes
        if node.op.name == "Tensor.cast_like"
    )
    assert [type(operand).__name__ for operand in cast_like.inputs] == [
        "GraphValueRef",
        "GraphValueRef",
    ]
    # no softmax -> topk -> cumsum -> slice chain is left behind
    ops = [node.op.name for node in modules["sparse_ffn"].nodes]
    assert "Tensor.softmax" not in ops
    assert "Tensor.topk" not in ops
    assert "Tensor.cumsum" not in ops
    assert "Tensor.slice" not in ops
    # and the folded divide expression operand is gone with it
    for node in modules["sparse_ffn"].nodes:
        for operand in node.inputs:
            if isinstance(operand, GraphExpr):
                assert operand.op.name != "core.binary./"


def test_swiglu_emitted_decomposition_matches_reference() -> None:
    from synapse.axon import GraphOptimizeConfig, optimize_graph_program
    from synapse.axon.codegen2_torch import emit_model_code_from_graph_ir

    restore = _with_stage3_declared()
    try:
        fused = optimize_graph_program(
            _swiglu_synthetic_program(),
            config=GraphOptimizeConfig(backend_intrinsics="codegen2-torch:__torch_paged_attention"),
        )
    finally:
        restore()
    assert len(_swiglu_fused_nodes(fused)) == 1

    namespace: dict[str, object] = {}
    exec(emit_model_code_from_graph_ir(fused), namespace)
    model_cls = namespace["GeneratedAxonModel"]
    model = model_cls.from_state_dict({})
    gen = torch.Generator().manual_seed(11)
    gate = torch.randn(2, 3, 8, generator=gen, dtype=torch.float16)
    up = torch.randn(2, 3, 8, generator=gen, dtype=torch.float16)
    result = model.forward(g=gate, u=up, u_src=torch.zeros_like(gate))
    # a single-output main forward returns the bare tensor
    assert torch.equal(result, F.silu(gate) * up)
    assert result.dtype == torch.float16


def test_swiglu_interpreter_fused_matches_reference_chain() -> None:
    from synapse.axon import GraphOptimizeConfig, optimize_graph_program
    from synapse.axon.codegen2_torch import Codegen2GraphModel

    restore = _with_stage3_declared()
    try:
        fused = optimize_graph_program(
            _swiglu_synthetic_program(),
            config=GraphOptimizeConfig(backend_intrinsics="codegen2-torch:__torch_paged_attention"),
        )
    finally:
        restore()
    assert len(_swiglu_fused_nodes(fused)) == 1

    gen = torch.Generator().manual_seed(11)
    gate = torch.randn(2, 3, 8, generator=gen, dtype=torch.float16)
    up = torch.randn(2, 3, 8, generator=gen, dtype=torch.float16)
    model = Codegen2GraphModel(graph=fused, state_dict={})
    result = model.forward(g=gate, u=up, u_src=torch.zeros_like(gate))
    assert torch.equal(result, F.silu(gate) * up)


def test_softmax_topk_emitted_decomposition_matches_reference() -> None:
    from synapse.axon import GraphOptimizeConfig, optimize_graph_program
    from synapse.axon.codegen2_torch import emit_model_code_from_graph_ir

    restore = _with_stage3_declared()
    try:
        fused = optimize_graph_program(
            _router_synthetic_program(k_literal=True),
            config=GraphOptimizeConfig(backend_intrinsics="codegen2-torch:__torch_paged_attention"),
        )
    finally:
        restore()
    assert len(_softmax_topk_fused_nodes(fused)) == 1

    namespace: dict[str, object] = {}
    exec(emit_model_code_from_graph_ir(fused), namespace)
    model_cls = namespace["GeneratedAxonModel"]
    model = model_cls.from_state_dict({})
    gen = torch.Generator().manual_seed(13)
    logits = torch.randn(2, 3, 8, generator=gen, dtype=torch.float32)
    x = torch.randn(2, 3, 4, generator=gen, dtype=torch.float16)
    result = model.forward(logits=logits, x=x)

    probs = F.softmax(logits, dim=-1, dtype=torch.float32)
    values, indices = torch.topk(probs, 3, dim=-1, largest=True, sorted=False)
    denom = torch.cumsum(values, dim=-1)[..., 2:3]
    expected_w = (values / denom).to(dtype=x.dtype)
    assert torch.equal(result["out_w"], expected_w)
    assert torch.equal(result["out_i"], indices)
    assert result["out_w"].dtype == torch.float16
    assert result["out_i"].dtype == torch.int64


def test_softmax_topk_interpreter_fused_matches_reference_chain() -> None:
    from synapse.axon import GraphOptimizeConfig, optimize_graph_program
    from synapse.axon.codegen2_torch import Codegen2GraphModel

    restore = _with_stage3_declared()
    try:
        fused = optimize_graph_program(
            _router_synthetic_program(k_literal=True),
            config=GraphOptimizeConfig(backend_intrinsics="codegen2-torch:__torch_paged_attention"),
        )
    finally:
        restore()
    assert len(_softmax_topk_fused_nodes(fused)) == 1

    gen = torch.Generator().manual_seed(13)
    logits = torch.randn(2, 3, 8, generator=gen, dtype=torch.float32)
    x = torch.randn(2, 3, 4, generator=gen, dtype=torch.float16)
    model = Codegen2GraphModel(graph=fused, state_dict={})
    result = model.forward(logits=logits, x=x)

    probs = F.softmax(logits, dim=-1, dtype=torch.float32)
    values, indices = torch.topk(probs, 3, dim=-1, largest=True, sorted=False)
    denom = torch.cumsum(values, dim=-1)[..., 2:3]
    expected_w = (values / denom).to(dtype=x.dtype)
    assert torch.equal(result["out_w"], expected_w)
    assert torch.equal(result["out_i"], indices)


def test_softmax_topk_renormalization_is_order_independent() -> None:
    # the builtin's cumsum[..., k-1:k] denominator is the sum of ALL k
    # selected values regardless of the topk output ordering — pin that
    # property the fused op relies on
    gen = torch.Generator().manual_seed(17)
    values = torch.rand(4, 8, generator=gen)
    for perm in ((0, 1, 2, 3, 4, 5, 6, 7), (7, 3, 5, 1, 6, 0, 2, 4)):
        permuted = values[..., list(perm)]
        assert torch.equal(
            torch.cumsum(permuted, dim=-1)[..., 7:8],
            torch.cumsum(values, dim=-1)[..., 7:8],
        )


# ── cross-block add→norm (stage 4) ────────────────────────────────────────


def _two_output_node(id, op, inputs, output_names, source_module):
    return GraphNode(
        id=id,
        op=GraphOp(op),
        inputs=tuple(inputs),
        attrs={},
        outputs=tuple(GraphValue(name, TENSOR_T, TENSOR_T.dims) for name in output_names),
        source_module=source_module,
        type_expr=TypeTuple((TENSOR_T, TENSOR_T)),
        dims=None,
    )


def _cross_block_program():
    """A minimal layer loop with the post-stage-1 block shape.

    Block: ``NN.rmsnorm`` head on the carried residual, a fused add whose sum
    is the interior residual, an mlp stand-in, a mid-block cache stand-in
    (the tail add closes the body, as in every elaborated transformer block),
    and a tail add whose sum is the carried output. Step: the block call.
    Main: a two-carry ``core.repeat`` over the block step and a final
    ``NN.rmsnorm`` epilogue.
    """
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
    param = GraphModule(
        name="Params.param",
        inputs=(GraphValue("path", TypePath(), None),),
        outputs=(_ref("w"),),
        output_names=("w",),
        nodes=(
            _node("param:0", "_params_param", (GraphValueRef("path", TypePath(), None),), "w", "Params.param"),
        ),
    )
    param_scale = GraphModule(
        name="Params.param_scale",
        inputs=(
            GraphValue("x", TENSOR_T, TENSOR_T.dims),
            GraphValue("scale_path", TypePath(), None),
        ),
        outputs=(_ref("ys"),),
        output_names=("ys",),
        nodes=(
            _node(
                "ps:0",
                "Params.param",
                (GraphValueRef("scale_path", TypePath(), None),),
                "w",
                "Params.param_scale",
            ),
            _node("ps:1", "core.binary.*", (_ref("x"), _ref("w")), "ys", "Params.param_scale"),
        ),
    )
    block = GraphModule(
        name="blk",
        inputs=(
            GraphValue("__scope", TypePath(), None),
            GraphValue("x", TENSOR_T, TENSOR_T.dims),
        ),
        outputs=(_ref("y"), _ref("kv")),
        output_names=("y", "kv"),
        nodes=(
            _node("blk:0", "NN.rmsnorm", (_ref("x"), GraphPath(False, ("w_in",))), "xn", "blk"),
            _node("blk:1", "core.binary.*", (_ref("xn"), _ref("xn")), "a", "blk"),
            _two_output_node(
                "blk:2",
                _FUSED_ADD_RMSNORM_OP,
                (_ref("x"), _ref("a"), GraphPath(False, ("w_post",)), EPS_LITERAL, CAST_LITERAL),
                ("xn2", "x__g1"),
                "blk",
            ),
            _node("blk:3", "core.binary.*", (_ref("xn2"), _ref("xn2")), "m", "blk"),
            _node("blk:4", "core.binary.+", (_ref("m"), _ref("m")), "kv", "blk"),
            _node("blk:5", "core.binary.+", (_ref("x__g1"), _ref("m")), "y", "blk"),
        ),
        return_type_expr=TypeTuple((TENSOR_T, TENSOR_T)),
    )
    step = GraphModule(
        name="blk__loop_layers_step_1",
        inputs=(
            GraphValue("i", TypeInt(), None),
            GraphValue("x", TENSOR_T, TENSOR_T.dims),
            GraphValue("work_kv", TENSOR_T, TENSOR_T.dims),
        ),
        outputs=(_ref("y__g1"), _ref("kv__g1")),
        output_names=("y__g1", "kv__g1"),
        nodes=(
            GraphNode(
                id="step:0",
                op=GraphOp("blk"),
                inputs=(GraphPath(True, ("blk",)), _ref("x")),
                attrs={},
                outputs=(GraphValue("y__g1", TENSOR_T, TENSOR_T.dims), GraphValue("kv__g1", TENSOR_T, TENSOR_T.dims)),
                source_module="blk__loop_layers_step_1",
                type_expr=TypeTuple((TENSOR_T, TENSOR_T)),
                dims=None,
            ),
        ),
        return_type_expr=TypeTuple((TENSOR_T, TENSOR_T)),
    )
    main = GraphModule(
        name="main",
        inputs=(GraphValue("x", TENSOR_T, TENSOR_T.dims),),
        outputs=(_ref("out"),),
        output_names=("out",),
        nodes=(
            GraphNode(
                id="main:0",
                op=GraphOp("core.repeat"),
                inputs=(
                    GraphLiteral(0, TypeInt()),
                    GraphLiteral(2, TypeInt()),
                    GraphLiteral(1, TypeInt()),
                    _ref("x"),
                    _ref("x"),
                ),
                attrs={
                    "callee": GraphLiteral("blk__loop_layers_step_1", TypeString()),
                    "var": GraphLiteral("i", TypeString()),
                    "arg_count": GraphLiteral(3, TypeInt()),
                    "carry_count": GraphLiteral(2, TypeInt()),
                    "carry_0": GraphLiteral("x", TypeString()),
                    "carry_1": GraphLiteral("work_kv", TypeString()),
                    "arg_0": GraphLiteral("iter", TypeString()),
                    "arg_1": GraphLiteral("carry:0", TypeString()),
                    "arg_2": GraphLiteral("carry:1", TypeString()),
                },
                outputs=(
                    GraphValue("x__g1", TENSOR_T, TENSOR_T.dims),
                    GraphValue("kv__g1", TENSOR_T, TENSOR_T.dims),
                ),
                source_module="main",
                type_expr=TypeTuple((TENSOR_T, TENSOR_T)),
                dims=None,
            ),
            _node("main:1", "NN.rmsnorm", (_ref("x__g1"), GraphPath(False, ("w_final",))), "out", "main"),
        ),
        return_type_expr=TENSOR_T,
    )
    return GraphProgram(
        modules=(main, rmsnorm, noscale, param, param_scale, block, step),
        main_module="main",
        pragmas={},
    )


def test_cross_block_rewrites_loop_to_fused_heads() -> None:
    program = _cross_block_program()
    fused = _rewrite_cross_block_fused_add_rmsnorm(program, target="codegen2-torch")
    assert fused is not program

    block = next(module for module in fused.modules if module.name == "blk")
    # head: fused add+norm reading the widened carry pair; tail add gone
    assert block.nodes[0].op.name == _FUSED_ADD_RMSNORM_OP
    assert [operand.name for operand in block.nodes[0].inputs[:2]] == ["x", "m_prev"]
    assert isinstance(block.nodes[0].inputs[2], GraphPath)
    assert [value.name for value in block.nodes[0].outputs] == ["xn", "x__res"]
    # the tail add is dropped; the mid-block cache add survives as the last node
    assert [node.op.name for node in block.nodes[-1:]] == ["core.binary.+"]
    assert all(
        node.op.name != "core.binary.+" or node.outputs[0].name == "kv"
        for node in block.nodes[1:]
    )
    # the interior fused add consumes the head's sum, not the formal
    interior = next(node for node in block.nodes if node.outputs[0].name == "xn2")
    assert interior.inputs[0].name == "x__res"
    # outputs: the unsummed pair plus the untouched second output
    assert [value.name for value in block.outputs] == ["x__g1", "m", "kv"]

    step = next(module for module in fused.modules if module.name == "blk__loop_layers_step_1")
    assert [value.name for value in step.inputs] == ["i", "x", "m_prev", "work_kv"]
    assert [value.name for value in step.outputs] == ["y__g1", "m__g1", "kv__g1"]
    call = step.nodes[0]
    assert [operand.name if isinstance(operand, GraphValueRef) else None for operand in call.inputs] == [
        None,
        "x",
        "m_prev",
    ]
    assert [value.name for value in call.outputs] == ["y__g1", "m__g1", "kv__g1"]

    main = next(module for module in fused.modules if module.name == "main")
    repeat = main.nodes[1]
    assert repeat.op.name == "core.repeat"
    assert repeat.attrs["carry_count"].value == 3
    assert [repeat.attrs[f"carry_{index}"].value for index in range(3)] == ["x", "m_prev", "work_kv"]
    assert [repeat.attrs[f"arg_{position}"].value for position in range(4)] == [
        "iter",
        "carry:0",
        "carry:1",
        "carry:2",
    ]
    assert [getattr(operand, "name", None) for operand in repeat.inputs[3:6]] == ["x", "m0", "x"]
    assert [value.name for value in repeat.outputs] == ["x__g1", "m__g1", "kv__g1"]
    zeros = main.nodes[0]
    assert zeros.op.name == "_zeros"
    assert zeros.inputs[0].name == "x"
    assert zeros.inputs[2].value is None
    epilogue = main.nodes[2]
    assert epilogue.op.name == _FUSED_ADD_RMSNORM_OP
    assert [operand.name for operand in epilogue.inputs[:2]] == ["x__g1", "m__g1"]


def test_cross_block_inert_without_target() -> None:
    program = _cross_block_program()
    assert _rewrite_cross_block_fused_add_rmsnorm(program, target=None) is program


def test_cross_block_emitted_model_matches_unfused_baseline() -> None:
    """The restructured loop computes the same values as the unrewritten one.

    With ``m_prev = 0`` the fused head's ``rmsnorm(x + 0)`` is bit-identical
    to the plain head norm, and the fused epilogue's sum output is dead, so
    the fused and unfused emissions must agree bitwise.

    The pipeline runs with ``inline_safe=False``: real serving blocks stay
    modules because their scope-relative param paths and block-local dim
    formals defeat call inlining, and this hand-built fixture carries
    neither, so disabling the phase keeps it in the block-module shape the
    pass targets. Both sides run the same config.
    """
    from synapse.axon import GraphOptimizeConfig, optimize_graph_program
    from synapse.axon.codegen2_torch import emit_model_code_from_graph_ir

    baseline = optimize_graph_program(
        _cross_block_program(),
        config=GraphOptimizeConfig(backend_intrinsics=None, inline_safe=False),
    )
    fused = optimize_graph_program(
        _cross_block_program(),
        config=GraphOptimizeConfig(backend_intrinsics="codegen2-torch", inline_safe=False),
    )
    # the restructure must have fired in the full pipeline
    block = next(module for module in fused.modules if module.name == "blk")
    assert block.nodes[0].op.name == _FUSED_ADD_RMSNORM_OP

    namespace: dict[str, object] = {}
    exec(emit_model_code_from_graph_ir(baseline), namespace)
    baseline_cls = namespace["GeneratedAxonModel"]
    namespace = {}
    exec(emit_model_code_from_graph_ir(fused), namespace)
    fused_cls = namespace["GeneratedAxonModel"]

    state = {
        "w_in": torch.arange(8, dtype=torch.float32) / 9.0 + 0.25,
        "w_post": torch.arange(8, dtype=torch.float32) / 7.0 + 0.5,
        "w_final": torch.arange(8, dtype=torch.float32) / 11.0 + 0.75,
    }
    baseline_model = baseline_cls.from_state_dict(state)
    fused_model = fused_cls.from_state_dict(state)
    x = torch.randn(2, 3, 8, generator=torch.Generator().manual_seed(7))

    expected = baseline_model.forward(x=x)
    actual = fused_model.forward(x=x)
    assert torch.equal(actual, expected)
