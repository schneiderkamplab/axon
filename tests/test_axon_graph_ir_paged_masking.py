"""Regression tests for the paged-profile masking-window and cache-keep proofs.

The paged profile accepts a masking window or cache-keep window only when it
is *provably* vacuous: same runtime value as the declared capacity (same
global symbol, same config key and default) or plain source literals with
window >= capacity. Genuine bands must keep the loud rejection.
"""
from __future__ import annotations

import pytest

from synapse.axon.ast import TypeInt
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
from synapse.axon.graph_ir import optimize as graph_ir_optimize

DIM = TypeInt()


def _literal(value) -> GraphLiteral:
    return GraphLiteral(value, DIM)


def _ref(name: str) -> GraphValueRef:
    return GraphValueRef(name, DIM)


def _node(
    op_name: str,
    inputs: tuple,
    out_name: str,
    *,
    module_name: str = "main",
    outputs: tuple[GraphValue, ...] | None = None,
) -> GraphNode:
    return GraphNode(
        id=f"{module_name}:{op_name}",
        op=GraphOp(op_name),
        inputs=tuple(inputs),
        attrs={},
        outputs=outputs or (GraphValue(out_name, DIM),),
        source_module=module_name,
        type_expr=DIM,
    )


def _module(
    name: str,
    nodes: tuple[GraphNode, ...],
    *,
    inputs: tuple[GraphValue, ...] = (),
    outputs: tuple = (),
) -> GraphModule:
    return GraphModule(
        name=name,
        inputs=inputs,
        outputs=outputs,
        output_names=tuple(getattr(output, "name", "") for output in outputs),
        nodes=nodes,
        return_type_expr=DIM,
    )


def _global_literal_module(name: str, value) -> GraphModule:
    return _module(name, (), outputs=(_literal(value),))


def _config_dim_module(name: str, key: tuple[str, ...], default) -> GraphModule:
    node = _node(
        "_config_dim",
        (GraphPath(True, key), _literal(default)),
        "v",
        module_name=name,
    )
    return _module(name, (node,), outputs=(_ref("v"),))


def _masking_callees() -> tuple[GraphModule, GraphModule]:
    """Callee modules the scan validates masking calls against.

    The window is read from the callee's ``window`` formal, the mask
    capacity from ``Masking.mask_for_input``'s ``capacity`` formal.
    """
    mask_for_input = _module(
        "Masking.mask_for_input",
        (),
        inputs=(
            GraphValue("x", DIM),
            GraphValue("mask", DIM),
            GraphValue("capacity", DIM),
        ),
        outputs=(_ref("mask"),),
    )
    causal_for_input = _module(
        "Masking.causal_mask_for_input",
        (),
        inputs=(
            GraphValue("q", DIM),
            GraphValue("k", DIM),
            GraphValue("attn_mask", DIM),
            GraphValue("window", DIM),
        ),
        outputs=(_ref("attn_mask"),),
    )
    return mask_for_input, causal_for_input


def _scan(modules: list[GraphModule]):
    modules = [*modules, *_masking_callees()]
    graph = GraphProgram(modules=tuple(modules), main_module="main", pragmas={})
    modules_by_name = {module.name: module for module in modules}
    context = graph_ir_optimize._PagedResolveContext(modules_by_name=modules_by_name)
    return graph_ir_optimize._scan_paged_prefill_masking(graph, modules_by_name, context)


def _resolver(modules) -> graph_ir_optimize._PagedResolveContext:
    modules_by_name = modules if isinstance(modules, dict) else {m.name: m for m in modules}
    return graph_ir_optimize._PagedResolveContext(modules_by_name=modules_by_name)


# --- masking family matcher ---------------------------------------------------


@pytest.mark.parametrize(
    ("op_name", "expected"),
    [
        ("Masking.causal_mask", "causal"),
        ("Masking.causal_mask_keep", "causal"),
        ("Masking.causal_mask_masked", "causal"),
        ("Masking.causal_mask_for_input", "causal"),
        ("Masking.causal_mask_for_input_keep", "causal"),
        ("Masking.causal_mask_for_input_masked", "causal"),
        ("Masking.causal_mask__spec_3", "causal"),
        ("Masking.bidirectional_mask", "prefixlm"),
        ("Masking.bidirectional_mask_for_input_keep", "prefixlm"),
        ("Masking.banded_mask_for_input", None),
        ("Masking.blocksparse_mask", None),
        ("Masking.mask_for_input", None),
        ("Masking.mask_length_for_input", None),
    ],
)
def test_masking_family_matcher_covers_plain_and_for_input_variants(op_name, expected):
    assert graph_ir_optimize._match_masking_builtin_family(op_name) == expected


# --- vacuous-window acceptance ------------------------------------------------


def test_vacuous_full_capacity_window_is_accepted_by_symbol_identity():
    max_positions = _global_literal_module("MAX_POSITIONS", 4096)
    main = _module(
        "main",
        (
            _node(
                "Masking.mask_for_input",
                (_ref("x"), _ref("mask"), _ref("MAX_POSITIONS")),
                "attn_mask",
            ),
            _node(
                "Masking.causal_mask_for_input",
                (_ref("x"), _ref("K"), _ref("attn_mask"), _ref("MAX_POSITIONS")),
                "mask",
            ),
        ),
    )
    mode, error, capacity_root = _scan([max_positions, main])
    assert mode == "causal"
    assert error is None
    assert capacity_root == ("literal", 4096)


def test_vacuous_config_key_window_is_accepted_by_key_and_default_identity():
    window_symbol = _config_dim_module("W1", ("max_position_embeddings",), 131072)
    capacity_symbol = _config_dim_module("W2", ("max_position_embeddings",), 131072)
    main = _module(
        "main",
        (
            _node(
                "Masking.mask_for_input",
                (_ref("x"), _ref("mask"), _ref("W2")),
                "attn_mask",
            ),
            _node(
                "Masking.causal_mask_for_input",
                (_ref("x"), _ref("K"), _ref("attn_mask"), _ref("W1")),
                "mask",
            ),
        ),
    )
    mode, error, capacity_root = _scan([window_symbol, capacity_symbol, main])
    assert mode == "causal"
    assert error is None
    assert capacity_root == (
        "config",
        ("max_position_embeddings",),
        ("default", 131072),
    )


def test_large_literal_window_at_least_capacity_is_accepted():
    capacity = _global_literal_module("CAPACITY", 4096)
    main = _module(
        "main",
        (
            _node(
                "Masking.mask_for_input",
                (_ref("x"), _ref("mask"), _ref("CAPACITY")),
                "attn_mask",
            ),
            _node(
                "Masking.causal_mask_for_input",
                (_ref("x"), _ref("K"), _ref("attn_mask"), _literal(8192)),
                "mask",
            ),
        ),
    )
    mode, error, _ = _scan([capacity, main])
    assert mode == "causal"
    assert error is None


# --- genuine-band rejection ---------------------------------------------------


def test_genuine_band_literal_window_is_rejected_with_values():
    capacity = _global_literal_module("CAPACITY", 4096)
    main = _module(
        "main",
        (
            _node(
                "Masking.mask_for_input",
                (_ref("x"), _ref("mask"), _ref("CAPACITY")),
                "attn_mask",
            ),
            _node(
                "Masking.causal_mask_for_input",
                (_ref("x"), _ref("K"), _ref("attn_mask"), _literal(512)),
                "mask",
            ),
        ),
    )
    _, error, capacity_root = _scan([capacity, main])
    assert capacity_root == ("literal", 4096)
    assert error is not None
    assert "window 512 < mask capacity 4096" in error


def test_unresolvable_window_select_is_rejected_without_claiming_a_band():
    has_sliding = _module(
        "HAS_SLIDING_WINDOW",
        (_node("_config_has", (GraphPath(True, ("sliding_window",)),), "v", module_name="HAS_SLIDING_WINDOW"),),
        outputs=(_ref("v"),),
    )
    window = _module(
        "WINDOW",
        (
            _node(
                "core.select",
                (
                    _ref("HAS_SLIDING_WINDOW"),
                    GraphExpr(
                        op=GraphOp("_config_dim"),
                        inputs=(GraphPath(True, ("sliding_window",)), _literal(4096)),
                        attrs={},
                        type_expr=DIM,
                    ),
                    _ref("MAX_POSITIONS"),
                ),
                "v",
                module_name="WINDOW",
            ),
        ),
        outputs=(_ref("v"),),
    )
    max_positions = _global_literal_module("MAX_POSITIONS", 4096)
    main = _module(
        "main",
        (
            _node(
                "Masking.mask_for_input",
                (_ref("x"), _ref("mask"), _ref("MAX_POSITIONS")),
                "attn_mask",
            ),
            _node(
                "Masking.causal_mask_for_input",
                (_ref("x"), _ref("K"), _ref("attn_mask"), _ref("WINDOW")),
                "mask",
            ),
        ),
    )
    _, error, _ = _scan([has_sliding, window, max_positions, main])
    assert error is not None
    assert "binds a non-null window" in error
    assert "mask capacity" not in error


def test_config_window_with_different_default_is_not_accepted():
    window_symbol = _config_dim_module("W1", ("max_position_embeddings",), 131072)
    capacity_symbol = _config_dim_module("W2", ("max_position_embeddings",), 8192)
    main = _module(
        "main",
        (
            _node(
                "Masking.mask_for_input",
                (_ref("x"), _ref("mask"), _ref("W2")),
                "attn_mask",
            ),
            _node(
                "Masking.causal_mask_for_input",
                (_ref("x"), _ref("K"), _ref("attn_mask"), _ref("W1")),
                "mask",
            ),
        ),
    )
    _, error, _ = _scan([window_symbol, capacity_symbol, main])
    assert error is not None
    assert "binds a non-null window" in error


def test_scan_sees_masking_calls_nested_in_select_expressions():
    capacity = _global_literal_module("CAPACITY", 4096)
    else_node = _node("core.ascribe", (_literal(0),), "zero")
    expr_call = GraphExpr(
        op=GraphOp("Masking.causal_mask_for_input"),
        inputs=(_ref("x"), _ref("K"), _ref("attn_mask"), _literal(512)),
        attrs={},
        type_expr=DIM,
    )
    main = _module(
        "main",
        (
            _node(
                "Masking.mask_for_input",
                (_ref("x"), _ref("mask"), _ref("CAPACITY")),
                "attn_mask",
            ),
            _node(
                "core.select",
                (_literal(True), expr_call, _ref("zero")),
                "mask",
                outputs=(GraphValue("mask", DIM),),
            ),
            else_node,
        ),
    )
    _, error, capacity_root = _scan([capacity, main])
    assert capacity_root == ("literal", 4096)
    assert error is not None
    assert "window 512 < mask capacity 4096" in error


# --- root comparison ----------------------------------------------------------


def test_paged_root_at_least_rules():
    at_least = graph_ir_optimize._paged_root_at_least
    assert at_least(("literal", 8192), ("literal", 4096))
    assert not at_least(("literal", 512), ("literal", 4096))
    assert at_least(("config", ("k",), ("default", 1)), ("config", ("k",), ("default", 1)))
    assert not at_least(("config", ("k",), ("default", 1)), ("config", ("k",), ("default", 2)))
    assert not at_least(("config", ("k",), ("default", 1)), ("literal", 10 ** 9))
    assert not at_least(("symbol", "W"), ("literal", 10 ** 9))


# --- cache-update formal matching ---------------------------------------------


def _formal_module(name: str, formal_names: tuple[str, ...]) -> GraphModule:
    return _module(
        name,
        (),
        inputs=tuple(GraphValue(formal, DIM) for formal in formal_names),
        outputs=(_ref(formal_names[0]),),
    )


def test_cache_update_kv_formals_matched_by_name_including_clones():
    index = graph_ir_optimize._paged_cache_update_formal_index
    modules = {
        module.name: module
        for module in (
            _formal_module("Cache.update", ("past", "k", "v", "key_length")),
            _formal_module("Cache.update_keep", ("past", "k", "v", "keep")),
            _formal_module(
                "Cache.update_keep__cond_else_1",
                ("__arg_past_4", "__arg_k_5", "__arg_v_6", "__arg_keep_7"),
            ),
            _formal_module("Cache.update__spec_2", ("past", "k", "v")),
        )
    }
    assert index(modules["Cache.update"], "k", modules) == 1
    assert index(modules["Cache.update"], "v", modules) == 2
    assert index(modules["Cache.update_keep__cond_else_1"], "k", modules) == 1
    assert index(modules["Cache.update_keep__cond_else_1"], "v", modules) == 2
    assert index(modules["Cache.update__spec_2"], "k", modules) == 1
    assert index(modules["Cache.update__spec_2"], "v", modules) == 2
    assert index(modules["Cache.update_keep__cond_else_1"], "keep", modules) == 3
    assert index(_formal_module("Unrelated", ("a", "b")), "k", modules) is None


# --- cache-keep vacuity --------------------------------------------------------


def _update_keep_node(keep_actual) -> GraphNode:
    return _node(
        "Cache.update_keep",
        (_ref("past"), _ref("k"), _ref("v"), keep_actual),
        "new_kv",
    )


def _keep_callee() -> GraphModule:
    return _formal_module("Cache.update_keep", ("past", "k", "v", "keep"))


def _check_keep(keep_actual, capacity_root, modules):
    context = _resolver(modules)
    main = _module("main", ())
    graph_ir_optimize._require_paged_cache_keep_vacuous(
        _update_keep_node(keep_actual),
        _keep_callee(),
        module=main,
        resolve_context=context,
        capacity_root=capacity_root,
        modules_by_name=modules,
    )


def test_cache_update_keep_with_null_keep_is_accepted():
    modules = {"Cache.update_keep": _keep_callee()}
    _check_keep(_literal(None), ("literal", 4096), modules)


def test_cache_update_keep_with_capacity_identity_keep_is_accepted():
    keep_symbol = _global_literal_module("KEEP_WIN", 4096)
    modules = {"Cache.update_keep": _keep_callee(), "KEEP_WIN": keep_symbol}
    _check_keep(_ref("KEEP_WIN"), ("literal", 4096), modules)


def test_cache_update_keep_with_genuine_keep_is_rejected():
    modules = {"Cache.update_keep": _keep_callee()}
    with pytest.raises(ValueError, match="keep window"):
        _check_keep(_literal(512), ("literal", 4096), modules)


def test_cache_update_keep_with_unprovable_keep_is_rejected():
    modules = {"Cache.update_keep": _keep_callee()}
    with pytest.raises(ValueError, match="keep window"):
        _check_keep(_ref("NOT_DEFINED"), ("literal", 4096), modules)


def test_cache_update_plain_update_never_triggers_keep_check():
    modules = {"Cache.update_keep": _keep_callee()}
    node = _node(
        "Cache.update",
        (_ref("past"), _ref("k"), _ref("v"), _literal(512)),
        "new_kv",
    )
    context = _resolver(modules)
    graph_ir_optimize._require_paged_cache_keep_vacuous(
        node,
        modules["Cache.update_keep"],
        module=_module("main", ()),
        resolve_context=context,
        capacity_root=("literal", 4096),
        modules_by_name=modules,
    )
