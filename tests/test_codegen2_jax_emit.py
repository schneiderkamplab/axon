"""Regressions for the codegen2-jax emitter's packed-parameter path.

The JAX emitter mirrors the torch emitter's packed-parameter materialization
(state-dict keys matched through path patterns). Two bugs surfaced when the
first real model (qwen3) was emitted through it:

- the emitted preamble imported only ``_jax_materialize_packed_parameters``,
  so generated models raised ``NameError`` on ``_jax_path_pattern_regex`` /
  ``_jax_format_path_pattern`` at load time;
- ``_jax_path_pattern_regex`` used tight single-segment groups for every
  placeholder, so ``{__scope}`` templates — whose values span several
  dot-separated segments (``model.layers.0``) — never matched real keys.

These tests are pure codegen checks: emitting JAX code does not require jax.
"""

from __future__ import annotations

import re

from synapse.axon.ast import (
    TypeBool,
    TypeDim,
    TypeInt,
    TypeNull,
    TypeString,
    TypeTensor,
)
from synapse.axon.codegen2_jax import emit_model_code_from_graph_ir
from synapse.axon.codegen2_jax.core import _jax_path_pattern_regex
from synapse.axon.graph_ir import (
    GraphLiteral,
    GraphModule,
    GraphNode,
    GraphOp,
    GraphOptimizeConfig,
    GraphPath,
    GraphProgram,
    GraphValue,
    GraphValueRef,
    optimize_graph_program,
)


_QWEN3_LIKE_SPEC_OUTPUT = (
    "__packed.linear_pack.block.p1.{__scope}.self_attn.q_proj"
    ".p2.{__scope}.self_attn.k_proj.p3.{__scope}.self_attn.v_proj.weight"
)
_QWEN3_LIKE_KEY = (
    "__packed.linear_pack.block.p1.model.layers.0.self_attn.q_proj"
    ".p2.model.layers.0.self_attn.k_proj.p3.model.layers.0.self_attn.v_proj.weight"
)


def test_jax_path_pattern_regex_scope_placeholders_span_segments() -> None:
    """``__``-prefixed placeholders are scope templates: their values span
    several dot-separated segments and match non-greedily, mirroring the
    torch emitter's ``_path_pattern_regex`` contract. Plain placeholders name
    one path segment and stay tight."""
    regex = _jax_path_pattern_regex(_QWEN3_LIKE_SPEC_OUTPUT)
    match = regex.match(_QWEN3_LIKE_KEY)
    assert match is not None
    assert match.group("__scope") == "model.layers.0"

    # The repeated {__scope} placeholder is a backreference: a key whose
    # second occurrence drifts to another scope must not match.
    drifted = _QWEN3_LIKE_KEY.replace(
        ".p2.model.layers.0.self_attn.k_proj",
        ".p2.model.layers.1.self_attn.k_proj",
    )
    assert regex.match(drifted) is None

    # A plain placeholder stays within one segment: it matches a segment
    # whose entirety is the placeholder value, and never a dotted one.
    tight = _jax_path_pattern_regex("{name}_proj.weight")
    assert tight.match("q_proj.weight").group("name") == "q"  # type: ignore[union-attr]
    assert tight.match("self_attn.q_proj.weight") is None
    assert tight.match("model.layers.0.q_proj.weight") is None


def _tensor_size_program() -> GraphProgram:
    """Minimal emit-able graph (one ``_tensor_size`` node); enough to drive
    the full emitted class preamble, including the packed-parameter
    materialization helpers, which are emitted unconditionally."""
    x_type = TypeTensor("Tensor", ("B", "S"))
    return GraphProgram(
        modules=(
            GraphModule(
                name="main",
                inputs=(GraphValue("x", x_type, dims=x_type.dims),),
                outputs=(GraphValueRef("s", TypeDim()),),
                output_names=("s",),
                nodes=(
                    GraphNode(
                        id="main:1",
                        op=GraphOp("_tensor_size"),
                        inputs=(
                            GraphValueRef("x", x_type, dims=x_type.dims),
                            GraphLiteral(1, TypeInt()),
                        ),
                        attrs={},
                        outputs=(GraphValue("s", TypeDim()),),
                        source_module="main",
                        type_expr=TypeDim(),
                    ),
                ),
            ),
        ),
        main_module="main",
        pragmas={"main": "main"},
    )


def test_jax_emitted_preamble_imports_cover_referenced_helpers() -> None:
    """Every ``_jax_*``/``_common_*`` helper referenced by emitted code must
    be defined in the emitted module or imported in its preamble — otherwise
    the generated model raises ``NameError`` the first time it loads weights
    (the packed-parameter path references matcher helpers)."""
    code = emit_model_code_from_graph_ir(
        optimize_graph_program(
            _tensor_size_program(),
            config=GraphOptimizeConfig(backend_intrinsics="codegen2-jax:__jax_sdpa"),
        ),
    )

    imported: set[str] = set()

    def _bound_names(clause: str) -> list[str]:
        names = []
        for part in clause.split(","):
            part = part.strip()
            if part:
                names.append(part.split(" as ")[-1].strip())
        return names

    for block in re.finditer(r"from (synapse[\w.]+) import \(([^)]*)\)", code, re.S):
        imported.update(_bound_names(block.group(2)))
    for line in re.finditer(r"from (synapse[\w.]+) import ([^\n(]+)", code):
        imported.update(_bound_names(line.group(2)))

    referenced = set(re.findall(r"\b_(?:jax|common)_[a-z_]+\b", code))
    defined = set(re.findall(r"def (_(?:jax|common)_[a-z_]+)\(", code))
    missing = referenced - imported - defined
    assert not missing, f"emitted code references undefined helpers: {sorted(missing)}"

    # The helpers behind the original NameError stay in the preamble.
    assert {"_jax_format_path_pattern", "_jax_path_pattern_regex"} <= imported
