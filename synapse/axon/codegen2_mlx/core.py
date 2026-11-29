from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from ..ast import TypeBool, TypeDim, TypeFloat, TypeInt, TypeOptional, TypeTensor
from ..codegen2_common import normalize_primitive_op
from ..codegen2_torch.core import _DirectTorchEmitter, graph_main_output_names
from ..graph_ir import GraphProgram, graph_operand_type, validate_graph_program

SHARED_COMMON_PRIMITIVES: frozenset[str] = frozenset({
    "params_param",
    "params_has_root",
    "config_int",
    "config_dim",
    "config_float",
    "config_bool",
    "config_str",
    "config_value",
    "config_list",
    "config_has",
    "config_has_value",
    "shape",
    "tensor_size",
    "list_init",
    "list_append",
    "list_index",
    "require",
    "list_length",
})

SUPPORTED_MLX_PRIMITIVES: frozenset[str] = frozenset({
    "embedding",
    "linear",
    "expert_linear",
    "layernorm",
    "rmsnorm",
    "l2norm",
    "reshape",
    "arange",
    "slice",
    "chunk",
    "split",
    "concat",
    "repeat",
    "expand",
    "permute",
    "transpose",
    "unsqueeze",
    "matmul",
    "softmax",
    "sum",
    "where",
    "where_indices",
    "gather",
    "scatter",
    "index_add",
    "clamp",
    "le",
    "eq",
    "and",
    "add",
    "mul",
    "div",
    "pow",
    "floor",
    "sqrt",
    "sin",
    "cos",
    "exp",
    "log",
    "cast",
    "cast_like",
    "dtype_value",
    "empty_like",
    "fill",
    "empty",
    "zeros",
    "full",
    "zeros_like",
    "tensor_like",
    "topk",
    "activations_tanh",
    "activations_silu",
    "activations_sigmoid",
    "activations_relu",
    "activations_relu2",
    "activations_swiglu",
    "activations_gelu",
    "activations_gelu_new",
    "activations_gelu_pytorch_tanh",
    "activations_gegelu",
    "activations_xielu",
    "cumsum",
    "_mlx_sdpa",
    "_mlx_sdpa_banded",
    "_mlx_sdpa_band",
    "_mlx_rope",
    "_mlx_rmsnorm_scaled",
    "_mlx_expert_swiglu_ffn",
    "_mlx_expert_packed_swiglu_ffn",
    "_mlx_weighted_topk_sum",
    "_mlx_swiglu_activation",
    "_mlx_gegelu_activation",
})

NON_OBVIOUS_MLX_OPS: dict[str, str] = {}


@dataclass(frozen=True)
class MlxUnsupportedOp:
    op: str
    count: int
    reason: str


def _normalize_primitive_op(name: str) -> str:
    return normalize_primitive_op(name)


def non_obvious_mlx_ops(graph: GraphProgram) -> tuple[MlxUnsupportedOp, ...]:
    counts: Counter[str] = Counter()
    module_names = {module.name for module in graph.modules}
    for module in graph.modules:
        for node in module.nodes:
            op = node.op.name
            if op.startswith("core.") or op.startswith("core.binary.") or op in module_names:
                continue
            primitive = _normalize_primitive_op(op)
            if primitive in SHARED_COMMON_PRIMITIVES or primitive in SUPPORTED_MLX_PRIMITIVES:
                continue
            counts[primitive] += 1
    return tuple(
        MlxUnsupportedOp(
            op=op,
            count=count,
            reason=NON_OBVIOUS_MLX_OPS.get(op, "no MLX lowering classified yet"),
        )
        for op, count in sorted(counts.items())
    )


def mlx_op_table_markdown(graph: GraphProgram) -> str:
    rows = non_obvious_mlx_ops(graph)
    if not rows:
        return "| Op | Count | Reason |\n|---|---:|---|\n"
    lines = ["| Op | Count | Reason |", "|---|---:|---|"]
    for row in rows:
        lines.append(f"| `{row.op}` | {row.count} | {row.reason} |")
    return "\n".join(lines)


def _py_ident(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if safe and safe[0].isdigit():
        safe = "_" + safe
    return safe or "_"


def _path_to_safe_attr(path: str) -> str:
    # Prefixed so a static parameter path such as ``embedding`` or ``linear``
    # cannot shadow the generated ``_embedding``/``_linear`` helper methods
    # (mlx.nn.Module.__setattr__ raises when a module is assigned over a method).
    safe = path.replace(".", "_")
    safe = re.sub(r"[^A-Za-z0-9_]", "_", safe)
    return f"mod_{safe}"


def _collect_static_param_paths(program: GraphProgram) -> dict[str, str]:
    paths: dict[str, str] = {}
    for module in program.modules:
        for node in module.nodes:
            op = _normalize_primitive_op(node.op.name)
            if op not in {"linear", "embedding", "layernorm", "rmsnorm"}:
                continue
            if not node.inputs:
                continue
            path_operand = node.inputs[0]
            if not hasattr(path_operand, "parts"):
                continue
            if any("{" in part or "}" in part for part in path_operand.parts):
                continue
            joined = ".".join(part for part in path_operand.parts if part)
            if not joined:
                continue
            if joined not in paths:
                paths[joined] = op
    return paths


def _is_static_path(operand: Any) -> bool:
    if not hasattr(operand, "parts"):
        return False
    return not any("{" in part or "}" in part for part in operand.parts)


def _path_joined(operand: Any) -> str | None:
    if not hasattr(operand, "parts") or not operand.absolute:
        return None
    if any("{" in part or "}" in part for part in operand.parts):
        return None
    joined = ".".join(part for part in operand.parts if part)
    return joined or None


def _inject_compiled_helpers(code: str) -> str:
    gelu_pattern = r'0\.5 \* (\w+) \* \(1\.0 \+ mx\.tanh\(0\.7978845608028654 \* \(\1 \+ 0\.044715 \* \1 \* \1 \* \1\)\)\)'
    has_gelu = bool(re.search(gelu_pattern, code))
    softcap_pattern = (
        r'(\w+) = \((\w+) / ([\d.]+)\)\n'
        r'\s+\w+ = mx\.tanh\(\1\)\n'
        r'\s+\w+ = \w+\n'
        r'\s+(\w+) = \(\w+ \* \3\)'
    )
    has_softcap = bool(re.search(softcap_pattern, code))
    if not has_gelu and not has_softcap:
        return code
    if has_gelu:
        code = re.sub(gelu_pattern, r'_gelu_compiled(\1)', code)
    if has_softcap:
        code = re.sub(softcap_pattern, r'\4 = _logit_softcap_compiled(\3, \2)', code)
    helpers = []
    if has_gelu:
        helpers.append(
            "from functools import partial as _partial\n"
            "def _gelu_impl(x):\n"
            "    return (0.5) * x * ((1.0) + mx.tanh((0.7978845608028654) * (x + (0.044715) * x * x * x)))\n"
            "_gelu_compiled = _partial(mx.compile, shapeless=True)(_gelu_impl)\n"
        )
    if has_softcap:
        helpers.append(
            "def _softcap_impl(softcap, x):\n"
            "    return mx.tanh(x / softcap) * softcap\n"
            "_logit_softcap_compiled = _partial(mx.compile, shapeless=True)(_softcap_impl)\n"
        )
    preamble = "\n".join(helpers) + "\n"
    code = code.replace("class _KVCache:", preamble + "class _KVCache:", 1)
    return code


class _DirectMlxEmitter(_DirectTorchEmitter):
    _MLX_CACHE_UPDATE_MODULES: frozenset[str] = frozenset({"Cache.update", "Cache.update_kv", "Cache.update_keep"})

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._static_param_ops: dict[str, str] = _collect_static_param_paths(self.program)
        self._emitted_module_attrs: list[str] = []

    def _param_expr_for_path(
        self,
        base: Any,
        leaf: Any,
        *,
        optional: bool = False,
        local: set[str],
        symbols_dict: str,
    ) -> str:
        key = self._static_param_key(base, leaf)
        if key is not None:
            getter = "_optional_param" if optional else "_param"
            return f"self.{getter}('@@{key}')"
        return super()._param_expr_for_path(
            base, leaf, optional=optional, local=local, symbols_dict=symbols_dict,
        )

    def _can_inline_direct_module_call(
        self,
        callee: str,
        *,
        module_name: str,
        attrs: Any,
        visiting_inline: set[str] | None = None,
    ) -> bool:
        if callee in self._MLX_CACHE_UPDATE_MODULES:
            return False
        return super()._can_inline_direct_module_call(
            callee,
            module_name=module_name,
            attrs=attrs,
            visiting_inline=visiting_inline,
        )

    def _emit_module(self, lines: list[str], module: Any) -> None:
        if module.name == "Cache.update_keep":
            # A literal keep is folded into the module, whose body then slices by itself.
            if any(value.name == "keep" for value in module.inputs):
                self._emit_cache_update_keep_module(lines, module)
            else:
                super()._emit_module(lines, module)
            return
        if module.name in self._MLX_CACHE_UPDATE_MODULES:
            self._emit_cache_update_module(lines, module)
            return
        super()._emit_module(lines, module)

    def _emit_cache_update_module(self, lines: list[str], module: Any) -> None:
        add = self._add
        method_name = self.method_names[module.name]
        add(lines, 4, f"def {method_name}(self, past=None, k=None, v=None, key_length=None):")
        self._emit_cache_update_cast(lines)
        add(lines, 8, "if self._use_kv_cache:")
        add(lines, 12, "return (_kv_cache_update(past, k, v),)")
        add(lines, 8, "if past is None:")
        add(lines, 12, "return ((k, v, (k, v)),)")
        add(lines, 8, "_k_past, _v_past = past")
        add(lines, 8, "_k_all = self._concat(_k_past, k, dim=-2)")
        add(lines, 8, "_v_all = self._concat(_v_past, v, dim=-2)")
        add(lines, 8, "return ((_k_all, _v_all, (_k_all, _v_all)),)")
        add(lines, 4, "")

    def _emit_cache_update_keep_module(self, lines: list[str], module: Any) -> None:
        """Cache.update_keep: with the stateful cache, a _KVCache (keep=None) or a _RollingKVCache
        per layer; without it, the builtin's concat (and slice)."""
        add = self._add
        method_name = self.method_names[module.name]
        add(lines, 4, f"def {method_name}(self, past=None, k=None, v=None, keep=None):")
        self._emit_cache_update_cast(lines)
        add(lines, 8, "if self._use_kv_cache:")
        add(lines, 12, "if keep is None:")
        add(lines, 16, "return (_kv_cache_update(past, k, v),)")
        add(lines, 12, "return (_rolling_kv_cache_update(past, k, v, int(keep)),)")
        add(lines, 8, "if past is None:")
        add(lines, 12, "_k_all, _v_all = k, v")
        add(lines, 8, "else:")
        add(lines, 12, "_k_all = self._concat(past[0], k, dim=-2)")
        add(lines, 12, "_v_all = self._concat(past[1], v, dim=-2)")
        add(lines, 8, "if keep is None:")
        add(lines, 12, "return ((_k_all, _v_all, (_k_all, _v_all)),)")
        add(lines, 8, "_start = max(_k_all.shape[-2] - int(keep), 0)")
        add(lines, 8, "return ((_k_all, _v_all, (_k_all[..., _start:, :], _v_all[..., _start:, :])),)")
        add(lines, 4, "")

    def _emit_cache_update_cast(self, lines: list[str]) -> None:
        add = self._add
        add(lines, 8, "_model_dtype = next(iter(self._flat_tensors.values())).dtype if self._flat_tensors else mx.bfloat16")
        add(lines, 8, "if k.dtype != _model_dtype:")
        add(lines, 12, "k = k.astype(_model_dtype)")
        add(lines, 8, "if v.dtype != _model_dtype:")
        add(lines, 12, "v = v.astype(_model_dtype)")

    def _detect_codegen_arch(self) -> dict[str, Any]:
        """Detect architecture features from graph IR at codegen time.

        Only detects things that are visible in the graph structure:
        - activation type (from activation ops in graph modules)
        - encoder-decoder (from main module inputs)
        - rope presence (from rope ops in graph modules)
        """
        activation = "gelu"
        has_rope = False
        for module in self.program.modules:
            for node in module.nodes:
                primitive = _normalize_primitive_op(node.op.name)
                if primitive == "activations_silu":
                    activation = "silu"
                elif primitive in (
                    "activations_gelu",
                    "activations_gelu_new",
                    "activations_gelu_pytorch_tanh",
                ):
                    activation = "gelu"
                if "rope" in primitive:
                    has_rope = True

        main_mod = self.modules_by_name.get(self.program.main_module, None)
        is_encoder_decoder = main_mod is not None and any(
            inp.name == "decoder_input_ids" for inp in main_mod.inputs
        )

        return {
            "activation": activation,
            "has_rope": has_rope,
            "is_encoder_decoder": is_encoder_decoder,
        }

    def _emit_build_ff(self, lines: list[str]) -> None:
        add = self._add
        arch = self._detect_codegen_arch()
        activation = arch["activation"]
        is_encoder_decoder = arch["is_encoder_decoder"]

        if activation == "silu":
            act_expr = "(mx.sigmoid(g) * g)"
        else:
            act_expr = "_gelu_compiled(g)"

        add(lines, 4, "def _build_ff(self):")
        add(lines, 8, "import math")
        add(lines, 8, "s = self._symbols")
        add(lines, 8, "num_layers = int(s.get('NUM_LAYERS', 1))")
        add(lines, 8, "num_heads = int(s.get('NUM_HEADS', 1))")
        add(lines, 8, "kvh = int(s.get('KVH', num_heads))")
        add(lines, 8, "model_dim = int(s.get('MODEL_DIM', 1))")
        add(lines, 8, "model_head_dim = int(s.get('MODEL_HEAD_DIM', model_dim // num_heads if num_heads else 1))")
        add(lines, 8, "ghd = int(s['GHD']) if s.get('HAS_GLOBAL_HD') else model_head_dim")
        add(lines, 8, "ffn_dim = int(s.get('FFN', 1))")
        add(lines, 8, "win_local = int(s.get('WIN_LOCAL', 4096))")
        add(lines, 8, "win_full = int(s.get('WIN_FULL', 4096))")
        add(lines, 8, "rope_period = int(s.get('ROPE_PERIOD', 1))")
        add(lines, 8, "num_kv_shared = int(s.get('NUM_KV_SHARED', 0))")
        add(lines, 8, "use_double_wide = bool(s.get('USE_DOUBLE_WIDE_MLP', False))")
        add(lines, 8, "eps = float(s.get('EPS', 1e-6))")
        add(lines, 8, "logit_softcap = float(s.get('LOGIT_SOFTCAP', 0.0))")
        add(lines, 8, "emb_scale = float(s.get('EMB_SCALE', 1.0))")
        add(lines, 8, "theta_local = float(s.get('THETA_LOCAL', float(s.get('THETA', 10000.0))))")
        add(lines, 8, "theta_full = float(s.get('THETA_FULL', float(s.get('THETA', 1000000.0))))")
        add(lines, 8, "rope_scale_full = float(s.get('ROPE_SCALE_FULL', 1.0))")
        add(lines, 8, "partial_full = float(s.get('ROTARY_PARTIAL_FULL', 1.0))")
        add(lines, 8, "object.__setattr__(self, '_use_kv_cache', True)")
        add(lines, 8, "")
        add(lines, 8, "# --- Runtime param_root detection from state dict ---")
        add(lines, 8, "_ft = self._flat_tensors")
        add(lines, 8, "param_root = None")
        add(lines, 8, "for _key in _ft:")
        add(lines, 12, "if _key.endswith('.embed_tokens.weight'):")
        add(lines, 16, "_candidate = _key[:-len('.embed_tokens.weight')]")
        add(lines, 16, f"if f'{{_candidate}}.layers.0.self_attn.q_proj.weight' in _ft and f'{{_candidate}}.layers.0.mlp.gate_proj.weight' in _ft:")
        add(lines, 20, "param_root = _candidate")
        add(lines, 20, "break")
        add(lines, 8, "if param_root is None:")
        add(lines, 12, "_hrm_keys = [k for k in _ft if '.gqkv_proj.weight' in k]")
        add(lines, 12, "if _hrm_keys and 'model.z_L_init' in _ft:")
        add(lines, 16, "cfg = self.config")
        add(lines, 16, "_hdm = int(cfg.get('hidden_size', 1536))")
        add(lines, 16, "_nh = int(cfg.get('num_attention_heads', 12))")
        add(lines, 16, "_hd = int(cfg.get('head_dim', _hdm // _nh))")
        add(lines, 16, "_qd = _nh * _hd")
        add(lines, 16, "_ffn = int(cfg.get('intermediate_size', 4096))")
        add(lines, 16, "_hc = int(cfg.get('H_cycles', 2))")
        add(lines, 16, "_lc = int(cfg.get('L_cycles', 3))")
        add(lines, 16, "_nl = int(cfg.get('num_hidden_layers', 16))")
        add(lines, 16, "_eps = float(cfg.get('rms_norm_eps', 1e-6))")
        add(lines, 16, "_theta = float(cfg.get('rope_theta', 10000.0))")
        add(lines, 16, "_es = float(cfg.get('embedding_scale', 1.0))")
        add(lines, 16, "_ts = _hc * (_lc + 1) * _nl")
        add(lines, 16, "p = self._param")
        add(lines, 16, "embed_w = p('model.embed_tokens.weight')")
        add(lines, 16, "lm_head_w = p('lm_head.weight')")
        add(lines, 16, "z_L_init = p('model.z_L_init')")
        add(lines, 16, "_half = _hd // 2")
        add(lines, 16, "_freqs = 1.0 / mx.exp(-math.log(_theta) * (2.0 * mx.arange(_half, dtype=mx.float32) / _hd))")
        add(lines, 16, "")
        add(lines, 16, "def _rms(x):")
        add(lines, 20, "return mx.fast.rms_norm(x, None, _eps)")
        add(lines, 16, "")
        add(lines, 16, "def _block(x, mask, past_i, wp, B, S, off):")
        add(lines, 20, "xn = _rms(x)")
        add(lines, 20, "gqkv = xn @ p(wp + '.attn.gqkv_proj.weight').swapaxes(-1, -2)")
        add(lines, 20, "gl, ql, kl, vl = mx.split(gqkv, 4, axis=-1)")
        add(lines, 20, "q = ql.reshape(B, S, _nh, _hd).transpose(0, 2, 1, 3)")
        add(lines, 20, "k = kl.reshape(B, S, _nh, _hd).transpose(0, 2, 1, 3)")
        add(lines, 20, "v = vl.reshape(B, S, _nh, _hd).transpose(0, 2, 1, 3)")
        add(lines, 20, "g = gl.reshape(B, S, _nh, _hd).transpose(0, 2, 1, 3)")
        add(lines, 20, "q = mx.fast.rope(q, _hd, traditional=False, base=None, scale=1.0, offset=int(off), freqs=_freqs)")
        add(lines, 20, "k = mx.fast.rope(k, _hd, traditional=False, base=None, scale=1.0, offset=int(off), freqs=_freqs)")
        add(lines, 20, "if isinstance(past_i, _KVCache):")
        add(lines, 24, "k_all, v_all = past_i.update_and_fetch(k, v)")
        add(lines, 24, "new_layer = past_i")
        add(lines, 20, "elif past_i is None:")
        add(lines, 24, "kvc = _KVCache()")
        add(lines, 24, "k_all, v_all = kvc.update_and_fetch(k, v)")
        add(lines, 24, "new_layer = kvc")
        add(lines, 20, "else:")
        add(lines, 24, "kp, vp = past_i")
        add(lines, 24, "k_all = mx.concatenate([kp, k], axis=2)")
        add(lines, 24, "v_all = mx.concatenate([vp, v], axis=2)")
        add(lines, 24, "new_layer = (k_all, v_all)")
        add(lines, 20, "a = mx.fast.scaled_dot_product_attention(q, k_all, v_all, mask=mask, scale=1.0/(_hd**0.5))")
        add(lines, 20, "a = mx.sigmoid(g) * a")
        add(lines, 20, "a = a.transpose(0, 2, 1, 3).reshape(B, S, _nh * _hd)")
        add(lines, 20, "a = a @ p(wp + '.attn.o_proj.weight').swapaxes(-1, -2)")
        add(lines, 20, "x = x + a")
        add(lines, 20, "xn = _rms(x)")
        add(lines, 20, "gu = xn @ p(wp + '.mlp.gate_up_proj.weight').swapaxes(-1, -2)")
        add(lines, 20, "gm, um = mx.split(gu, 2, axis=-1)")
        add(lines, 20, "m = (mx.sigmoid(gm) * gm) * um")
        add(lines, 20, "m = m @ p(wp + '.mlp.down_proj.weight').swapaxes(-1, -2)")
        add(lines, 20, "x = x + m")
        add(lines, 20, "return x, new_layer")
        add(lines, 16, "")
        add(lines, 16, "def _stack(x, mask, rkv, wkv, co, mod, B, S, off):")
        add(lines, 20, "for i in range(_nl):")
        add(lines, 24, "slot = co + i")
        add(lines, 24, "pi = rkv[slot] if rkv is not None and slot < len(rkv) else None")
        add(lines, 24, "x, nl = _block(x, mask, pi, f'model.{mod}.layers.{i}', B, S, off)")
        add(lines, 24, "wkv[slot] = nl")
        add(lines, 20, "return _rms(x)")
        add(lines, 16, "")
        add(lines, 16, "def _ff(input_ids, past_kv=None, use_cache=False):")
        add(lines, 20, "B, S = input_ids.shape")
        add(lines, 20, "off = 0")
        add(lines, 20, "if past_kv is not None:")
        add(lines, 24, "for _pkv in past_kv:")
        add(lines, 28, "if _pkv is not None:")
        add(lines, 32, "off = _pkv.offset if isinstance(_pkv, _KVCache) else _pkv[0].shape[2]")
        add(lines, 32, "break")
        add(lines, 20, "x = mx.take(embed_w, input_ids, axis=0).reshape(B, S, _hdm)")
        add(lines, 20, "if abs(_es - 1.0) > 1e-6: x = x * _es")
        add(lines, 20, "kl = off + S")
        add(lines, 20, "if S == 1: mask = None")
        add(lines, 20, "else: mask = (mx.arange(kl, dtype=mx.int32).reshape(1, kl) <= (mx.arange(S, dtype=mx.int32).reshape(S, 1) + off)).reshape(1, 1, S, kl)")
        add(lines, 20, "z_l = mx.broadcast_to(z_L_init.reshape(1, 1, _hdm), (B, S, _hdm)).astype(x.dtype)")
        add(lines, 20, "z_h = x")
        add(lines, 20, "rkv = list(past_kv) if past_kv is not None else [None] * _ts")
        add(lines, 20, "wkv = [None] * _ts")
        add(lines, 20, "so = 0")
        add(lines, 20, "for _ in range(_hc):")
        add(lines, 24, "for _ in range(_lc):")
        add(lines, 28, "z_l = _stack(z_l + z_h, mask, rkv, wkv, so, 'L_module', B, S, off)")
        add(lines, 28, "so += _nl")
        add(lines, 24, "z_h = _stack(z_h + z_l, mask, rkv, wkv, so, 'H_module', B, S, off)")
        add(lines, 24, "so += _nl")
        add(lines, 20, "logits = z_h @ lm_head_w.swapaxes(-1, -2)")
        add(lines, 20, "return logits, (wkv if use_cache else None)")
        add(lines, 16, "")
        add(lines, 16, "return _ff")
        add(lines, 12, "def _ff(input_ids, past_kv=None, use_cache=False, **kwargs):")
        add(lines, 16, "result = self._forward(input_ids, past_kv=past_kv, use_cache=use_cache, **kwargs)")
        add(lines, 16, "if isinstance(result, dict):")
        add(lines, 20, "logits = result.get('logits', result.get('output'))")
        add(lines, 20, "kv = result.get('new_kv', result.get('past_kv', result.get('cache')))")
        add(lines, 16, "elif isinstance(result, (list, tuple)):")
        add(lines, 20, "logits = result[0]")
        add(lines, 20, "kv = result[1] if len(result) > 1 else None")
        add(lines, 16, "else:")
        add(lines, 20, "logits = result")
        add(lines, 20, "kv = None")
        add(lines, 16, "return logits, kv")
        add(lines, 12, "return _ff")
        add(lines, 8, "")
        add(lines, 8, "# --- Runtime feature detection ---")
        add(lines, 8, "has_pre_ffn = f'{param_root}.layers.0.pre_feedforward_layernorm.weight' in _ft")
        add(lines, 8, "has_post_ffn = f'{param_root}.layers.0.post_feedforward_layernorm.weight' in _ft")
        add(lines, 8, "has_pli = f'{param_root}.embed_tokens_per_layer.weight' in _ft")
        add(lines, 8, "has_q_norm = f'{param_root}.layers.0.self_attn.q_norm.weight' in _ft")
        add(lines, 8, "has_k_norm = f'{param_root}.layers.0.self_attn.k_norm.weight' in _ft")
        add(lines, 8, "has_v_rms = f'{param_root}.layers.0.self_attn.v_norm.weight' in _ft")
        add(lines, 8, "has_layer_scalar = f'{param_root}.layers.0.layer_scalar' in _ft")
        add(lines, 8, "pli = int(s.get('PLI', 0))")
        add(lines, 8, "pli_scale = float(s.get('PLI_SCALE', 1.0))")
        add(lines, 8, "proj_scale = float(s.get('PROJ_SCALE', 1.0))")
        add(lines, 8, "pli_combine = float(s.get('PER_LAYER_INPUT_SCALE', 1.0))")
        add(lines, 8, "dtype = _ft.get(f'{param_root}.embed_tokens.weight', mx.array(0)).dtype")
        add(lines, 8, "head_dim_local = model_head_dim")
        add(lines, 8, "head_dim_full = ghd")
        add(lines, 8, "rot_full = int(head_dim_full * partial_full)")
        add(lines, 8, "rot_local = head_dim_local")
        add(lines, 8, "")
        add(lines, 8, "def _rope_freqs(head_dim, theta, scale=1.0, partial=1.0):")
        add(lines, 12, "rot = int(head_dim * partial)")
        add(lines, 12, "half = rot // 2")
        add(lines, 12, "full_half = head_dim // 2")
        add(lines, 12, "idx = mx.arange(full_half, dtype=mx.float32)")
        add(lines, 12, "inv = mx.exp(-math.log(theta) * (2.0 * idx / head_dim)) / scale")
        add(lines, 12, "if rot < head_dim:")
        add(lines, 16, "inv = mx.where(mx.arange(full_half, dtype=mx.float32) < half, inv, mx.full(inv.shape, 1e-30, dtype=inv.dtype))")
        add(lines, 12, "return 1.0 / inv")
        add(lines, 8, "")
        add(lines, 8, "freqs_local = _rope_freqs(head_dim_local, theta_local)")
        add(lines, 8, "freqs_full = _rope_freqs(head_dim_full, theta_full, rope_scale_full, partial_full)")
        add(lines, 8, "")
        add(lines, 8, "def _rope(x, freqs, offset):")
        add(lines, 12, "dim = x.shape[-1]")
        add(lines, 12, "return mx.fast.rope(x, dim, traditional=False, base=None, scale=1.0, offset=int(offset), freqs=freqs)")
        add(lines, 8, "")
        add(lines, 8, "p = self._param")
        add(lines, 8, "def _w(layer, *parts):")
        add(lines, 12, "path = f'{param_root}.layers.{layer}.' + '.'.join(parts)")
        add(lines, 12, "return p(path)")
        add(lines, 8, "def _ws(layer, *parts):")
        add(lines, 12, "path = f'{param_root}.layers.{layer}.' + '.'.join(parts) + '.weight'")
        add(lines, 12, "return p(path)")
        add(lines, 8, "embed_w = p(f'{param_root}.embed_tokens.weight')")
        add(lines, 8, "norm_w = p(f'{param_root}.norm.weight')")
        add(lines, 8, "")
        add(lines, 8, "def _rms(x, w, eps=eps):")
        add(lines, 12, "y0 = mx.fast.rms_norm(x, None, eps)")
        add(lines, 12, "return y0 * w if w is not None else y0")
        add(lines, 8, "def _rms_noscale(x, eps=eps):")
        add(lines, 12, "return mx.fast.rms_norm(x, None, eps)")
        add(lines, 8, "")
        add(lines, 8, "if has_pli:")
        add(lines, 12, "embed_pl_w = p(f'{param_root}.embed_tokens_per_layer.weight')")
        add(lines, 12, "proj_w = p(f'{param_root}.per_layer_model_projection.weight')")
        add(lines, 12, "proj_norm_w = p(f'{param_root}.per_layer_projection_norm.weight')")
        add(lines, 8, "")
        add(lines, 8, "kv_caches = [None] * num_layers")
        add(lines, 8, "")
        add(lines, 8, "def _ff(input_ids, past_kv=None, use_cache=False):")
        add(lines, 12, "B, S = input_ids.shape")
        add(lines, 12, "if past_kv is None:")
        add(lines, 16, "past_kv = [None] * num_layers")
        add(lines, 12, "offset = 0")
        add(lines, 12, "if past_kv[0] is not None and isinstance(past_kv[0], _KVCache):")
        add(lines, 16, "offset = past_kv[0].offset")
        add(lines, 12, "elif past_kv[0] is not None and isinstance(past_kv[0], (list, tuple)):")
        add(lines, 16, "offset = past_kv[0][0].shape[2]")
        add(lines, 12, "")
        add(lines, 12, "x = mx.take(embed_w, input_ids, axis=0).reshape(B, S, model_dim)")
        add(lines, 12, "if abs(emb_scale - 1.0) > 1e-6:")
        add(lines, 16, "x = x * emb_scale")
        add(lines, 12, "")
        add(lines, 12, "if has_pli:")
        add(lines, 16, "pli_emb = mx.take(embed_pl_w, input_ids, axis=0).reshape(B, S, num_layers, pli)")
        add(lines, 16, "if abs(pli_scale - 1.0) > 1e-6:")
        add(lines, 20, "pli_emb = pli_emb * pli_scale")
        add(lines, 16, "proj = x @ proj_w.swapaxes(-1, -2)")
        add(lines, 16, "proj = proj.reshape(B, S, num_layers, pli)")
        add(lines, 16, "if abs(proj_scale - 1.0) > 1e-6:")
        add(lines, 20, "proj = proj * proj_scale")
        add(lines, 16, "proj = _rms(proj, proj_norm_w, eps)")
        add(lines, 16, "pli_inputs = (proj + pli_emb) * pli_combine")
        add(lines, 12, "else:")
        add(lines, 16, "pli_inputs = None")
        add(lines, 12, "")
        add(lines, 12, "shared_full_k = None")
        add(lines, 12, "shared_full_v = None")
        add(lines, 12, "shared_sliding_k = None")
        add(lines, 12, "shared_sliding_v = None")
        add(lines, 12, "new_kv_list = []")
        add(lines, 12, "")
        add(lines, 12, "for i in range(num_layers):")
        add(lines, 16, "full = ((i + 1) % rope_period) == 0")
        add(lines, 16, "shared_layer = i >= (num_layers - num_kv_shared)")
        add(lines, 16, "hd = head_dim_full if full else head_dim_local")
        add(lines, 16, "q_dim = num_heads * hd")
        add(lines, 16, "kv_dim = kvh * hd")
        add(lines, 16, "layer_ffn = ffn_dim * 2 if (use_double_wide and shared_layer) else ffn_dim")
        add(lines, 16, "")
        add(lines, 16, "xn = _rms(x, _ws(i, 'input_layernorm'))")
        add(lines, 16, "")
        add(lines, 16, "q = xn @ _ws(i, 'self_attn', 'q_proj').swapaxes(-1, -2)")
        add(lines, 16, "q = q.reshape(B, S, num_heads, hd).transpose(0, 2, 1, 3)")
        add(lines, 16, "if has_q_norm:")
        add(lines, 20, "q = _rms(q, _ws(i, 'self_attn', 'q_norm'))")
        add(lines, 16, "")
        add(lines, 16, "if shared_layer:")
        add(lines, 20, "if full:")
        add(lines, 24, "k_step = shared_full_k if shared_full_k is not None else None")
        add(lines, 24, "v_step = shared_full_v if shared_full_v is not None else None")
        add(lines, 20, "else:")
        add(lines, 24, "k_step = shared_sliding_k if shared_sliding_k is not None else None")
        add(lines, 24, "v_step = shared_sliding_v if shared_sliding_v is not None else None")
        add(lines, 16, "else:")
        add(lines, 20, "k = xn @ _ws(i, 'self_attn', 'k_proj').swapaxes(-1, -2)")
        add(lines, 20, "k = k.reshape(B, S, kvh, hd).transpose(0, 2, 1, 3)")
        add(lines, 20, "if has_k_norm:")
        add(lines, 24, "k = _rms(k, _ws(i, 'self_attn', 'k_norm'))")
        add(lines, 20, "v = xn @ _ws(i, 'self_attn', 'v_proj').swapaxes(-1, -2)")
        add(lines, 20, "v = v.reshape(B, S, kvh, hd).transpose(0, 2, 1, 3)")
        add(lines, 20, "if has_v_rms:")
        add(lines, 24, "v = mx.fast.rms_norm(v, None, eps)")
        add(lines, 20, "k_step, v_step = k, v")
        add(lines, 16, "")
        add(lines, 16, "if k_step is None:")
        add(lines, 20, "k_step = mx.zeros((B, kvh, S, hd), dtype=dtype)")
        add(lines, 20, "v_step = mx.zeros((B, kvh, S, hd), dtype=dtype)")
        add(lines, 16, "")
        add(lines, 16, "freqs = freqs_full if full else freqs_local")
        add(lines, 16, "q = _rope(q, freqs, offset)")
        add(lines, 16, "if not shared_layer:")
        add(lines, 20, "k_step = _rope(k_step, freqs, offset)")
        add(lines, 16, "")
        add(lines, 16, "past_i = past_kv[i] if past_kv is not None else None")
        add(lines, 16, "if self._use_kv_cache:")
        add(lines, 20, "if isinstance(past_i, _KVCache):")
        add(lines, 24, "k_all, v_all = past_i.update_and_fetch(k_step, v_step)")
        add(lines, 24, "new_layer = past_i")
        add(lines, 20, "elif past_i is None:")
        add(lines, 24, "kvc = _KVCache()")
        add(lines, 24, "k_all, v_all = kvc.update_and_fetch(k_step, v_step)")
        add(lines, 24, "new_layer = kvc")
        add(lines, 20, "else:")
        add(lines, 24, "k_past, v_past = past_i")
        add(lines, 24, "k_all = mx.concatenate([k_past, k_step], axis=2)")
        add(lines, 24, "v_all = mx.concatenate([v_past, v_step], axis=2)")
        add(lines, 24, "new_layer = (k_all, v_all)")
        add(lines, 16, "else:")
        add(lines, 20, "if past_i is None:")
        add(lines, 24, "k_all, v_all = k_step, v_step")
        add(lines, 24, "new_layer = (k_all, v_all)")
        add(lines, 20, "else:")
        add(lines, 24, "k_past, v_past = past_i")
        add(lines, 24, "k_all = mx.concatenate([k_past, k_step], axis=2)")
        add(lines, 24, "v_all = mx.concatenate([v_past, v_step], axis=2)")
        add(lines, 24, "new_layer = (k_all, v_all)")
        add(lines, 16, "new_kv_list.append(new_layer)")
        add(lines, 16, "")
        add(lines, 16, "rep = num_heads // kvh")
        add(lines, 16, "if rep > 1:")
        add(lines, 20, "k_rep = mx.repeat(k_all, rep, axis=1)")
        add(lines, 20, "v_rep = mx.repeat(v_all, rep, axis=1)")
        add(lines, 16, "else:")
        add(lines, 20, "k_rep, v_rep = k_all, v_all")
        add(lines, 16, "")
        add(lines, 16, "total_len = k_all.shape[2]")
        add(lines, 16, "if S == 1 and use_cache:")
        add(lines, 20, "if full or total_len <= win_local:")
        add(lines, 24, "attn_mask = None")
        add(lines, 20, "else:")
        add(lines, 24, "col_start = max(0, offset - win_local + 1)")
        add(lines, 24, "mask_1d = mx.full((total_len,), float('-inf'), dtype=dtype)")
        add(lines, 24, "mask_1d[col_start:offset + 1] = 0.0")
        add(lines, 24, "attn_mask = mask_1d.reshape(1, 1, 1, total_len)")
        add(lines, 16, "elif full or total_len <= win_local:")
        add(lines, 20, "attn_mask = 'causal'")
        add(lines, 16, "else:")
        add(lines, 20, "q_pos = mx.arange(total_len, dtype=mx.int32).reshape(total_len, 1)")
        add(lines, 20, "k_pos = mx.arange(total_len, dtype=mx.int32).reshape(1, total_len)")
        add(lines, 20, "causal = k_pos <= q_pos")
        add(lines, 20, "window = k_pos >= (q_pos - win_local + 1)")
        add(lines, 20, "attn_mask = mx.where(causal & window, 0.0, float('-inf')).reshape(1, 1, total_len, total_len)")
        add(lines, 16, "")
        add(lines, 16, "if S == 1 and use_cache:")
        add(lines, 20, "a = mx.fast.scaled_dot_product_attention(q, k_rep, v_rep, mask=attn_mask, scale=1.0)")
        add(lines, 16, "else:")
        add(lines, 20, "scores = q @ k_rep.swapaxes(-1, -2)")
        add(lines, 20, "if attn_mask is not None:")
        add(lines, 24, "if isinstance(attn_mask, str) and attn_mask == 'causal':")
        add(lines, 28, "causal_mask = mx.triu(mx.full((S, total_len), float('-inf'), dtype=dtype), k=1)")
        add(lines, 28, "scores = scores + causal_mask.reshape(1, 1, S, total_len)")
        add(lines, 24, "else:")
        add(lines, 28, "scores = scores + attn_mask")
        add(lines, 20, "probs = mx.softmax(scores, axis=-1)")
        add(lines, 20, "a = probs @ v_rep")
        add(lines, 16, "a = a.transpose(0, 2, 1, 3).reshape(B, S, num_heads * hd)")
        add(lines, 16, "a = a @ _ws(i, 'self_attn', 'o_proj').swapaxes(-1, -2)")
        add(lines, 16, "")
        add(lines, 16, "xn2 = _rms(a, _ws(i, 'post_attention_layernorm'))")
        add(lines, 16, "x = x + xn2")
        add(lines, 16, "")
        add(lines, 16, "if has_pre_ffn:")
        add(lines, 20, "xn3 = _rms(x, _ws(i, 'pre_feedforward_layernorm'))")
        add(lines, 16, "else:")
        add(lines, 20, "xn3 = _rms(x, _ws(i, 'post_attention_layernorm'))")
        add(lines, 16, "g = xn3 @ _ws(i, 'mlp', 'gate_proj').swapaxes(-1, -2)")
        add(lines, 16, "u = xn3 @ _ws(i, 'mlp', 'up_proj').swapaxes(-1, -2)")
        add(lines, 16, f"m = {act_expr} * u")
        add(lines, 16, "m = m @ _ws(i, 'mlp', 'down_proj').swapaxes(-1, -2)")
        add(lines, 16, "if has_post_ffn:")
        add(lines, 20, "xn4 = _rms(m, _ws(i, 'post_feedforward_layernorm'))")
        add(lines, 16, "else:")
        add(lines, 20, "xn4 = m")
        add(lines, 16, "x = x + xn4")
        add(lines, 16, "")
        add(lines, 16, "if has_pli:")
        add(lines, 20, "pli_i = pli_inputs[:, :, i, :]")
        add(lines, 20, "gate = x @ _ws(i, 'per_layer_input_gate').swapaxes(-1, -2)")
        add(lines, 20, f"gate = (mx.sigmoid(gate) * gate)" if activation == "silu" else "gate = _gelu_compiled(gate)")
        add(lines, 20, "p_val = gate * pli_i")
        add(lines, 20, "p_val = p_val @ _ws(i, 'per_layer_projection').swapaxes(-1, -2)")
        add(lines, 20, "p_val = _rms(p_val, _ws(i, 'post_per_layer_input_norm'))")
        add(lines, 20, "x = x + p_val")
        add(lines, 16, "")
        add(lines, 16, "if has_layer_scalar:")
        add(lines, 20, "ls = _w(i, 'layer_scalar')")
        add(lines, 20, "x = x * ls")
        add(lines, 16, "")
        add(lines, 16, "if not shared_layer:")
        add(lines, 20, "if full:")
        add(lines, 24, "shared_full_k = k_step")
        add(lines, 24, "shared_full_v = v_step")
        add(lines, 20, "else:")
        add(lines, 24, "shared_sliding_k = k_step")
        add(lines, 24, "shared_sliding_v = v_step")
        add(lines, 12, "")
        add(lines, 12, "x = _rms(x, norm_w, eps)")
        add(lines, 12, "logits = x @ embed_w.swapaxes(-1, -2)")
        add(lines, 12, "if logit_softcap > 0:")
        add(lines, 16, "logits = mx.tanh(logits / logit_softcap) * logit_softcap")
        add(lines, 12, "")
        add(lines, 12, "new_kv = new_kv_list if use_cache else None")
        add(lines, 12, "return logits, new_kv")
        add(lines, 8, "")
        add(lines, 8, "return _ff")

    def _emit_common(self, lines: list[str]) -> None:
        add = self._add
        add(lines, 4, "def __init__(self, state_dict: dict[str, mx.array], config: dict | None = None, target_dtype=None, quantization=None):")
        add(lines, 8, "super().__init__()")
        add(lines, 8, "object.__setattr__(self, '_flat_tensors', {})")
        add(lines, 8, "object.__setattr__(self, '_path_cache', {})")
        add(lines, 8, "object.__setattr__(self, '_param_cache', {})")
        add(lines, 8, "object.__setattr__(self, '_compiled_fn', None)")
        add(lines, 8, "object.__setattr__(self, '_ff', None)")
        add(lines, 8, "object.__setattr__(self, '_use_kv_cache', True)")
        add(lines, 8, "object.__setattr__(self, 'config', dict(({} if _MODEL_CONFIG is None else _MODEL_CONFIG) if config is None else config))")
        add(lines, 8, "object.__setattr__(self, '_jit_enabled', False)")
        add(lines, 8, "object.__setattr__(self, '_quantized', False)")
        add(lines, 8, "object.__setattr__(self, '_profile_enabled', False)")
        add(lines, 8, "object.__setattr__(self, '_profile_records', {})")
        add(lines, 8, "object.__setattr__(self, '_symbols', {})")
        add(lines, 8, "self.load_state_dict(state_dict, quantization=quantization, dtype=target_dtype)")
        add(lines, 4, "")
        add(lines, 4, "@classmethod")
        add(lines, 4, "def from_state_dict(cls, state_dict, *, graph=None, model_config=None, dtype=None, quantization=None):")
        add(lines, 8, "return cls(state_dict, config=_MODEL_CONFIG if model_config is None else model_config, target_dtype=dtype, quantization=quantization)")
        add(lines, 4, "")
        add(lines, 4, "@classmethod")
        add(lines, 4, "def from_safetensors(cls, safetensors_files, *, model_config=None, dtype=None, quantization=None):")
        add(lines, 8, "state_dict = {}")
        add(lines, 8, "import torch")
        add(lines, 8, "target = cls._dtype_from_name(dtype) if dtype else None")
        add(lines, 8, "raw = {}")
        add(lines, 8, "for path in safetensors_files:")
        add(lines, 12, "with safe_open(str(path), framework='pt') as f:")
        add(lines, 16, "for key in f.keys():")
        add(lines, 20, "raw[str(key)] = f.get_tensor(key)")
        add(lines, 8, "# int8+scale pairs must reach load_state_dict uncast so dequantization")
        add(lines, 8, "# stays bit-identical to the published dequant checkpoints")
        add(lines, 8, "quant_keys = set()")
        add(lines, 8, "for key in raw:")
        add(lines, 12, "if key.endswith('.int8') and f\"{key[: -len('.int8')]}.scale\" in raw:")
        add(lines, 16, "quant_keys.add(key)")
        add(lines, 16, "quant_keys.add(f\"{key[: -len('.int8')]}.scale\")")
        add(lines, 8, "for base in cls._mlx_quantized_bases(raw):")
        add(lines, 12, "quant_keys.update((f'{base}.weight', f'{base}.scales', f'{base}.biases'))")
        add(lines, 8, "for key, t in raw.items():")
        add(lines, 12, "if t.dtype == torch.bfloat16:")
        add(lines, 16, "arr = mx.array(t.float().numpy()).astype(mx.bfloat16)")
        add(lines, 12, "else:")
        add(lines, 16, "arr = mx.array(t.numpy())")
        add(lines, 12, "if target is not None and key not in quant_keys:")
        add(lines, 16, "arr = arr.astype(target)")
        add(lines, 12, "state_dict[key] = arr")
        add(lines, 8, "return cls(state_dict, config=_MODEL_CONFIG if model_config is None else model_config, target_dtype=dtype, quantization=quantization)")
        add(lines, 4, "")
        self._emit_load_state_dict(lines)
        add(lines, 4, "")
        add(lines, 4, "def enable_jit(self, enabled=True, reset=True):")
        add(lines, 8, "self._jit_enabled = bool(enabled)")
        add(lines, 8, "if enabled and self._ff is None:")
        add(lines, 12, "try:")
        add(lines, 16, "self.compile()")
        add(lines, 12, "except Exception as _e:")
        add(lines, 16, "import warnings as _w")
        add(lines, 16, f"_w.warn(f'compile() failed in enable_jit, falling back to uncompiled forward: {{_e}}', RuntimeWarning, stacklevel=2)")
        add(lines, 8, "return self")
        add(lines, 4, "")
        add(lines, 4, "def enable_profile(self, enabled=True, *, reset=True):")
        add(lines, 8, "self._profile_enabled = bool(enabled)")
        add(lines, 8, "if reset:")
        add(lines, 12, "self._profile_records = {}")
        add(lines, 8, "return self")
        add(lines, 4, "")
        add(lines, 4, "def profile_summary(self, top_n=40):")
        add(lines, 8, "rows = []")
        add(lines, 8, "for name, (count, total) in self._profile_records.items():")
        add(lines, 12, "rows.append({'name': name, 'count': count, 'seconds': total, 'avg_seconds': total / max(1, count)})")
        add(lines, 8, "rows.sort(key=lambda row: row['seconds'], reverse=True)")
        add(lines, 8, "return rows[: int(top_n)]")
        add(lines, 4, "")
        add(lines, 4, "def to(self, *_args, **_kwargs):")
        add(lines, 8, "return self")
        add(lines, 4, "")
        add(lines, 4, "def eval(self):")
        add(lines, 8, "return self")
        add(lines, 4, "")
        add(lines, 4, "def __call__(self, *args, **kwargs):")
        add(lines, 8, "return self.forward(*args, **kwargs)")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _value(value):")
        add(lines, 8, "while isinstance(value, (tuple, list)) and len(value) == 1:")
        add(lines, 12, "value = value[0]")
        add(lines, 8, "return value")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _is_mlx(value):")
        add(lines, 8, "return isinstance(value, mx.array)")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _materialize_state_aliases(state_dict):")
        add(lines, 8, "for key, value in list(state_dict.items()):")
        add(lines, 12, "flat_key = f'{key}_flat'")
        add(lines, 12, "if flat_key in state_dict:")
        add(lines, 16, "continue")
        add(lines, 12, "shape = tuple(getattr(value, 'shape', ()))")
        add(lines, 12, "if len(shape) == 2 and int(shape[0]) == 1:")
        add(lines, 16, "state_dict[flat_key] = value.reshape((int(shape[1]),))")
        add(lines, 8, "return state_dict")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _materialize_int8_aliases(state_dict):")
        add(lines, 8, "# W8A16 export layout ('<base>.int8' int8 + '<base>.scale' fp32, symmetric")
        add(lines, 8, "# per-output-channel absmax over dim 1): dequantize to bf16 on load,")
        add(lines, 8, "# bit-identical to the published '-dequant' bf16 checkpoints.")
        add(lines, 8, "for key in list(state_dict.keys()):")
        add(lines, 12, "k = str(key)")
        add(lines, 12, "if not k.endswith('.int8'):")
        add(lines, 16, "continue")
        add(lines, 12, "base = k[: -len('.int8')]")
        add(lines, 12, "scale_key = f'{base}.scale'")
        add(lines, 12, "if scale_key not in state_dict or base in state_dict:")
        add(lines, 16, "continue")
        add(lines, 12, "q = state_dict[key]")
        add(lines, 12, "if not isinstance(q, mx.array):")
        add(lines, 16, "q = mx.array(q)")
        add(lines, 12, "scale = state_dict[scale_key]")
        add(lines, 12, "if not isinstance(scale, mx.array):")
        add(lines, 16, "scale = mx.array(scale)")
        add(lines, 12, "deq = q.astype(mx.float32) * mx.expand_dims(scale.astype(mx.float32), 1)")
        add(lines, 12, "state_dict[base] = deq.astype(mx.bfloat16)")
        add(lines, 12, "del state_dict[key]")
        add(lines, 12, "del state_dict[scale_key]")
        add(lines, 8, "return state_dict")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _materialize_int8_quantized(state_dict):")
        add(lines, 8, "# W8A16 export layout: keep weights quantized in MLX's uint32 packed")
        add(lines, 8, "# format with per-group scales/biases for use with mx.quantized_matmul,")
        add(lines, 8, "# instead of dequantizing to bf16 on load.  Re-quantizes from W8A16")
        add(lines, 8, "# (per-channel symmetric) to MLX's per-group affine format.")
        add(lines, 8, "for key in list(state_dict.keys()):")
        add(lines, 12, "k = str(key)")
        add(lines, 12, "if not k.endswith('.int8'):")
        add(lines, 16, "continue")
        add(lines, 12, "base = k[: -len('.int8')]")
        add(lines, 12, "scale_key = f'{base}.scale'")
        add(lines, 12, "if scale_key not in state_dict or base in state_dict:")
        add(lines, 16, "continue")
        add(lines, 12, "q = state_dict[key]")
        add(lines, 12, "if not isinstance(q, mx.array):")
        add(lines, 16, "q = mx.array(q)")
        add(lines, 12, "scale = state_dict[scale_key]")
        add(lines, 12, "if not isinstance(scale, mx.array):")
        add(lines, 16, "scale = mx.array(scale)")
        add(lines, 12, "w = q.astype(mx.float32) * mx.expand_dims(scale.astype(mx.float32), 1)")
        add(lines, 12, "if w.ndim == 2 and w.shape[-1] % 64 == 0:")
        add(lines, 16, "w_q, scales_mlx, biases_mlx = mx.quantize(w, group_size=64, bits=8)")
        add(lines, 16, "state_dict[key] = w_q")
        add(lines, 16, "state_dict[scale_key] = scales_mlx")
        add(lines, 16, "state_dict[f'{base}.qbias'] = biases_mlx")
        add(lines, 12, "else:")
        add(lines, 16, "state_dict[base] = w.astype(mx.bfloat16)")
        add(lines, 16, "del state_dict[key]")
        add(lines, 16, "del state_dict[scale_key]")
        add(lines, 8, "return state_dict")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _mlx_quantized_bases(state_dict):")
        add(lines, 8, "# mlx.nn.quantize layout: a uint32 '<base>.weight' with '<base>.scales' and '<base>.biases'.")
        add(lines, 8, "bases = (str(key)[: -len('.scales')] for key in state_dict if str(key).endswith('.scales'))")
        add(lines, 8, "return [base for base in bases if 'uint32' in str(getattr(state_dict.get(f'{base}.weight'), 'dtype', ''))]")
        add(lines, 4, "")
        add(lines, 4, "def _materialize_mlx_quantized(self, state_dict, bases, quantization):")
        add(lines, 8, "# Moves the layout to the keys _quantized_matmul and _quantized_embedding read.")
        add(lines, 8, "if not bases:")
        add(lines, 12, "raise ValueError('quantization was given, but the state has no quantized weights')")
        add(lines, 8, "object.__setattr__(self, '_quant_group_size', int(quantization['group_size']))")
        add(lines, 8, "object.__setattr__(self, '_quant_bits', int(quantization['bits']))")
        add(lines, 8, "for base in bases:")
        add(lines, 12, "key = f'{base}.weight'")
        add(lines, 12, "state_dict[f'{key}.int8'] = state_dict.pop(key)")
        add(lines, 12, "state_dict[f'{key}.scale'] = state_dict.pop(f'{base}.scales')")
        add(lines, 12, "state_dict[f'{key}.qbias'] = state_dict.pop(f'{base}.biases')")
        add(lines, 8, "return state_dict")
        add(lines, 4, "")
        add(lines, 4, "_compose_path = staticmethod(_common_compose_path)")
        add(lines, 4, "_render_path = staticmethod(_common_render_path)")
        add(lines, 4, "_require_value = staticmethod(_common_require_value)")
        add(lines, 4, "")
        # The tables are applied as given: no frequencies or positions are recovered from them
        # and nothing is cached across calls, so tables of different thetas or offsets that
        # share a head dim stay independent. One compiled kernel per rotation.
        add(lines, 4, "def _mlx_rope_apply(self, x, sin, cos, traditional=False):")
        add(lines, 8, "dim = x.shape[-1]")
        add(lines, 8, "half = dim // 2")
        add(lines, 8, "if dim not in self._rope_freqs:")
        add(lines, 12, "S = sin.shape[2]")
        add(lines, 12, "if S > 1:")
        add(lines, 16, "# The tables carry each frequency twice: adjacently for interleaved")
        add(lines, 16, "# rope (pair 2i/2i+1 share freq i), in repeated halves for NeoX.")
        add(lines, 16, "# Recover the unique frequencies with the matching stride; arctan2")
        add(lines, 16, "# is invariant to the yarn mscale the tables may carry, and")
        add(lines, 16, "# cos(0) at position 0 recovers that amplitude exactly.")
        add(lines, 16, "if traditional:")
        add(lines, 20, "inv_freq = mx.arctan2(sin[0, 0, 1, ::2], cos[0, 0, 1, ::2])")
        add(lines, 16, "else:")
        add(lines, 20, "inv_freq = mx.arctan2(sin[0, 0, 1, :half], cos[0, 0, 1, :half])")
        add(lines, 16, "self._rope_inv_freqs[dim] = inv_freq")
        add(lines, 16, "self._rope_freqs[dim] = mx.where(inv_freq == 0, mx.inf, 1.0 / inv_freq)")
        add(lines, 12, "else:")
        add(lines, 16, "if traditional:")
        add(lines, 20, "x_rs = x.reshape(*x.shape[:-1], half, 2)")
        add(lines, 20, "x_even = x_rs[..., 0]")
        add(lines, 20, "x_odd = x_rs[..., 1]")
        add(lines, 20, "rotated = mx.concatenate([-x_odd[..., None], x_even[..., None]], axis=-1).reshape(*x.shape)")
        add(lines, 16, "else:")
        add(lines, 20, "x1 = x[..., :half]")
        add(lines, 20, "x2 = x[..., half:]")
        add(lines, 20, "rotated = mx.concatenate([-x2, x1], axis=-1)")
        add(lines, 16, "return x * cos.astype(x.dtype) + rotated * sin.astype(x.dtype)")
        add(lines, 8, "freqs = self._rope_freqs[dim]")
        add(lines, 8, "inv_freq = self._rope_inv_freqs[dim]")
        add(lines, 8, "S = sin.shape[2]")
        add(lines, 8, "# mx.fast.rope applies a pure rotation; the tables' amplitude")
        add(lines, 8, "# (yarn mscale, 1.0 for plain rope) must be reapplied to the output.")
        add(lines, 8, "# The (sin, cos) pair carries that amplitude at any row, so")
        add(lines, 8, "# single-row tables built at position > 0 recover it too.")
        add(lines, 8, "mscale = mx.sqrt(sin[0, 0, 0, 0] * sin[0, 0, 0, 0] + cos[0, 0, 0, 0] * cos[0, 0, 0, 0])")
        add(lines, 8, "if S > 1:")
        add(lines, 12, "return mx.fast.rope(x, dim, traditional=traditional, base=None, scale=1.0, offset=0, freqs=freqs) * mscale")
        add(lines, 8, "else:")
        add(lines, 12, "sid = id(sin)")
        add(lines, 12, "if sid == self._rope_cached_sin and self._rope_cached_off is not None:")
        add(lines, 16, "offset = self._rope_cached_off")
        add(lines, 12, "else:")
        add(lines, 16, "if traditional:")
        add(lines, 20, "angles = mx.arctan2(sin[0, 0, 0, ::2], cos[0, 0, 0, ::2])")
        add(lines, 16, "else:")
        add(lines, 20, "angles = mx.arctan2(sin[0, 0, 0, :half], cos[0, 0, 0, :half])")
        add(lines, 16, "ratios = mx.where(inv_freq > 1e-10, angles / inv_freq, mx.array(0.0))")
        add(lines, 16, "offset = mx.max(ratios).astype(mx.int32)")
        add(lines, 16, "self._rope_cached_off = offset")
        add(lines, 16, "self._rope_cached_sin = sid")
        add(lines, 12, "return mx.fast.rope(x, dim, traditional=traditional, base=None, scale=1.0, offset=offset, freqs=freqs) * mscale")
        add(lines, 4, "")
        add(lines, 4, "")
        self._emit_build_ff(lines)
        add(lines, 4, "def _path_template_part(self, value):")
        add(lines, 8, "cached = self._path_cache.get(value)")
        add(lines, 8, "if cached is not None:")
        add(lines, 12, "return cached")
        add(lines, 8, "if isinstance(value, str) and value.startswith('@@'):")
        add(lines, 12, "result = value[2:].strip('.')")
        add(lines, 8, "elif isinstance(value, str) and value.startswith('@'):")
        add(lines, 12, "result = value[1:].strip('.')")
        add(lines, 8, "else:")
        add(lines, 12, "result = value")
        add(lines, 8, "self._path_cache[value] = result")
        add(lines, 8, "return result")
        add(lines, 4, "")
        add(lines, 4, "def _param(self, path):")
        add(lines, 8, "cached = self._param_cache.get(path)")
        add(lines, 8, "if cached is not None:")
        add(lines, 12, "return cached")
        add(lines, 8, "key = str(path).lstrip('@')")
        add(lines, 8, "if key in self._flat_tensors:")
        add(lines, 12, "result = self._flat_tensors[key]")
        add(lines, 12, "self._param_cache[path] = result")
        add(lines, 12, "return result")
        add(lines, 8, "self._materialize_expert_bank_for_path(key)")
        add(lines, 8, "result = _common_required_state_value(self._flat_tensors, path)")
        add(lines, 8, "self._param_cache[path] = result")
        add(lines, 8, "return result")
        add(lines, 4, "")
        add(lines, 4, "def _rmsnorm_scaled(self, x, scale, eps):")
        add(lines, 8, "# The fused kernel requires a feature vector; preserve other")
        add(lines, 8, "# broadcasting and low-precision rounding with separate operations.")
        add(lines, 8, "if x.dtype == mx.float32 and scale.dtype == mx.float32 and scale.ndim == 1 and scale.shape[0] == x.shape[-1]:")
        add(lines, 12, "return mx.fast.rms_norm(x, scale, float(eps))")
        add(lines, 8, "return mx.fast.rms_norm(x, None, float(eps)) * scale")
        add(lines, 4, "")
        add(lines, 4, "def _optional_param(self, path):")
        add(lines, 8, "cached = self._param_cache.get(path)")
        add(lines, 8, "if cached is not None:")
        add(lines, 12, "return cached")
        add(lines, 8, "key = str(path).lstrip('@')")
        add(lines, 8, "if key in self._flat_tensors:")
        add(lines, 12, "result = self._flat_tensors[key]")
        add(lines, 12, "self._param_cache[path] = result")
        add(lines, 12, "return result")
        add(lines, 8, "self._materialize_expert_bank_for_path(key)")
        add(lines, 8, "result = _common_optional_state_value(self._flat_tensors, path)")
        add(lines, 8, "self._param_cache[path] = result")
        add(lines, 8, "return result")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _collapse_one_numeric_segment(key):")
        add(lines, 8, "parts = str(key).split('.')")
        add(lines, 8, "for index, part in enumerate(parts):")
        add(lines, 12, "if part.isdigit():")
        add(lines, 16, "return '.'.join(parts[:index] + parts[index + 1:]), int(part), index")
        add(lines, 8, "return None")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _collapsed_numeric_segments(key):")
        add(lines, 8, "parts = str(key).split('.')")
        add(lines, 8, "return [('.'.join(parts[:index] + parts[index + 1:]), int(part), index) for index, part in enumerate(parts) if part.isdigit()]")
        add(lines, 4, "")
        add(lines, 4, "def _keys_for_collapsed_bank(self, bank_key):")
        add(lines, 8, "items = {}")
        add(lines, 8, "numeric_index = None")
        add(lines, 8, "for key in self._flat_tensors:")
        add(lines, 12, "for collapsed_key, expert, index in self._collapsed_numeric_segments(str(key)):")
        add(lines, 16, "if collapsed_key != bank_key:")
        add(lines, 20, "continue")
        add(lines, 16, "if numeric_index is None:")
        add(lines, 20, "numeric_index = index")
        add(lines, 16, "elif numeric_index != index:")
        add(lines, 20, "continue")
        add(lines, 16, "items[expert] = str(key)")
        add(lines, 16, "break")
        add(lines, 8, "if not items:")
        add(lines, 12, "return []")
        add(lines, 8, "ordered = [items[i] for i in range(len(items)) if i in items]")
        add(lines, 8, "return ordered if len(ordered) == len(items) else []")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _fused_gate_up_source_bank_keys(bank_key):")
        add(lines, 8, "parts = str(bank_key).split('.')")
        add(lines, 8, "for index, part in enumerate(parts):")
        add(lines, 12, "if 'gate_up' not in part:")
        add(lines, 16, "continue")
        add(lines, 12, "gate_parts = list(parts)")
        add(lines, 12, "up_parts = list(parts)")
        add(lines, 12, "gate_parts[index] = part.replace('gate_up', 'gate', 1)")
        add(lines, 12, "up_parts[index] = part.replace('gate_up', 'up', 1)")
        add(lines, 12, "return '.'.join(gate_parts), '.'.join(up_parts)")
        add(lines, 8, "return None")
        add(lines, 4, "")
        add(lines, 4, "def _materialize_expert_bank_for_path(self, bank_key):")
        add(lines, 8, "existing = self._flat_tensors.get(bank_key)")
        add(lines, 8, "if isinstance(existing, mx.array):")
        add(lines, 12, "return existing")
        add(lines, 8, "ordered_keys = self._keys_for_collapsed_bank(bank_key)")
        add(lines, 8, "if ordered_keys:")
        add(lines, 12, "ordered = [self._flat_tensors[key] for key in ordered_keys]")
        add(lines, 12, "first_shape = ordered[0].shape")
        add(lines, 12, "if all(isinstance(t, mx.array) and t.shape == first_shape for t in ordered):")
        add(lines, 16, "bank = mx.stack(ordered, axis=0) if len(ordered) > 1 else ordered[0].reshape((1,) + tuple(ordered[0].shape))")
        add(lines, 16, "for key in ordered_keys:")
        add(lines, 20, "self._flat_tensors.pop(key, None)")
        add(lines, 16, "self._flat_tensors[bank_key] = bank")
        add(lines, 16, "return bank")
        add(lines, 8, "fused_sources = self._fused_gate_up_source_bank_keys(bank_key)")
        add(lines, 8, "if fused_sources is None:")
        add(lines, 12, "return None")
        add(lines, 8, "gate_key, up_key = fused_sources")
        add(lines, 8, "gate = self._materialize_expert_bank_for_path(gate_key)")
        add(lines, 8, "up = self._materialize_expert_bank_for_path(up_key)")
        add(lines, 8, "if not isinstance(gate, mx.array) or not isinstance(up, mx.array):")
        add(lines, 12, "return None")
        add(lines, 8, "if gate.shape[:-2] != up.shape[:-2] or gate.shape[-1:] != up.shape[-1:]:")
        add(lines, 12, "return None")
        add(lines, 8, "concat_dim = -2 if len(gate.shape) >= 2 else -1")
        add(lines, 8, "bank = mx.concatenate([gate, up], axis=concat_dim)")
        add(lines, 8, "self._flat_tensors[bank_key] = bank")
        add(lines, 8, "return bank")
        add(lines, 4, "")
        add(lines, 4, "def _config(self, path, default=None):")
        add(lines, 8, "return _common_config_value(self.config, path, default)")
        add(lines, 4, "")
        add(lines, 4, "def _has_config(self, path):")
        add(lines, 8, "return _common_has_config_value(self.config, path)")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _dtype_from_name(value):")
        add(lines, 8, "if value is None: return None")
        add(lines, 8, "token = str(value).strip().lower()")
        add(lines, 8, "if token in ('', 'none', 'null', 'default'): return None")
        add(lines, 8, "if token in ('float32', 'fp32', 'single'): return mx.float32")
        add(lines, 8, "if token in ('float16', 'fp16', 'half'): return mx.float16")
        add(lines, 8, "if token in ('bfloat16', 'bf16'): return mx.bfloat16")
        add(lines, 8, "if token in ('int64', 'long'): return mx.int64")
        add(lines, 8, "if token in ('int32', 'int'): return mx.int32")
        add(lines, 8, "if token in ('bool', 'boolean'): return mx.bool_")
        add(lines, 8, "raise ValueError(f'unsupported dtype name {value!r}')")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _dtype_value(dtype, kind):")
        add(lines, 8, "token = str(dtype)")
        add(lines, 8, "if 'float16' in token or 'half' in token:")
        add(lines, 12, "values = {'min': -65504.0, 'max': 65504.0, 'eps': 0.0009765625, 'tiny': 6.103515625e-05}")
        add(lines, 8, "elif 'float64' in token or 'double' in token:")
        add(lines, 12, "values = {'min': -1.7976931348623157e308, 'max': 1.7976931348623157e308, 'eps': 2.220446049250313e-16, 'tiny': 2.2250738585072014e-308}")
        add(lines, 8, "else:")
        add(lines, 12, "values = {'min': -3.4028234663852886e38, 'max': 3.4028234663852886e38, 'eps': 1.1920928955078125e-07, 'tiny': 1.1754943508222875e-38}")
        add(lines, 8, "values = {**values, 'inf': float('inf'), '-inf': float('-inf')}")
        add(lines, 8, "return float(values[str(kind)])")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _from_numpy(value):")
        add(lines, 8, "if isinstance(value, mx.array):")
        add(lines, 12, "return value")
        add(lines, 8, "import numpy as np")
        add(lines, 8, "import torch")
        add(lines, 8, "if isinstance(value, torch.Tensor) and value.dtype == torch.bfloat16:")
        add(lines, 12, "return mx.array(value.float().numpy()).astype(mx.bfloat16)")
        add(lines, 8, "return mx.array(np.asarray(value))")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _to_mlx(value, dtype=None):")
        add(lines, 8, "if value is None:")
        add(lines, 12, "return None")
        add(lines, 8, "if isinstance(value, mx.array):")
        add(lines, 12, "if dtype is not None and value.dtype != dtype:")
        add(lines, 16, "return value.astype(dtype)")
        add(lines, 12, "return value")
        add(lines, 8, "import numpy as np")
        add(lines, 8, "if hasattr(value, 'cpu'):")
        add(lines, 12, "value = value.cpu()")
        add(lines, 8, "return mx.array(np.asarray(value), dtype=dtype)")
        add(lines, 4, "")
        add(lines, 4, "@classmethod")
        add(lines, 4, "def _binary_add(cls, left, right):")
        add(lines, 8, "if left is None: return right")
        add(lines, 8, "if right is None: return left")
        add(lines, 8, "return left + right")
        add(lines, 4, "")
        add(lines, 4, "@classmethod")
        add(lines, 4, "def _binary_sub(cls, left, right):")
        add(lines, 8, "if right is None: return left")
        add(lines, 8, "return left - right")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _eq(left, right):")
        add(lines, 8, "if left is None or right is None:")
        add(lines, 12, "return left is right")
        add(lines, 8, "return left == right")
        add(lines, 4, "")
        add(lines, 4, "@classmethod")
        add(lines, 4, "def _where(cls, cond, yes, no):")
        add(lines, 8, "if not isinstance(cond, mx.array):")
        add(lines, 12, "return yes if cond else no")
        add(lines, 8, "return mx.where(cond, yes, no)")
        add(lines, 4, "")
        add(lines, 4, "def _where_indices(self, x):")
        add(lines, 8, "indices = np.array(x).nonzero()")
        add(lines, 8, "import numpy as np")
        add(lines, 8, "return tuple(mx.array(index.astype('int64')) for index in indices)")
        add(lines, 4, "")
        add(lines, 4, "def _bind_static_module(self, name, module):")
        add(lines, 8, "# nn.Module subclasses dict, so a module value always takes the")
        add(lines, 8, "# container branch of Module.__setattr__; when the name only exists")
        add(lines, 8, "# as a class attribute (the `_embedding` helper above), its")
        add(lines, 8, "# stale-attribute guard delattrs that name and raises. A container")
        add(lines, 8, "# entry cannot shadow a class method anyway — only a plain instance")
        add(lines, 8, "# attribute can — so bind there in that case (what the harness's")
        add(lines, 8, "# __setattr__ fallback patch does when driving these classes).")
        add(lines, 8, "try:")
        add(lines, 12, "setattr(self, name, module)")
        add(lines, 8, "except AttributeError:")
        add(lines, 12, "object.__setattr__(self, name, module)")
        add(lines, 8, "return module")
        add(lines, 4, "def _quantized_embedding(self, key, ids):")
        add(lines, 8, "tensors = self._flat_tensors")
        add(lines, 8, "return mx.dequantize(tensors[f'{key}.int8'][ids], scales=tensors[f'{key}.scale'][ids], biases=tensors[f'{key}.qbias'][ids], group_size=self._quant_group_size, bits=self._quant_bits)")
        add(lines, 4, "")
        add(lines, 4, "def _embedding(self, base, ids):")
        add(lines, 8, "if not isinstance(ids, mx.array):")
        add(lines, 12, "ids = self._to_mlx(ids, mx.int64)")
        add(lines, 8, "elif ids.dtype not in (mx.int64, mx.int32):")
        add(lines, 12, "ids = ids.astype(mx.int64)")
        add(lines, 8, "key = str(self._compose_path(base, 'weight')).lstrip('@')")
        add(lines, 8, "if f'{key}.int8' in self._flat_tensors:")
        add(lines, 12, "return self._quantized_embedding(key, ids)")
        add(lines, 8, "return self._param(self._compose_path(base, 'weight'))[ids]")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _concat(*args, dim=None):")
        add(lines, 8, "if dim is None:")
        add(lines, 12, "*items, dim = args")
        add(lines, 8, "else:")
        add(lines, 12, "items = args")
        add(lines, 8, "if len(items) == 1 and isinstance(items[0], (list, tuple)):")
        add(lines, 12, "items = tuple(items[0])")
        add(lines, 8, "return mx.concatenate(items, axis=int(dim))")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _split_to_sections(x, sizes, axis=-1):")
        add(lines, 8, "import itertools")
        add(lines, 8, "cumulative = list(itertools.accumulate(int(s) for s in sizes))")
        add(lines, 8, "return mx.split(x, indices_or_sections=cumulative[:-1], axis=int(axis))")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _unsqueeze(x, dim):")
        add(lines, 8, "rank = len(x.shape)")
        add(lines, 8, "dim = int(dim)")
        add(lines, 8, "if dim < 0:")
        add(lines, 12, "dim += rank + 1")
        add(lines, 8, "return x.reshape(x.shape[:dim] + (1,) + x.shape[dim:])")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _expand(x, shape):")
        add(lines, 8, "actual = list(shape)")
        add(lines, 8, "tshape = list(x.shape)")
        add(lines, 8, "offset = len(actual) - len(tshape)")
        add(lines, 8, "for i in range(len(actual)):")
        add(lines, 12, "if actual[i] == -1:")
        add(lines, 16, "actual[i] = int(tshape[i - offset])")
        add(lines, 8, "return mx.broadcast_to(x, tuple(actual))")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _topk(x, k, dim=-1, largest=True, sorted_=True):")
        add(lines, 8, "# torch.topk semantics: (values, indices), descending when largest.")
        add(lines, 8, "# mx.topk alone is values-only and ascending, so build from argpartition.")
        add(lines, 8, "k = int(k)")
        add(lines, 8, "axis = int(dim)")
        add(lines, 8, "keys = -x if largest else x")
        add(lines, 8, "idx = mx.take(mx.argpartition(keys, kth=k - 1, axis=axis), mx.arange(k), axis=axis)")
        add(lines, 8, "vals = mx.take_along_axis(x, idx, axis=axis)")
        add(lines, 8, "if sorted_:")
        add(lines, 12, "order = mx.argsort(-vals if largest else vals, axis=axis)")
        add(lines, 12, "idx = mx.take_along_axis(idx, order, axis=axis)")
        add(lines, 12, "vals = mx.take_along_axis(vals, order, axis=axis)")
        add(lines, 8, "return (vals, idx)")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _index_add(x, index, src, dim=0):")
        add(lines, 8, "dim = int(dim)")
        add(lines, 8, "if dim < 0:")
        add(lines, 12, "dim += len(x.shape)")
        add(lines, 8, "if isinstance(index, mx.array) and len(index.shape) != len(src.shape):")
        add(lines, 12, "shape = [1] * len(src.shape)")
        add(lines, 12, "shape[dim] = index.shape[0]")
        add(lines, 12, "index = index.reshape(tuple(shape)).broadcast_to(src.shape)")
        add(lines, 8, "if dim == 0:")
        add(lines, 12, "return mx.scatter_add(x, index, src, axes=[0])")
        add(lines, 8, "return mx.scatter_add(x, index, src, axes=[dim])")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _linear(base, x, bias=False, transpose=False, expert=None, weight_leaf='weight', bias_leaf='bias'):")
        add(lines, 8, "raise RuntimeError('internal MLX _linear helper should not be called directly')")
        add(lines, 4, "")
        add(lines, 4, "def _is_quantized_path(self, path):")
        add(lines, 8, "key = str(path).lstrip('@')")
        add(lines, 8, "return f'{key}.int8' in self._flat_tensors and f'{key}.scale' in self._flat_tensors")
        add(lines, 4, "")
        add(lines, 4, "def _quantized_matmul(self, path, x, bias=None, transpose=True):")
        add(lines, 8, "key = str(path).lstrip('@')")
        add(lines, 8, "int8_key = f'{key}.int8'")
        add(lines, 8, "scale_key = f'{key}.scale'")
        add(lines, 8, "qbias_key = f'{key}.qbias'")
        add(lines, 8, "if int8_key not in self._flat_tensors or scale_key not in self._flat_tensors:")
        add(lines, 12, "w = self._param(path)")
        add(lines, 12, "if transpose:")
        add(lines, 16, "w = w.swapaxes(-1, -2)")
        add(lines, 12, "if bias is not None:")
        add(lines, 16, "return mx.addmm(bias, x, w)")
        add(lines, 12, "return x @ w")
        add(lines, 8, "q_weight = self._flat_tensors[int8_key]")
        add(lines, 8, "scales = self._flat_tensors[scale_key]")
        add(lines, 8, "biases = self._flat_tensors.get(qbias_key)")
        add(lines, 8, "if biases is None:")
        add(lines, 12, "biases = mx.zeros(scales.shape, dtype=scales.dtype)")
        add(lines, 8, "result = mx.quantized_matmul(x, q_weight, scales, biases=biases, transpose=transpose, group_size=self._quant_group_size, bits=self._quant_bits)")
        add(lines, 8, "if bias is not None:")
        add(lines, 12, "result = result + bias")
        add(lines, 8, "return result")
        add(lines, 4, "")
        add(lines, 4, "def _linear_matmul(self, path, x, bias=None, transpose=False):")
        add(lines, 8, "# transpose=False: weight stored as (out, in), needs swap for matmul")
        add(lines, 8, "# transpose=True:  weight stored as (in, out), no swap needed")
        add(lines, 8, "key = str(path).lstrip('@')")
        add(lines, 8, "int8_key = f'{key}.int8'")
        add(lines, 8, "scale_key = f'{key}.scale'")
        add(lines, 8, "if int8_key in self._flat_tensors and scale_key in self._flat_tensors:")
        add(lines, 12, "# mx.quantized_matmul transpose=True means x @ w.T (w stored as (out, in))")
        add(lines, 12, "return self._quantized_matmul(path, x, bias=bias, transpose=not transpose)")
        add(lines, 8, "w = self._param(path)")
        add(lines, 8, "if not transpose:")
        add(lines, 12, "w = w.swapaxes(-1, -2)")
        add(lines, 8, "if bias is not None:")
        add(lines, 12, "return mx.addmm(bias, x, w)")
        add(lines, 8, "return x @ w")
        add(lines, 4, "")
        add(lines, 4, "def _expert_linear(self, base, x, expert_idx, bias=False, transpose=False, weight_leaf='weight', bias_leaf='bias'):")
        add(lines, 8, "# Grouped expert matmul via mx.gather_mm: every (token, expert-slot)")
        add(lines, 8, "# pair is one row of x; gather_mm pairs each row with its expert's")
        add(lines, 8, "# weight matrix on the GPU (sorted_indices lets the kernel visit each")
        add(lines, 8, "# expert's weights once). No host-side routing: the previous sort ->")
        add(lines, 8, "# mx.eval -> tolist -> Python-loop implementation synchronized the GPU")
        add(lines, 8, "# twice per block per forward and blocked mx.compile entirely. Dense")
        add(lines, 8, "# gather of the full [B,S,EPT,D,D'] weight bank is not an option either")
        add(lines, 8, "# (~839 MB/layer for a 128-expert model OOMs at 512 tokens).")
        add(lines, 8, "weight = self._param(self._compose_path(base, weight_leaf))")
        add(lines, 8, "leading = tuple(x.shape[:-1])")
        add(lines, 8, "N = 1")
        add(lines, 8, "for _d in leading: N *= _d")
        add(lines, 8, "D_IN = x.shape[-1]")
        add(lines, 8, "x_flat = mx.contiguous(x).reshape(N, D_IN)")
        add(lines, 8, "flat_idx = (expert_idx.astype(mx.int32) if isinstance(expert_idx, mx.array) else mx.array(expert_idx, dtype=mx.int32)).reshape(N)")
        add(lines, 8, "w = weight if transpose else weight.swapaxes(-1, -2)")
        add(lines, 8, "bias_value = self._optional_param(self._compose_path(base, bias_leaf)) if bias else None")
        add(lines, 8, "sort_idx = mx.argsort(flat_idx)")
        add(lines, 8, "rows = mx.arange(N, dtype=mx.int32)")
        add(lines, 8, "y_sorted = mx.gather_mm(mx.take(x_flat, sort_idx, axis=0)[:, None, :], w, rows, flat_idx[sort_idx], sorted_indices=True)[:, 0, :]")
        add(lines, 8, "inv_sort = mx.argsort(sort_idx)")
        add(lines, 8, "y = mx.take(y_sorted, inv_sort, axis=0)")
        add(lines, 8, "if y.dtype != x.dtype: y = y.astype(x.dtype)")
        add(lines, 8, "if bias_value is not None:")
        add(lines, 12, "b_pairs = mx.take(bias_value, flat_idx, axis=0)")
        add(lines, 12, "if b_pairs.dtype != x.dtype: b_pairs = b_pairs.astype(x.dtype)")
        add(lines, 12, "y = y + b_pairs")
        add(lines, 8, "return y.reshape(leading + (-1,))")
        add(lines, 4, "")
        add(lines, 4, "def _expert_swiglu_ffn(self, x, expert_idx, gate_weight_path, up_weight_path, down_weight_path):")
        add(lines, 8, "gate = self._expert_linear(gate_weight_path, x, expert_idx, bias=False, transpose=False, weight_leaf='')")
        add(lines, 8, "up = self._expert_linear(up_weight_path, x, expert_idx, bias=False, transpose=False, weight_leaf='')")
        add(lines, 8, "hidden = (mx.sigmoid(gate) * gate) * up")
        add(lines, 8, "return self._expert_linear(down_weight_path, hidden, expert_idx, bias=False, transpose=False, weight_leaf='')")
        add(lines, 4, "")
        add(lines, 4, "def _expert_packed_swiglu_ffn(self, x, expert_idx, gate_up_weight_path, down_weight_path, transpose=False):")
        add(lines, 8, "gate_up = self._expert_linear(gate_up_weight_path, x, expert_idx, bias=False, transpose=transpose, weight_leaf='')")
        add(lines, 8, "gate, up = mx.split(gate_up, 2, axis=-1)")
        add(lines, 8, "hidden = (mx.sigmoid(gate) * gate) * up")
        add(lines, 8, "return self._expert_linear(down_weight_path, hidden, expert_idx, bias=False, transpose=transpose, weight_leaf='')")
        add(lines, 4, "")
        add(lines, 4, "def _sdpa_band(self, q, k, v, padding_mask, window, causal):")
        add(lines, 8, '"""Attention over a band keep mask, without the dense mask (see _band_mask, _sdpa_band_blocked)."""')
        add(lines, 8, "Q, K = q.shape[2], k.shape[2]")
        add(lines, 8, "if padding_mask is not None and padding_mask.shape[1] < K:")
        add(lines, 12, """raise ValueError(f"padding mask of {padding_mask.shape[1]} entries for {K} keys")""")
        add(lines, 8, "scale = 1.0 / (q.shape[-1] ** 0.5)")
        add(lines, 8, "pad = None if padding_mask is None else padding_mask[:, padding_mask.shape[1] - K:].astype(mx.bool_)")
        add(lines, 8, "if window is not None and Q == K and k.shape[1] == q.shape[1] and Q >= _BAND_BLOCKED_MIN_LENGTH and Q > 4 * int(window):")
        add(lines, 12, "return _sdpa_band_blocked(q, k, v, pad, int(window), bool(causal), scale)")
        add(lines, 8, "mask = _band_mask(Q, K, None if window is None else int(window), bool(causal), pad)")
        add(lines, 8, "return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)")
        add(lines, 4, "")
        add(lines, 4, "def _sdpa_banded(self, q, k, v, band_idx, keep, scale, sinks):")
        add(lines, 8, "S = band_idx.shape[0]")
        add(lines, 8, "k_range = mx.arange(S, dtype=band_idx.dtype)")
        add(lines, 8, "banded = (band_idx[:, :, None] == k_range[None, None, :])")
        add(lines, 8, "mask_bool = (keep[:, :, :, None] & banded[None, :, :, :]).any(axis=2)")
        add(lines, 8, "mask = mx.where(mask_bool, mx.array(0.0, dtype=q.dtype), mx.array(float('-inf'), dtype=q.dtype))")
        add(lines, 8, "mask = mask[:, None, :, :]")
        add(lines, 8, "if scale is None:")
        add(lines, 12, "scale = 1.0 / (q.shape[-1] ** 0.5)")
        add(lines, 8, "scale = float(scale)")
        add(lines, 8, "if sinks is not None:")
        add(lines, 12, "if sinks.ndim > 1:")
        add(lines, 16, "n_heads = q.shape[1]")
        add(lines, 16, "axes = tuple(i for i in range(sinks.ndim) if i != 1 and sinks.shape[i] != 1)")
        add(lines, 16, "if axes:")
        add(lines, 20, "sinks = sinks.mean(axis=axes)")
        add(lines, 16, "sinks = sinks.reshape(-1)[:n_heads]")
        add(lines, 12, "sinks = sinks.astype(q.dtype)")
        add(lines, 12, "return mx.fast.scaled_dot_product_attention(q, k, v, mask=mask, scale=scale, sinks=sinks)")
        add(lines, 8, "return mx.fast.scaled_dot_product_attention(q, k, v, mask=mask, scale=scale)")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _gegelu(x, limit=None):")
        add(lines, 8, "if x.shape[-1] % 2 != 0: raise ValueError('gegelu requires even last dimension')")
        add(lines, 8, "x_gelu = x[..., ::2]")
        add(lines, 8, "x_linear = x[..., 1::2]")
        add(lines, 8, "if limit is not None:")
        add(lines, 12, "limit_val = float(limit)")
        add(lines, 12, "x_gelu = mx.clip(x_gelu, -limit_val, limit_val)")
        add(lines, 12, "x_linear = mx.clip(x_linear, -limit_val, limit_val)")
        add(lines, 8, "return x_gelu * mx.sigmoid(1.702 * x_gelu) * (x_linear + 1.0)")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _gegelu_split(x, limit=None):")
        add(lines, 8, "gate, up = mx.split(x, 2, axis=-1)")
        add(lines, 8, "if limit is not None:")
        add(lines, 12, "limit_val = float(limit)")
        add(lines, 12, "gate = mx.minimum(gate, limit_val)")
        add(lines, 12, "up = mx.clip(up, -limit_val, limit_val)")
        add(lines, 8, "return mx.sigmoid(1.702 * gate) * gate * (up + 1.0)")
        add(lines, 4, "")
        add(lines, 4, "@staticmethod")
        add(lines, 4, "def _xielu(x, alpha_p_raw, alpha_n_raw, beta_raw, eps_raw):")
        add(lines, 8, "beta = mx.full(x.shape, float(beta_raw)) if not isinstance(beta_raw, mx.array) else beta_raw")
        add(lines, 8, "alpha_p = mx.softplus(alpha_p_raw) if isinstance(alpha_p_raw, mx.array) else mx.softplus(mx.full(x.shape, float(alpha_p_raw)))")
        add(lines, 8, "alpha_n_base = mx.softplus(alpha_n_raw) if isinstance(alpha_n_raw, mx.array) else mx.softplus(mx.full(x.shape, float(alpha_n_raw)))")
        add(lines, 8, "alpha_n = beta + alpha_n_base")
        add(lines, 8, "eps = float(eps_raw.item()) if isinstance(eps_raw, mx.array) else float(eps_raw)")
        add(lines, 8, "return mx.where(x > 0, alpha_p * x * x + beta * x, (mx.exp(mx.minimum(x, eps)) - 1.0 - x) * alpha_n + beta * x)")

    def _emit_load_state_dict(self, lines: list[str]) -> None:
        add = self._add
        add(lines, 4, "def load_state_dict(self, state_dict, *, quantize=False, quantized=False, quantization=None, dtype=None):")
        add(lines, 8, "object.__setattr__(self, '_quantized', False)")
        add(lines, 8, "object.__setattr__(self, '_quant_group_size', 64)")
        add(lines, 8, "object.__setattr__(self, '_quant_bits', 8)")
        add(lines, 8, "self._param_cache.clear()")
        add(lines, 8, "bases = self._mlx_quantized_bases(state_dict)")
        add(lines, 8, "if quantization is not None:")
        add(lines, 12, "state_dict = self._materialize_mlx_quantized(dict(state_dict), bases, quantization)")
        add(lines, 12, "quantized = True")
        add(lines, 8, "elif bases:")
        add(lines, 12, "raise ValueError(f'{bases[0]} is an mlx.nn.quantize weight: pass quantization=')")
        add(lines, 8, "elif quantized:")
        add(lines, 12, "state_dict = self._materialize_int8_quantized(dict(state_dict))")
        add(lines, 8, "else:")
        add(lines, 12, "state_dict = self._materialize_int8_aliases(dict(state_dict))")
        add(lines, 8, "state_dict = self._materialize_state_aliases(state_dict)")
        add(lines, 8, "target = self._dtype_from_name(dtype) if dtype else None")
        add(lines, 8, "tensors = {}")
        add(lines, 8, "for k, v in state_dict.items():")
        add(lines, 12, "if quantized and (str(k).endswith('.int8') or str(k).endswith('.scale') or str(k).endswith('.qbias')):")
        add(lines, 16, "tensors[str(k)] = v if isinstance(v, mx.array) else self._from_numpy(v)")
        add(lines, 12, "elif isinstance(v, mx.array):")
        add(lines, 16, "tensors[str(k)] = v.astype(target) if target is not None else v")
        add(lines, 12, "else:")
        add(lines, 16, "arr = self._from_numpy(v)")
        add(lines, 16, "tensors[str(k)] = arr.astype(target) if target is not None else arr")
        add(lines, 8, "")
        for path, op_type in sorted(self._static_param_ops.items()):
            safe = _path_to_safe_attr(path)
            weight_key = f"{path}.weight"
            bias_key = f"{path}.bias"
            if op_type == "linear":
                add(lines, 8, f"if '{weight_key}' in tensors:")
                add(lines, 12, f"w = tensors['{weight_key}']")
                add(lines, 12, f"module = self._bind_static_module('_{safe}', nn.Linear(w.shape[1], w.shape[0]))")
                add(lines, 12, f"module.weight = w")
                add(lines, 12, f"if '{bias_key}' in tensors:")
                add(lines, 16, f"module.bias = tensors['{bias_key}']")
                add(lines, 8, "")
            elif op_type == "embedding":
                add(lines, 8, f"if '{weight_key}' in tensors:")
                add(lines, 12, f"w = tensors['{weight_key}']")
                add(lines, 12, f"module = self._bind_static_module('_{safe}', nn.Embedding(w.shape[0], w.shape[1]))")
                add(lines, 12, "module.weight = w")
                add(lines, 8, f"elif '{weight_key}.int8' in tensors:")
                add(lines, 12, f"self._bind_static_module('_{safe}', lambda ids: self._quantized_embedding('{weight_key}', ids))")
                add(lines, 8, "")
            elif op_type in ("layernorm", "rmsnorm"):
                add(lines, 8, f"if '{weight_key}' in tensors:")
                add(lines, 12, f"w = tensors['{weight_key}']")
                add(lines, 12, f"module = self._bind_static_module('_{safe}', nn.LayerNorm(w.shape[0]))")
                add(lines, 12, f"module.weight = w")
                add(lines, 12, f"if '{bias_key}' in tensors:")
                add(lines, 16, f"module.bias = tensors['{bias_key}']")
                add(lines, 8, "")
        self._emitted_module_attrs = [_path_to_safe_attr(p) for p in self._static_param_ops]
        add(lines, 8, "self._flat_tensors = tensors")
        add(lines, 8, "if quantized:")
        add(lines, 12, "self._quantized = True")
        add(lines, 8, "")
        add(lines, 8, "object.__setattr__(self, '_symbols', self._eval_symbols())")
        add(lines, 8, "")
        add(lines, 8, "if quantize:")
        add(lines, 12, "nn.quantize(self)")
        add(lines, 12, "self._quantized = True")
        add(lines, 12, "quantized_types = tuple(t for t in (getattr(nn, 'QuantizedLinear', None), getattr(nn, 'QuantizedEmbedding', None)) if t is not None)")
        add(lines, 12, "if not any(isinstance(m, quantized_types) for m in self.modules()):")
        add(lines, 16, "import warnings as _w")
        add(lines, 16, "_w.warn('quantize=True had no effect: weights are held as flat tensors, not nn.Linear/nn.Embedding submodules; use an int8 checkpoint (*.int8 + *.scale), which is dequantized on load', RuntimeWarning, stacklevel=2)")

    def _param_expr_for_mlx_attr(
        self,
        path_operand: Any,
        *,
        local: set[str],
        symbols_dict: str,
    ) -> str | None:
        joined = _path_joined(path_operand)
        if joined is not None and joined in self._static_param_ops:
            safe = _path_to_safe_attr(joined)
            return f"_{safe}"
        return None

    def _emit_forward(self, lines: list[str]) -> None:
        main = self.modules_by_name[self.program.main_module]
        add = self._add
        add(lines, 4, "def _forward(self, input_ids=None, **inputs):")
        args: list[str] = []
        first_input = main.inputs[0].name if main.inputs else None
        for value in main.inputs:
            if value.name == "input_ids":
                add(lines, 8, "if input_ids is None:")
                add(lines, 12, "input_ids = inputs.get('input_ids')")
                add(lines, 8, "if input_ids is None:")
                add(lines, 12, "raise ValueError('Missing required input: input_ids')")
                add(lines, 8, "input_ids = self._to_mlx(input_ids, mx.int64)")
                args.append("input_ids")
            elif value.name == "use_cache":
                add(lines, 8, "use_cache = inputs.get('use_cache', None)")
                args.append("use_cache")
            elif value.name == "past_kv":
                add(lines, 8, "past_kv = inputs.get('past_kv', None)")
                args.append("past_kv")
            elif value.name == first_input:
                add(lines, 8, f"{value.name} = inputs.get({value.name!r}, input_ids)")
                if not (value.optional or isinstance(value.type_expr, TypeOptional)):
                    add(lines, 8, f"if {value.name} is None:")
                    add(lines, 12, f"raise ValueError('Missing required input: {value.name}')")
                add(lines, 8, f"{value.name} = self._to_mlx({value.name})")
                args.append(value.name)
            else:
                if value.optional or isinstance(value.type_expr, TypeOptional):
                    add(lines, 8, f"{value.name} = inputs.get({value.name!r}, None)")
                else:
                    add(lines, 8, f"if {value.name!r} not in inputs:")
                    add(lines, 12, f"raise ValueError('Missing required input: {value.name}')")
                    add(lines, 8, f"{value.name} = inputs[{value.name!r}]")
                add(lines, 8, f"{value.name} = self._to_mlx({value.name})")
                args.append(value.name)
        add(lines, 8, f"result = self.{self.method_names[main.name]}({', '.join(args)})")
        names = graph_main_output_names(self.program, main)
        if len(names) == 1:
            add(lines, 8, "return result[0]")
        else:
            add(lines, 8, f"return {{{', '.join(f'{name!r}: result[{idx}]' for idx, name in enumerate(names))}}}")
        add(lines, 4, "")
        add(lines, 4, "def forward(self, input_ids=None, **inputs):")
        add(lines, 8, "input_ids = self._to_mlx(input_ids, mx.int64) if input_ids is not None else None")
        add(lines, 8, "_past_kv = inputs.pop('past_kv', None)")
        add(lines, 8, "_use_cache = inputs.pop('use_cache', False)")
        add(lines, 8, "for _k, _v in list(inputs.items()):")
        add(lines, 12, "inputs[_k] = self._to_mlx(_v)")
        add(lines, 8, "if self._compiled_fn is not None:")
        add(lines, 12, "result = self._compiled_fn(input_ids, past_kv=_past_kv, use_cache=_use_cache, **inputs)")
        add(lines, 12, "if isinstance(result, (list, tuple)):")
        add(lines, 16, f"return {{{', '.join(f'{name!r}: result[{idx}]' for idx, name in enumerate(names))}}}")
        add(lines, 12, "return result")
        add(lines, 8, "if self._ff is not None:")
        add(lines, 12, "if input_ids is not None and input_ids.shape[1] == 1:")
        add(lines, 16, "result = self._ff(input_ids, past_kv=_past_kv, use_cache=_use_cache)")
        add(lines, 16, "if isinstance(result, (list, tuple)):")
        add(lines, 20, f"return {{{', '.join(f'{name!r}: result[{idx}]' for idx, name in enumerate(names))}}}")
        add(lines, 16, "return result")
        add(lines, 12, "return self._forward(input_ids, past_kv=_past_kv, use_cache=_use_cache, **inputs)")
        add(lines, 8, "return self._forward(input_ids, past_kv=_past_kv, use_cache=_use_cache, **inputs)")
        add(lines, 4, "")
        add(lines, 4, "def compile(self, max_kv_length=2048):")
        add(lines, 8, "\"\"\"Build a fast forward using mx.fast.* primitives with _KVCache, or mx.compile fallback.\"\"\"")
        add(lines, 8, "if self._ff is not None:")
        add(lines, 12, "return self._ff")
        add(lines, 8, "object.__setattr__(self, '_use_kv_cache', True)")
        add(lines, 8, "ff = self._build_ff()")
        add(lines, 8, "if self._compiled_fn is not None:")
        add(lines, 12, "object.__setattr__(self, '_ff', ff)")
        add(lines, 12, "return ff")
        add(lines, 8, "_num_layers_sym = self._symbols.get('NUM_LAYERS')")
        add(lines, 8, "kv = [None] * int(_num_layers_sym) if _num_layers_sym is not None else None")
        add(lines, 8, "for length in range(1, min(max_kv_length + 1, 65)):")
        add(lines, 12, "inp = mx.array([[0]], dtype=mx.int64)")
        add(lines, 12, "result = ff(inp, past_kv=kv, use_cache=True)")
        add(lines, 12, "if isinstance(result, (list, tuple)):")
        add(lines, 16, "kv = result[1] if len(result) > 1 else None")
        add(lines, 12, "else:")
        add(lines, 16, "kv = result.get('new_kv') if isinstance(result, dict) else None")
        add(lines, 12, "if kv is None:")
        add(lines, 16, "break")
        add(lines, 12, "mx.eval(result[0])")
        add(lines, 8, "object.__setattr__(self, '_ff', ff)")
        add(lines, 8, "return ff")

    def _emit_generate(self, lines: list[str]) -> None:
        add = self._add
        main = self.modules_by_name[self.program.main_module]
        input_names = {value.name for value in main.inputs}
        output_names = set(graph_main_output_names(self.program, main))
        attention_name = "attn_mask" if "attn_mask" in input_names else (
            "attention_mask" if "attention_mask" in input_names else None
        )
        decoder_attention_name = "decoder_attention_mask" if "decoder_attention_mask" in input_names else None
        cache_name = "past_kv" if "past_kv" in input_names else (
            "past_cache" if "past_cache" in input_names else None
        )
        cache_output_name = "new_kv" if "new_kv" in output_names else (
            "past_kv" if "past_kv" in output_names else ("cache" if "cache" in output_names else None)
        )
        use_cache_name = "use_cache" if "use_cache" in input_names else None
        has_decoder_inputs = "decoder_input_ids" in input_names
        is_cached_decoder = (
            not has_decoder_inputs
            and cache_name is not None
            and cache_output_name is not None
        )
        is_decoder_only = not has_decoder_inputs
        add(lines, 4, "def generate(self, input_ids, max_new_tokens=20, **kwargs):")
        add(lines, 8, "input_ids = self._to_mlx(input_ids, mx.int64)")
        add(lines, 8, "def _logits(result):")
        add(lines, 12, "if isinstance(result, dict): return result.get('logits')")
        add(lines, 12, "if isinstance(result, (list, tuple)): return result[0]")
        add(lines, 12, "return result")
        add(lines, 8, "def _next_id(logits):")
        add(lines, 12, "return logits[:, -1:, :].argmax(axis=-1).astype(mx.int64)")
        add(lines, 8, "def _ones_like_ids(ids):")
        add(lines, 12, "return mx.ones(ids.shape, dtype=mx.int64)")
        add(lines, 8, "def _generation_limit(prompt_ids):")
        add(lines, 12, "requested = kwargs.pop('max_new_tokens', None)")
        add(lines, 12, "if requested is not None: return int(requested)")
        add(lines, 12, "max_len = kwargs.pop('max_len', None)")
        add(lines, 12, "return int(max_new_tokens) if max_len is None else max(1, int(max_len) - int(prompt_ids.shape[1]))")
        add(lines, 8, "def _eos_state(batch_size):")
        add(lines, 12, "eos_token_id = kwargs.pop('eos_token_id', self.config.get('eos_token_id', None))")
        add(lines, 12, "pad_token_id = kwargs.pop('pad_token_id', eos_token_id)")
        add(lines, 12, "if eos_token_id is None: return None, None, None")
        add(lines, 12, "eos_values = [eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id)")
        add(lines, 12, "eos = mx.array(eos_values, dtype=mx.int64).reshape((-1,))")
        add(lines, 12, "pad = int(eos_values[0] if pad_token_id is None else pad_token_id)")
        add(lines, 12, "finished = mx.zeros((batch_size, 1), dtype=mx.bool_)")
        add(lines, 12, "return eos, pad, finished")
        add(lines, 8, "def _apply_eos(next_id, eos, pad, finished):")
        add(lines, 12, "if eos is None: return next_id, finished")
        add(lines, 12, "raw_next = next_id")
        add(lines, 12, "next_id = mx.where(finished, mx.full(next_id.shape, pad, dtype=mx.int64), next_id)")
        add(lines, 12, "hit = (raw_next == eos.reshape((1, -1))).max(axis=1, keepdims=True)")
        add(lines, 12, "finished = finished | hit")
        add(lines, 12, "return next_id, finished")
        add(lines, 8, "def _all_done(finished):")
        add(lines, 12, "return finished is not None and bool(finished.min().item())")
        if is_cached_decoder:
            add(lines, 8, "out = input_ids")
            add(lines, 8, "current = out")
            add(lines, 8, "limit = _generation_limit(out)")
            add(lines, 8, "eos, pad, finished = _eos_state(out.shape[0])")
            add(lines, 8, f"cache = kwargs.pop({cache_name!r}, None)")
            if attention_name is not None:
                other = "attention_mask" if attention_name == "attn_mask" else "attn_mask"
                add(lines, 8, f"attention_mask = kwargs.pop({attention_name!r}, kwargs.pop({other!r}, None))")
                add(lines, 8, "if attention_mask is None: attention_mask = _ones_like_ids(out)")
                add(lines, 8, "else: attention_mask = self._to_mlx(attention_mask)")
            if use_cache_name is not None:
                add(lines, 8, f"kwargs.pop({use_cache_name!r}, None)")
            add(lines, 8, "generated = []")
            add(lines, 8, "_kv_caches = None")
            if attention_name is not None:
                add(lines, 8, "mask_capacity = int(out.shape[1]) + int(limit)")
                add(lines, 8, "mask_store = mx.zeros((out.shape[0], mask_capacity), dtype=mx.int64)")
                add(lines, 8, "mask_store[:, :int(out.shape[1])] = attention_mask")
                add(lines, 8, "mask_len = int(out.shape[1])")
            add(lines, 8, "for step in range(limit):")
            add(lines, 12, "step_input = current[:, -1:] if cache is not None else current")
            add(lines, 12, "forward_kwargs = dict(kwargs)")
            add(lines, 12, f"forward_kwargs[{cache_name!r}] = _kv_caches if _kv_caches is not None else cache")
            if use_cache_name is not None:
                add(lines, 12, f"forward_kwargs[{use_cache_name!r}] = True")
            if attention_name is not None:
                add(lines, 12, f"forward_kwargs[{attention_name!r}] = mask_store[:, :mask_len]")
            add(lines, 12, "if self._ff is not None and step_input.shape[1] == 1:")
            add(lines, 16, "result = self._ff(step_input, past_kv=forward_kwargs.get('past_kv', None), use_cache=True)")
            add(lines, 12, "elif self._compiled_fn is not None:")
            add(lines, 16, "result = self._compiled_fn(step_input, **forward_kwargs)")
            add(lines, 12, "else:")
            add(lines, 16, "result = self._forward(step_input, **forward_kwargs)")
            add(lines, 12, "if isinstance(result, dict): cache = result.get(" + repr(cache_output_name) + ", cache)")
            add(lines, 12, "else: cache = result[1] if isinstance(result, (list, tuple)) and len(result) > 1 else cache")
            add(lines, 12, "if _kv_caches is None and cache is not None:")
            add(lines, 16, "_kv_caches = _wrap_kv_cache(cache)")
            add(lines, 12, "next_id = _next_id(_logits(result))")
            add(lines, 12, "next_id, finished = _apply_eos(next_id, eos, pad, finished)")
            add(lines, 12, "generated.append(next_id)")
            add(lines, 12, "current = next_id")
            if attention_name is not None:
                add(lines, 12, "mask_store[:, mask_len:mask_len + 1] = _ones_like_ids(next_id)")
                add(lines, 12, "mask_len += 1")
            add(lines, 8, "if generated:")
            add(lines, 12, "return mx.concatenate([out, *generated], axis=1)")
            add(lines, 8, "return out")
            return
        if is_decoder_only:
            add(lines, 8, "out = input_ids")
            add(lines, 8, "limit = _generation_limit(out)")
            add(lines, 8, "eos, pad, finished = _eos_state(out.shape[0])")
            if attention_name is not None:
                other = "attention_mask" if attention_name == "attn_mask" else "attn_mask"
                add(lines, 8, f"attention_mask = kwargs.pop({attention_name!r}, kwargs.pop({other!r}, None))")
                add(lines, 8, "if attention_mask is None: attention_mask = _ones_like_ids(out)")
                add(lines, 8, "else: attention_mask = self._to_mlx(attention_mask)")
            add(lines, 8, "for _ in range(limit):")
            add(lines, 12, "forward_kwargs = dict(kwargs)")
            if attention_name is not None:
                add(lines, 12, f"forward_kwargs[{attention_name!r}] = attention_mask")
            add(lines, 12, "result = self.forward(out, **forward_kwargs)")
            add(lines, 12, "next_id = _next_id(_logits(result))")
            add(lines, 12, "next_id, finished = _apply_eos(next_id, eos, pad, finished)")
            add(lines, 12, "out = mx.concatenate([out, next_id], axis=1)")
            if attention_name is not None:
                add(lines, 12, "attention_mask = mx.concatenate([attention_mask, _ones_like_ids(next_id)], axis=1)")
            add(lines, 12, "if _all_done(finished): break")
            add(lines, 8, "return out")
            return
        add(lines, 8, "decoder_input_ids = kwargs.pop('decoder_input_ids', None)")
        add(lines, 8, "if decoder_input_ids is None:")
        add(lines, 12, "start_id = kwargs.pop('decoder_start_token_id', self.config.get('decoder_start_token_id', self.config.get('pad_token_id', 0)))")
        add(lines, 12, "decoder_input_ids = mx.full((input_ids.shape[0], 1), int(start_id), dtype=mx.int64)")
        add(lines, 8, "limit = _generation_limit(input_ids)")
        add(lines, 8, "eos, pad, finished = _eos_state(decoder_input_ids.shape[0])")
        if attention_name is not None:
            other = "attention_mask" if attention_name == "attn_mask" else "attn_mask"
            add(lines, 8, f"attention_mask = kwargs.pop({attention_name!r}, kwargs.pop({other!r}, None))")
            add(lines, 8, "if attention_mask is None: attention_mask = _ones_like_ids(input_ids)")
        if decoder_attention_name is not None:
            add(lines, 8, f"decoder_attention_mask = kwargs.pop({decoder_attention_name!r}, None)")
            add(lines, 8, "if decoder_attention_mask is None: decoder_attention_mask = _ones_like_ids(decoder_input_ids)")
        add(lines, 8, "for _ in range(limit):")
        add(lines, 12, "forward_kwargs = dict(kwargs)")
        add(lines, 12, "forward_kwargs['decoder_input_ids'] = decoder_input_ids")
        if attention_name is not None:
            add(lines, 12, f"forward_kwargs[{attention_name!r}] = attention_mask")
        if decoder_attention_name is not None:
            add(lines, 12, f"forward_kwargs[{decoder_attention_name!r}] = decoder_attention_mask")
        add(lines, 12, "result = self.forward(input_ids, **forward_kwargs)")
        add(lines, 12, "next_id = _next_id(_logits(result))")
        add(lines, 12, "next_id, finished = _apply_eos(next_id, eos, pad, finished)")
        add(lines, 12, "decoder_input_ids = mx.concatenate([decoder_input_ids, next_id], axis=1)")
        if decoder_attention_name is not None:
            add(lines, 12, "decoder_attention_mask = mx.concatenate([decoder_attention_mask, _ones_like_ids(next_id)], axis=1)")
        add(lines, 12, "if _all_done(finished): break")
        add(lines, 8, "return decoder_input_ids")

    def _primitive_expr(self, primitive: str, node: Any, *, local: set[str], symbols_dict: str) -> str:
        args = [self._operand_expr(x, local=local, symbols_dict=symbols_dict) for x in node.inputs]
        attrs = {k: self._operand_expr(v, local=local, symbols_dict=symbols_dict) for k, v in node.attrs.items()}
        if primitive == "embedding":
            path_operand = node.inputs[0]
            attr_expr = self._param_expr_for_mlx_attr(path_operand, local=local, symbols_dict=symbols_dict)
            if attr_expr is not None:
                return f"self.{attr_expr}({args[1]})"
            return f"self._embedding({args[0]}, {args[1]})"
        if primitive == "linear":
            bias = args[3] if len(args) > 3 else "False"
            transpose = args[4] if len(args) > 4 else "False"
            expert = args[5] if len(args) > 5 else "None"
            weight_leaf = args[6] if len(args) > 6 else "'weight'"
            bias_leaf = args[7] if len(args) > 7 else "'bias'"
            if expert == "None":
                if weight_leaf == "'weight'":
                    path_expr = f"self._compose_path({args[0]}, {weight_leaf})"
                else:
                    path_expr = weight_leaf
                if bias == "False":
                    return f"self._linear_matmul({path_expr}, {args[1]}, transpose=bool({transpose}))"
                if bias_leaf == "'bias'":
                    b_expr = f"self._optional_param(self._compose_path({args[0]}, {bias_leaf}))"
                else:
                    b_expr = f"self._optional_param({bias_leaf})"
                if bias != "True":
                    # A runtime bias flag must gate the lookup: a false flag means no bias,
                    # even if the state holds one.
                    b_expr = f"({b_expr} if bool({bias}) else None)"
                return f"self._linear_matmul({path_expr}, {args[1]}, bias={b_expr}, transpose=bool({transpose}))"
            return (
                f"(lambda _w, _b: "
                f"(mx.addmm(_b, {args[1]}, _w.swapaxes(-1, -2)) if _b is not None else ({args[1]} @ _w.swapaxes(-1, -2)))"
                f"if not bool({transpose}) else "
                f"(mx.addmm(_b, {args[1]}, _w) if _b is not None else ({args[1]} @ _w)))"
                f"((lambda _w: (_w[int({expert})] if {expert} is not None else _w))(self._param(self._compose_path({args[0]}, {weight_leaf}))), "
                f"((lambda _b: (_b[int({expert})] if (_b is not None and {expert} is not None and len(_b.shape) >= 2) else _b))(self._optional_param(self._compose_path({args[0]}, {bias_leaf}))) if bool({bias}) else None))"
            )
        if primitive == "expert_linear":
            bias = args[4] if len(args) > 4 else "False"
            transpose = args[5] if len(args) > 5 else "False"
            weight_leaf = args[6] if len(args) > 6 else "'weight'"
            bias_leaf = args[7] if len(args) > 7 else "'bias'"
            return f"self._expert_linear({args[0]}, {args[1]}, {args[2]}, bias=bool({bias}), transpose=bool({transpose}), weight_leaf={weight_leaf}, bias_leaf={bias_leaf})"
        if primitive == "_mlx_expert_swiglu_ffn":
            if len(args) < 5:
                raise ValueError("__mlx_expert_swiglu_ffn expects input, expert indices, and gate/up/down weight paths")
            return f"self._expert_swiglu_ffn({args[0]}, {args[1]}, {args[2]}, {args[3]}, {args[4]})"
        if primitive == "_mlx_expert_packed_swiglu_ffn":
            if len(args) < 5:
                raise ValueError("__mlx_expert_packed_swiglu_ffn expects input, expert indices, gate-up/down weight paths, and transpose")
            return f"self._expert_packed_swiglu_ffn({args[0]}, {args[1]}, {args[2]}, {args[3]}, transpose=bool({args[4]}))"
        if primitive == "_mlx_weighted_topk_sum":
            if len(args) < 2:
                raise ValueError("__mlx_weighted_topk_sum expects expert values and top-k scores")
            return f"mx.sum({args[0]} * mx.expand_dims({args[1]}.astype({args[0]}.dtype), -1), axis=2)"
        if primitive == "_mlx_swiglu_activation":
            if len(args) < 2:
                raise ValueError("__mlx_swiglu_activation expects gate and up")
            return f"(mx.sigmoid({args[0]}) * {args[0]} * {args[1]})"
        if primitive == "_mlx_gegelu_activation":
            if len(args) < 2:
                raise ValueError("__mlx_gegelu_activation expects packed input and limit")
            return f"self._gegelu_split({args[0]}, {args[1]})"
        if primitive == "_mlx_sdpa":
            if len(args) < 6:
                raise ValueError("__mlx_sdpa expects q, k, v, additive_mask, scale, enable_gqa")
            if len(args) >= 7:
                raise ValueError("__mlx_sdpa does not yet support extra additive bias")
            scale = f"float({args[4]})" if args[4] != "None" else "None"
            if scale == "None":
                return (
                    f"mx.fast.scaled_dot_product_attention("
                    f"{args[0]}, {args[1]}, {args[2]}, "
                    f"mask={args[3]}, scale=1.0/({args[0]}.shape[-1]**0.5))"
                )
            return (
                f"mx.fast.scaled_dot_product_attention("
                f"{args[0]}, {args[1]}, {args[2]}, "
                f"mask={args[3]}, scale={scale})"
            )
        if primitive == "_mlx_sdpa_band":
            if len(args) < 6:
                raise ValueError("__mlx_sdpa_band expects q, k, v, padding_mask, window, causal")
            return f"self._sdpa_band({args[0]}, {args[1]}, {args[2]}, {args[3]}, {args[4]}, {args[5]})"
        if primitive == "_mlx_sdpa_banded":
            if len(args) < 7:
                raise ValueError("__mlx_sdpa_banded expects q, k, v, band_idx, keep, scale, sink_logits")
            return f"self._sdpa_banded({args[0]}, {args[1]}, {args[2]}, {args[3]}, {args[4]}, {args[5]}, {args[6]})"
        if primitive == "layernorm":
            path_operand = node.inputs[0]
            attr_expr = self._param_expr_for_mlx_attr(path_operand, local=local, symbols_dict=symbols_dict)
            if attr_expr is not None:
                return f"self.{attr_expr}({args[1]})"
            eps = args[2] if len(args) > 2 else "1e-5"
            weight_leaf = args[4] if len(args) > 4 else "'weight'"
            bias = args[5] if len(args) > 5 else "True"
            bias_leaf = args[6] if len(args) > 6 else "'bias'"
            return (
                f"mx.fast.layer_norm({args[1]}, "
                f"self._param(self._compose_path({args[0]}, {weight_leaf})), "
                f"(self._optional_param(self._compose_path({args[0]}, {bias_leaf})) if {bias} else None), "
                f"eps=float({eps}))"
            )
        if primitive == "rmsnorm":
            x = args[0]
            eps = args[1] if len(args) > 1 else "1e-6"
            return f"mx.fast.rms_norm({x}, None, float({eps}))"
        if primitive == "_mlx_rmsnorm_scaled":
            x = args[0]
            scale = args[1]
            if not isinstance(graph_operand_type(node.inputs[1]), TypeTensor):
                scale = f"self._param({scale})"
            eps = args[2]
            return f"self._rmsnorm_scaled({x}, {scale}, {eps})"
        if primitive == "tensor_like":
            dtype = args[2] if len(args) > 2 else "None"
            return f"({args[0]}.astype(self._dtype_from_name({dtype}) or {args[1]}.dtype) if isinstance({args[0]}, mx.array) else mx.array({args[0]}, dtype=(self._dtype_from_name({dtype}) or {args[1]}.dtype)))"
        if primitive == "softmax":
            dim = args[1] if len(args) > 1 else "-1"
            dtype = args[2] if len(args) > 2 else "None"
            if dtype == "None":
                return f"mx.softmax({args[0]}, axis=int({dim}))"
            return f"mx.softmax({args[0]}.astype(self._dtype_from_name({dtype})) if {dtype} != None else {args[0]}, axis=int({dim}))"
        if primitive == "topk":
            return f"self._topk({args[0]}, {args[1]}, dim={args[2]}, largest={args[3]}, sorted_={args[4]})"
        if primitive == "concat":
            if "dim" in attrs:
                return f"self._concat({', '.join(args)}, dim={attrs['dim']})"
            return f"self._concat({', '.join(args[:-1])}, dim={args[-1]})"
        if primitive == "slice":
            ndim = f"len(({args[0]}).shape)"
            dim = f"(({args[1]})+{ndim})%{ndim}"
            return f"({args[0]})[(slice(None),)*({dim}) + (slice({args[2]}, {args[3]}),) + (slice(None),)*({ndim}-({dim})-1)]"
        if primitive == "_mlx_rope":
            if len(args) >= 5:
                return f"(self._mlx_rope_apply({args[0]}, {args[3]}, {args[4]}, traditional=bool({args[2]})), self._mlx_rope_apply({args[1]}, {args[3]}, {args[4]}, traditional=bool({args[2]})))"
            if len(args) >= 4:
                return f"self._mlx_rope_apply({args[0]}, {args[2]}, {args[3]}, traditional=bool({args[1]}))"
            return f"mx.fast.rope({args[0]}, dims={args[0]}.shape[-1], traditional=bool({args[1]}))"
        if primitive == "params_has_root":
            return f"any(k == {args[0]} or k.startswith(str({args[0]}) + '.') for k in self._flat_tensors)"
        if primitive.startswith("config_") or primitive in {"params_param"}:
            return super()._primitive_expr(primitive, node, local=local, symbols_dict=symbols_dict)
        simple = {
            "reshape": lambda: f"{args[0]}.reshape(tuple(int(x) for x in {args[1]}))",
            "arange": lambda: f"mx.arange(int({args[1]}), int({args[0]}.shape[-2] if len({args[0]}.shape) >= 3 else {args[0]}.shape[-1]), dtype=mx.int64)" if args[2] == 'None' else f"mx.arange(int({args[1]}), int({args[2]}), dtype=mx.int64)",
            "chunk": lambda: f"mx.split({args[0]}, indices_or_sections=int({args[2] if len(args) > 2 else attrs.get('parts', '1')}), axis=int({args[1] if len(args) > 1 else attrs.get('dim', '-1')}))",
            "split": lambda: f"self._split_to_sections({args[0]}, {args[2] if len(args) > 2 else attrs.get('sizes', '[]')}, axis=int({args[1] if len(args) > 1 else attrs.get('dim', '-1')}))",
            "sum": lambda: f"{args[0]}.sum(axis=int({args[1] if len(args) > 1 else '-1'}), keepdims=bool({args[2] if len(args) > 2 else 'False'}))",
            "expand": lambda: f"self._expand({args[0]}, {args[1]})",
            "permute": lambda: f"mx.transpose({args[0]}, axes=tuple(int(x) for x in {args[1]}))",
            "transpose": lambda: f"mx.swapaxes({args[0]}, int({args[1]}), int({args[2]}))",
            "unsqueeze": lambda: f"self._unsqueeze({args[0]}, {args[1]})",
            "repeat": lambda: f"mx.repeat({args[0]}, int({args[1]}), axis=(int({args[2]}) if int({args[2]}) >= 0 else int({args[2]}) + len({args[0]}.shape)))",
            "matmul": lambda: f"({args[0]} @ {args[1]})",
            "where": lambda: f"self._where({args[0]}, {args[1]}, {args[2]})",
            "where_indices": lambda: f"self._where_indices({args[0]})",
            "require": lambda: f"self._require_value({args[0]})",
            "gather": lambda: f"mx.take_along_axis({args[0]}, {args[1]}.astype(mx.int64), axis=int({args[2] if len(args) > 2 else '-1'}))",
            "scatter": lambda: f"mx.scatter({args[0]}, {args[1]}, {args[2]}, axis=int({args[3] if len(args) > 3 else '-1'}))",
            "index_add": lambda: f"self._index_add({args[0]}, {args[1]}, {args[2]}, {args[3] if len(args) > 3 else '0'})",
            "le": lambda: f"({args[0]} <= {args[1]})",
            "eq": lambda: f"self._eq({args[0]}, {args[1]})",
            "and": lambda: f"({args[0]} & {args[1]})",
            "add": lambda: f"self._binary_add({args[0]}, {args[1]})",
            "mul": lambda: f"({args[0]} * {args[1]})",
            "div": lambda: f"({args[0]} / {args[1]})",
            "pow": lambda: f"mx.power({args[0]}, {args[1]})",
            "floor": lambda: f"mx.floor({args[0]}) if isinstance({args[0]}, mx.array) else int({args[0]} // 1)",
            "sqrt": lambda: f"mx.sqrt({args[0]}) if isinstance({args[0]}, mx.array) else ({args[0]} ** 0.5)",
            "sin": lambda: f"mx.sin({args[0]}) if isinstance({args[0]}, mx.array) else __import__('math').sin(float({args[0]}))",
            "cos": lambda: f"mx.cos({args[0]}) if isinstance({args[0]}, mx.array) else __import__('math').cos(float({args[0]}))",
            "exp": lambda: f"mx.exp({args[0]}) if isinstance({args[0]}, mx.array) else __import__('math').exp(float({args[0]}))",
            "log": lambda: f"mx.log({args[0]}) if isinstance({args[0]}, mx.array) else __import__('math').log(float({args[0]}))",
            "cast": lambda: f"{args[0]}.astype(self._dtype_from_name({args[1]}) or {args[0]}.dtype)",
            "cast_like": lambda: f"{args[0]}.astype({args[1]}.dtype)",
            "dtype_value": lambda: f"(lambda _x: self._dtype_value(_x.dtype, {args[1]}))(self._value({args[0]}))",
            "cumsum": lambda: f"{args[0]}.cumsum(axis=int({args[1] if len(args) > 1 else '-1'}))",
            "empty_like": lambda: f"(lambda _x: mx.zeros(_x.shape, dtype=_x.dtype))(self._value({args[0]}))",
            "fill": lambda: f"(lambda _x: mx.full(_x.shape, {args[1]}, dtype=(self._dtype_from_name({args[2] if len(args) > 2 else 'None'}) or _x.dtype)))(self._value({args[0]}))",
            "empty": lambda: f"mx.zeros(tuple(int(x) for x in {args[1]}), dtype=(self._dtype_from_name({args[2] if len(args) > 2 else 'None'}) or {args[0]}.dtype))",
            "zeros": lambda: f"mx.zeros(tuple(int(x) for x in {args[1]}), dtype=(self._dtype_from_name({args[2] if len(args) > 2 else 'None'}) or {args[0]}.dtype))",
            "full": lambda: f"mx.full(tuple(int(x) for x in {args[1]}), {args[2]}, dtype=(self._dtype_from_name({args[3] if len(args) > 3 else 'None'}) or {args[0]}.dtype))",
            "zeros_like": lambda: f"(lambda _x: mx.zeros(_x.shape, dtype=_x.dtype))(self._value({args[0]}))",
            "activations_tanh": lambda: f"mx.tanh({args[0]})",
            "activations_silu": lambda: f"mx.sigmoid({args[0]}) * {args[0]}",
            "activations_sigmoid": lambda: f"mx.sigmoid({args[0]})",
            "activations_swiglu": lambda: f"(mx.sigmoid({args[0]}) * {args[0]} * {args[0]})",
            "l2norm": lambda: f"({args[0]}.astype(mx.float32) * mx.rsqrt(({args[0]}.astype(mx.float32) * {args[0]}.astype(mx.float32)).mean(axis=-1, keepdims=True) + float({args[1] if len(args) > 1 else '1e-6'}))).astype({args[0]}.dtype)",
            "activations_relu": lambda: f"mx.maximum({args[0]}, 0)",
            "activations_relu2": lambda: f"(mx.maximum({args[0]}, 0) * mx.maximum({args[0]}, 0))",
            "activations_gelu": lambda: f"nn.gelu({args[0]})",
            "activations_gelu_new": lambda: f"(0.5 * {args[0]} * (1.0 + mx.tanh(0.7978845608028654 * ({args[0]} + 0.044715 * {args[0]} * {args[0]} * {args[0]}))))",
            "activations_gelu_pytorch_tanh": lambda: f"(0.5 * {args[0]} * (1.0 + mx.tanh(0.7978845608028654 * ({args[0]} + 0.044715 * {args[0]} * {args[0]} * {args[0]}))))",
            "activations_gegelu": lambda: f"self._gegelu({args[0]}, {args[1] if len(args) > 1 else 'None'})",
            "activations_xielu": lambda: f"self._xielu({args[0]}, {args[1]}, {args[2]}, {args[3]}, {args[4]})",
            "list_init": lambda: "[]",
            "list_append": lambda: f"([*({args[0]} if {args[0]} is not None else []), {args[1]}])",
            "list_index": lambda: f"{args[0]}[int({args[1]})]",
            "list_length": lambda: f"(0 if {args[0]} is None else len({args[0]}))",
            "shape": lambda: f"list(self._value({args[0]}).shape)",
            "tensor_size": lambda: f"self._value({args[0]}).shape[int({args[1]})]",
        }
        if primitive == "clamp":
            min_value = args[1] if len(args) > 1 else attrs.get("min", "None")
            max_value = args[2] if len(args) > 2 else attrs.get("max", "None")
            if min_value == "None" and max_value == "None":
                return args[0]
            if min_value == "None":
                return f"mx.minimum({args[0]}, {max_value})"
            if max_value == "None":
                return f"mx.maximum({args[0]}, {min_value})"
            return f"mx.clip({args[0]}, {min_value}, {max_value})"
        if primitive in simple:
            return simple[primitive]()
        raise NotImplementedError(f"direct codegen2-mlx unsupported graph op {primitive!r}")

    @staticmethod
    def _dtype_value(dtype: Any, kind: str) -> float:
        token = str(dtype)
        if "float16" in token or "half" in token:
            values = {"min": -65504.0, "max": 65504.0, "eps": 0.0009765625, "tiny": 6.103515625e-05}
        elif "float64" in token or "double" in token:
            values = {"min": -1.7976931348623157e308, "max": 1.7976931348623157e308, "eps": 2.220446049250313e-16, "tiny": 2.2250738585072014e-308}
        else:
            values = {"min": -3.4028234663852886e38, "max": 3.4028234663852886e38, "eps": 1.1920928955078125e-07, "tiny": 1.1754943508222875e-38}
        values = {**values, "inf": float('inf'), "-inf": float('-inf')}
        return float(values[str(kind)])

    def _emit_layernorm_node(
        self,
        lines: list[str],
        node: Any,
        *,
        target: str,
        indent: int,
        local: set[str],
        symbols_dict: str,
    ) -> bool:
        if len(node.inputs) < 2:
            return False
        args = [self._operand_expr(x, local=local, symbols_dict=symbols_dict) for x in node.inputs]
        eps = (
            self._scalar_operand_expr(
                node.inputs[2],
                local=local,
                symbols_dict=symbols_dict,
                expected=(TypeFloat, TypeInt, TypeDim),
                cast="float",
            )
            if len(node.inputs) > 2
            else "1e-5"
        )
        bias_expr = (
            self._scalar_operand_expr(
                node.inputs[5],
                local=local,
                symbols_dict=symbols_dict,
                expected=(TypeBool,),
                cast="bool",
            )
            if len(node.inputs) > 5
            else "True"
        )
        bias_literal = self._literal_bool_arg(node.inputs[5]) if len(node.inputs) > 5 else True
        weight = self._param_expr_for_path(
            node.inputs[0],
            node.inputs[4] if len(node.inputs) > 4 else "weight",
            local=local,
            symbols_dict=symbols_dict,
        )
        bias_value = self._param_expr_for_path(
            node.inputs[0],
            node.inputs[6] if len(node.inputs) > 6 else "bias",
            optional=True,
            local=local,
            symbols_dict=symbols_dict,
        )
        weight_name = f"{target}__weight"
        bias_name = f"{target}__bias"
        self._add(lines, indent, f"{weight_name} = {weight}")
        self._emit_optional_param_bind(
            lines,
            target=bias_name,
            value_expr=bias_value,
            flag_expr=bias_expr,
            flag_literal=bias_literal,
            indent=indent,
        )
        op_expr = f"mx.fast.layer_norm({args[1]}, {weight_name}, {bias_name}, eps={eps})"
        if self.profile:
            self._add(lines, indent, f"{target} = self._profile_call({f'node:{target}:_layernorm'!r}, lambda: {op_expr})")
        else:
            self._add(lines, indent, f"{target} = {op_expr}")
        return True

    def _emit_linear_node(
        self,
        lines: list[str],
        node: Any,
        *,
        target: str,
        indent: int,
        local: set[str],
        symbols_dict: str,
    ) -> bool:
        return False


def emit_model_code_from_graph_ir(
    graph: GraphProgram,
    *,
    class_name: str = "AxonMlxModel",
    model_config: dict[str, Any] | None = None,
    profile: bool = False,
    emit_profile: str = "serving",
) -> str:
    """Emit a standalone MLX model module from Graph IR.

    ``emit_profile`` selects the artifact shape for the intended use:
    - ``"serving"`` (default): full inference artifact (current behavior).
    - ``"inference"``: same artifact, marked for engine-driven decode; the
      ``Session`` engine owns the decode loop, so the module stays
      forward-only by contract.
    - ``"training"``: not supported yet — raises a clear diagnostic.
    """
    if emit_profile not in {"serving", "inference", "training"}:
        raise ValueError(
            f"emit_profile must be one of 'serving', 'inference', 'training'; got {emit_profile!r}"
        )
    if emit_profile == "training":
        raise NotImplementedError(
            "codegen2-mlx emit_profile='training' is not supported yet: "
            "the compiler does not emit backward graphs. Use the torch backend "
            "or request training-profile support in a separate change."
        )
    validate_graph_program(graph)
    unsupported = non_obvious_mlx_ops(graph)
    if unsupported:
        table = mlx_op_table_markdown(graph)
        raise NotImplementedError(
            "codegen2-mlx cannot emit this Graph IR yet.\n"
            "Unsupported Graph IR ops:\n"
            f"{table}"
        )
    emitter = _DirectMlxEmitter(program=graph, class_name=class_name, profile=profile)
    body = emitter.emit()
    code = "\n".join(
        [
            "from __future__ import annotations",
            "",
            "import mlx.core as mx",
            "import mlx.nn as nn",
            "from safetensors import safe_open",
            "from synapse.axon.codegen2_common import (",
            "    compose_path as _common_compose_path,",
            "    config_value as _common_config_value,",
            "    has_config_value as _common_has_config_value,",
            "    optional_state_value as _common_optional_state_value,",
            "    render_path as _common_render_path,",
            "    required_state_value as _common_required_state_value,",
            "    require_value as _common_require_value,",
            ")",
            "",
            f"_MODEL_CONFIG = {model_config!r}",
            f'_EMIT_PROFILE = {emit_profile!r}',
            "",
            "@mx.compile",
            "def _rope_rotate_half(x, sin, cos):",
            '    """Positions.rope_apply_factors (non-interleaved): x * cos + rotate_half(x) * sin."""',
            "    half = x.shape[-1] // 2",
            "    rotated = mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)",
            "    return (x * cos + rotated * sin).astype(x.dtype)",
            "",
            "@mx.compile",
            "def _rope_rotate_interleaved(x, sin, cos):",
            '    """Positions.rope_apply_factors (interleaved): each (even, odd) pair becomes (-odd, even)."""',
            "    pairs = x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2)",
            "    rotated = mx.stack([-pairs[..., 1], pairs[..., 0]], axis=-1).reshape(x.shape)",
            "    return (x * cos + rotated * sin).astype(x.dtype)",
            "",
            "import functools as _functools",
            "import numpy as _np",
            "",
            "# Band attention: queries sit at the last Q of K key positions. Below this many",
            "# queries the dense masked kernel is as fast as the blocked one.",
            "_BAND_BLOCKED_MIN_LENGTH = 512",
            "",
            "def _band_mask(Q, K, window, causal, pad):",
            '    """The band keep mask: None when it keeps every key, "causal" when it is exactly MLX\'s',
            "    causal mask, else a boolean (B or 1, 1, Q, K) mask. Causal windows keep the `window` keys",
            '    ending at the query, bidirectional ones keys within `window` of it."""',
            "    need_causal = causal and Q > 1",
            "    need_window = window is not None and (K > window if causal else K - 1 > window)",
            "    if pad is None and not need_window:",
            "        if not need_causal:",
            "            return None",
            "        if Q == K:",
            "            return 'causal'",
            "    keep = _band_keep(Q, K, window if need_window else None, causal, need_causal)",
            "    return keep if pad is None else keep & pad[:, None, None, :]",
            "",
            "@_functools.lru_cache(maxsize=32)",
            "def _band_keep(Q, K, window, causal, upper):",
            '    """The (1, 1, Q, K) band without padding, a constant per shape built once (on the host):',
            '    keys at or before the query when `upper`, within `window` of it (causal or bidirectional)."""',
            "    rows = _np.arange(K - Q, K)[:, None]",
            "    cols = _np.arange(K)[None, :]",
            "    keep = _np.ones((Q, K), dtype=bool)",
            "    if upper:",
            "        keep &= cols <= rows",
            "    if window is not None:",
            "        keep &= (cols > rows - window) if causal else (_np.abs(rows - cols) <= window)",
            "    return mx.array(keep[None, None])",
            "",
            "def _sdpa_band_blocked(q, k, v, pad, window, causal, scale):",
            '    """Windowed self-attention (Q == K) in O(length * window): queries in blocks of `window`,',
            "    each against the contiguous span of keys its rows can reach (a strided view of the padded",
            "    keys), with the same band and padding mask inside the span as the dense mask. Equal to the",
            '    dense masked attention up to summation order."""',
            "    B, H, L, D = q.shape",
            "    block = window",
            "    n = -(-L // block)",
            "    padded = n * block",
            "    left = window - 1 if causal else window",
            "    right = padded - L + (0 if causal else window)",
            "    span = block + left + (0 if causal else window)",
            "    total = left + L + right",
            "    k_pos = mx.arange(n)[:, None] * block - left + mx.arange(span)[None, :]",
            "    q_pos = mx.arange(n)[:, None] * block + mx.arange(block)[None, :]",
            "    rel = k_pos[:, None, :] - q_pos[:, :, None]",
            "    keep = ((rel <= 0) & (rel > -window)) if causal else (mx.abs(rel) <= window)",
            "    keep = keep & ((k_pos >= 0) & (k_pos < L))[:, None, :]",
            "    if pad is None:",
            "        mask = keep[None]",
            "    else:",
            "        key_ok = mx.take(mx.pad(pad, [(0, 0), (left, right)]), (k_pos + left).reshape(-1), axis=1)",
            "        mask = keep[None, None] & key_ok.reshape(B, 1, n, 1, span)",
            "        mask = mx.broadcast_to(mask, (B, H, n, block, span)).reshape(B * H, n, block, span)",
            "",
            "    def windows(x):",
            "        x = mx.pad(x, [(0, 0), (0, 0), (left, right), (0, 0)])",
            "        d = x.shape[-1]",
            "        return mx.as_strided(x, (B * H, n, span, d), (total * d, block * d, d, 1))",
            "",
            "    qb = mx.pad(q, [(0, 0), (0, 0), (0, padded - L), (0, 0)]).reshape(B * H, n, block, D)",
            "    out = mx.fast.scaled_dot_product_attention(qb, windows(k), windows(v), scale=scale, mask=mask)",
            "    return out.reshape(B, H, padded, out.shape[-1])[:, :, :L]",
            "",
            "class _KVCache:",
            '    """Pre-allocated KV cache buffer — O(n) vs O(n²) for concatenate."""',
            "    step = 256",
            "    def __init__(self):",
            "        self.keys = None",
            "        self.values = None",
            "        self.offset = 0",
            "        self._k_view = None",
            "        self._v_view = None",
            "    def update_and_fetch(self, keys, values):",
            "        prev = self.offset",
            "        if self.keys is None or (prev + keys.shape[2]) > self.keys.shape[2]:",
            "            B, n_kv_heads, _, k_head_dim = keys.shape",
            "            v_head_dim = values.shape[3]",
            "            n_steps = (self.step + keys.shape[2] - 1) // self.step",
            "            k_shape = (B, n_kv_heads, n_steps * self.step, k_head_dim)",
            "            v_shape = (B, n_kv_heads, n_steps * self.step, v_head_dim)",
            "            new_k = mx.zeros(k_shape, keys.dtype)",
            "            new_v = mx.zeros(v_shape, values.dtype)",
            "            if self.keys is not None:",
            "                if prev % self.step != 0:",
            "                    self.keys = self.keys[..., :prev, :]",
            "                    self.values = self.values[..., :prev, :]",
            "                self.keys = mx.concatenate([self.keys, new_k], axis=2)",
            "                self.values = mx.concatenate([self.values, new_v], axis=2)",
            "            else:",
            "                self.keys, self.values = new_k, new_v",
            "        self.offset += keys.shape[2]",
            "        self.keys[..., prev:self.offset, :] = keys",
            "        self.values[..., prev:self.offset, :] = values",
            "        self._k_view = self.keys[..., :self.offset, :]",
            "        self._v_view = self.values[..., :self.offset, :]",
            "        return self._k_view, self._v_view",
            "    def __getitem__(self, idx):",
            "        if idx == 0: return self._k_view",
            "        if idx == 1: return self._v_view",
            "        raise IndexError(idx)",
            "",
            "def _kv_cache_update(past, k, v):",
            '    """Stateful Cache.update: append to the layer\'s _KVCache. A plain (k, v) pair (from a pass',
            '    without the stateful cache, such as a compiled prefill) seeds a new buffer."""',
            "    if not isinstance(past, _KVCache):",
            "        seed, past = past, _KVCache()",
            "        if seed is not None:",
            "            past.update_and_fetch(seed[0], seed[1])",
            "    keys, values = past.update_and_fetch(k, v)",
            "    return keys, values, past",
            "",
            "def _rolling_kv_cache_update(past, k, v, keep):",
            '    """Stateful Cache.update_keep: as _kv_cache_update, with a _RollingKVCache of `keep` keys."""',
            "    if not isinstance(past, _RollingKVCache):",
            "        seed, past = past, _RollingKVCache(keep)",
            "        if seed is not None:",
            "            past.update_and_fetch(seed[0], seed[1])",
            "    keys, values = past.update_and_fetch(k, v)",
            "    return keys, values, past",
            "",
            "class _RollingKVCache:",
            '    """KV cache of a layer that attends at most `keep` keys back (Cache.update_keep)."""',
            "    def __init__(self, keep):",
            "        self.keep = keep",
            "        self.keys = None",
            "        self.values = None",
            "    def update_and_fetch(self, keys, values):",
            "        if self.keys is not None:",
            "            keys = mx.concatenate([self.keys, keys], axis=2)",
            "            values = mx.concatenate([self.values, values], axis=2)",
            "        start = max(keys.shape[2] - self.keep, 0)",
            "        self.keys, self.values = keys[:, :, start:], values[:, :, start:]",
            "        return keys, values",
            "    def __getitem__(self, idx):",
            "        if idx == 0: return self.keys",
            "        if idx == 1: return self.values",
            "        raise IndexError(idx)",
            "",
            "def _wrap_kv_cache(new_kv):",
            '    """Convert concatenate-based cache to _KVCache objects."""',
            "    if new_kv is None:",
            "        return None",
            "    caches = []",
            "    for layer_cache in new_kv:",
            "        if layer_cache is None:",
            "            caches.append(None)",
            "            continue",
            "        if isinstance(layer_cache, _RollingKVCache):",
            "            caches.append(layer_cache)",
            "            continue",
            "        k, v = layer_cache[0], layer_cache[1]",
            "        kvc = _KVCache()",
            "        kvc.update_and_fetch(k, v)",
            "        caches.append(kvc)",
            "    return caches",
            "",
            "def _unwrap_kv_cache(kv):",
            '    """Convert _KVCache objects to plain tuples for mx.compile."""',
            "    if kv is None:",
            "        return None",
            "    result = []",
            "    for layer in kv:",
            "        if layer is None:",
            "            result.append(None)",
            "        elif isinstance(layer, _KVCache):",
            "            result.append((layer._k_view, layer._v_view))",
            "        elif isinstance(layer, _RollingKVCache):",
            "            result.append((layer.keys, layer.values))",
            "        else:",
            "            result.append(layer)",
            "    return result",
            "",
            body,
        ]
    )
    return _inject_compiled_helpers(code)


def torch_state_dict_to_mlx(state_dict: dict[str, Any]) -> dict[str, Any]:
    import mlx.core as mx
    import torch

    return {k: mx.array(v.numpy()) if isinstance(v, torch.Tensor) else v for k, v in state_dict.items()}


OBVIOUS_MLX_PRIMITIVES = SUPPORTED_MLX_PRIMITIVES

__all__ = [
    "NON_OBVIOUS_MLX_OPS",
    "OBVIOUS_MLX_PRIMITIVES",
    "SHARED_COMMON_PRIMITIVES",
    "SUPPORTED_MLX_PRIMITIVES",
    "MlxUnsupportedOp",
    "emit_model_code_from_graph_ir",
    "non_obvious_mlx_ops",
    "mlx_op_table_markdown",
    "torch_state_dict_to_mlx",
]
