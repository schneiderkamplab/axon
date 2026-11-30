# Serving emission coverage

Status: active topic. Last confirmed: 2026-11-30 (commit `57a533a`).

The paged serving pipeline has two distinct gates that a 280-model matrix can
measure. Confusing them produces phantom regressions:

- **Compile stage**: `optimize_graph_program` with the backend's paged
  intrinsics succeeds (matrix said 78 on the permissive line).
- **Emission stage**: `lower_graph_for_serving` additionally transforms the
  graph into the fleet runner's artifact shape (cache threading stripped,
  layer index threaded to paged sites). This was 14 on the same tree.

Always compare like stage against like stage.

## Failure-class taxonomy (2026-11-30 census of 266 failing rows)

Honest rejects (~182) — the model cannot run a causal paged decode profile:

| Class | Count | Meaning |
| --- | --- | --- |
| banded | 79 | attention binds a non-null sliding window (Apertus, gemma-2/3) — honest band reject |
| scale | 47 | non-default attention scale the paged intrinsic cannot express (bloom, deberta) |
| mixed-enc | 32 | mixes causal and bidirectional attention (bart, marian, t5-style) |
| trace | 24 | could not trace K/V through the block (albert, bert encoder loops) |
| nopaged | 7 | no paged attention sites after rewrite (ModernBERT, mamba-style) |

Actionable transform blockers (~84) — serving-transform work can lift them:

| Class | Count | Status 2026-11-30 |
| --- | --- | --- |
| multi-position_ids | 14 | open (generic-cohere, GLM-4) |
| loop-assumption | 9 | open ("exactly one layer loop" — deepseek-v1, glm4-moe, SmolLM-1.7B) |
| initial_prune | 19 | **fixed** — was a type-refresh bug, not a shape limit |
| inlined-block `{i}` | ~24 | **fixed** (pleias, llama2 named, mistral family) |
| first-output-ref | 3 | open (Qwen2.5-14B, Qwen3-14B) |
| HRM nested loops, misc | ~5 | open |

## Durable lessons

1. **`Tensor.where` unifies operand dims at the definition level.** A builtin
   whose declared return type disagrees with its condition's shape must
   expand the condition explicitly (`Tensor.expand`) before the `where`;
   otherwise symbolic dims fuse and the flattened signature silently encodes
   the fused type, surfacing later as an `initial_prune` invalid-graph error
   far from the cause. (Source: `Attention.mask_to_additive_for_input`.)
2. **Path templates are uses.** GraphPath `{placeholder}` templates resolve
   against the module scope at validation time, so anything counting formal
   uses (`_used_formal_names`) must count template names too — otherwise an
   inlined block loses the loop-index formal and validation fails with
   `path template uses undefined value 'i'`.
3. **Inlined paged sites take the layer index from the loop variable.** When
   the block module is inlined into the loop step there is no block call to
   bind a fresh `layer_idx` formal; `_transform_loop_step` appends the loop
   variable directly to those sites instead.
4. **A crash can mask an honest reject.** gemma-2/3's prune crash hid their
   true diagnosis (banded sliding window). Fix crashes before classifying
   coverage; a failure-class census is only trustworthy when each row fails
   for its *own* reason.

## Backend scope (all backends, per user policy)

The matrix numbers above measure the **torch** paged profile — the only
serving profile in the tree today (jax has no serving profile yet; mlx has a
separate serving path by design). The fixes themselves are backend-neutral by
construction and must stay that way:

- `Attention.mask_to_additive_for_input` is a shared builtin (used by 224
  artifacts across every backend's artifacts).
- The inlined-block fixes live in `codegen2_common/serving.py` — the serving
  transform shared by all codegen2 backends, not a torch layer.
- Remaining blocker classes (multi-position_ids, loop-assumption,
  first-output-ref, nopaged, HRM nested loops) get fixed as typed graph-IR
  structure rules in the same shared transform; per-backend kernels stay
  behind the explicit opt-in intrinsic dispatch.
- When a jax (or other) serving profile lands, it should reuse these
  graph-level fixes and the emission matrix should be re-run **per profile**
  so coverage is measured, not assumed.

Fixes live in commit `57a533a` with pinning tests in
`tests/test_serving_inlined_block.py`; run record in `wiki/log.md`
(2026-11-30 entry). Parity gates for the changed builtin and the new
inlined-block path: Qwen2.5-0.5B, Llama-3.2-1B, Pleias-Pico (all exact match
vs eager).
