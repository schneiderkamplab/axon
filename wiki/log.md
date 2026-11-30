
# Log

Episodic working notes. One entry per investigation; durable conclusions move to
topic pages and are linked from here.

## 2026-11-22 — `__mlx_rope` is now opt-in-only; torch-emitter Core ML blockers fixed

- `synapse/axon/graph_ir/optimize.py`: `__mlx_rope` joined
  `__torch_paged_attention` in `_OPT_IN_ONLY_BACKEND_INTRINSICS`. Rationale:
  it emits per-instance frequency-table caches and decode-offset machinery
  that are only correct under serving execution, so it must never ride an
  "all fast-paths" default grant. The remaining MLX intrinsics are stateless
  function rewrites and stay default-granted. (ANE spike context: this is
  the serving-specific-intrinsic flag-gating decision, recorded here as
  promised; see `wiki/ane-backend.md` for the Tier-2 NO-GO that followed.)
- `synapse/axon/codegen2_torch/core.py` — three Core ML conversion blockers
  addressed while regression-testing the bool-gather fix: bool gathers
  (fixed via `_gather` uint8+cast), `topk sorted=True` coercion (same
  rationale as tinygrad's `_topk`), and grouped-expert `mm(out=…)` replaced
  with slice assignment (traced `out=` becomes a third mm input the
  frontend rejects). Torch-native parity vs HF bf16 unchanged line-for-line
  after all three (`log/ane-spike/torch-parity-regression2.log`); the next
  blocker is a rank-6 reshape platform limit (open, Tier-2 territory,
  NO-GO-gated — details in `wiki/ane-backend.md`).
- `log/ane-spike/` evening addition — ANE residency diagnostics: the
  compute-plan tool verified against canary controls; mimir mlprogram
  0/12,141 ANE ops; classic `neuralnetwork` canary 20/21 layers on the
  ANE → the NN format is the ANE highway on this stack. Torch backend now
  emits `F.rms_norm` (ANE-aware converter decomposition; parity unchanged).
  Full details + next gates in `wiki/ane-backend.md`.

## 2026-11-20 — privacy-filter serving: `/v1/classify` end-to-end (python)

Goal: serve `openai/privacy-filter` (gpt-oss-style bidirectional token
classifier, 33 BIOES labels over 8 categories) through the Python server.
User-approved on the decision page: (1) land the codegen2-mlx rope fix +
regression gate, (2) classify route in the Python server with model-kind
dispatch, (3) constrained Viterbi decoding in the served path. Confidence:
high — every claim below is gated or probe-verified today.

- **Rope fix landed and gated** (`synapse/axon/codegen2_mlx/core.py`
  `_mlx_rope_apply`): inv_freq recovery must use stride-2 (`sin[0,0,1,::2]`)
  for interleaved/traditional tables (each frequency duplicated adjacently),
  stride-1 `:half` stays NeoX; same stride split in the S==1 offset path.
  Second bug caught before landing the gate: yarn mscale was recovered as
  `cos[0,0,0,0]`, only valid at position 0 — decode-time single-row tables
  are built at position p. Replaced with amplitude form
  `sqrt(sin²+cos²)` (yarn builders scale both sin and cos by
  attention_factor, tables fp32 ⇒ amplitude = mscale at any row;
  position-independent). Offset recovery verified truncation-safe (max
  ratio = p + tiny slack, p ∈ {1,5,37,100,255}). Gate:
  `tests/test_codegen2_mlx_rope_apply.py` (6 tests; synthetic
  `GraphOp("__mlx_rope")` — double underscore, normalization strips one for
  both the gate and the emitter branch — → emit → exec → forward vs manual
  rotation). End-to-end parity unchanged after the amplitude change: v0/v1/v3
  0/60 short, 4/483 long (same near-ties), perf-neutral (82.9→82.1 ms S=512).
- **Classify module** (`server/classify.py`): `is_token_classifier` dispatch
  is generic metadata reading — `id2label` with >1 entry marks a token
  classifier, `*ForTokenClassification` architecture as fallback; no
  model-family string checks anywhere. `constrained_viterbi_decode`: generic
  BIOES linear-chain DP (numpy) with start/transition/end terms; the six
  calibration biases apply to transitions only, not the start term
  (validated against the model card's wording): `background_stay`=O→O,
  `background_to_start`=O→B/S, `end_to_background`=E/S→O,
  `end_to_start`=E/S→B/S, `inside_to_continue`=B/I→I, `inside_to_end`=B/I→E.
  `group_entities`: char spans via tokenizer offset_mapping, stray I/E
  salvage. `ClassifySession`: same compiled artifact forward-only, warmup,
  per-text forward under a lock, `decoder`=`viterbi`|`argmax`, optional
  `max_length`; dtype follows the checkpoint's declared `dtype` (bfloat16),
  not the engine's float16 default. Server wiring (`server/server.py`):
  `kind` on `_ServeState`, `/v1/classify`, mutual 400s naming the right
  route, `/health`+`/v1/models` report `task`, fleet rejects classifiers
  with a clear error. Unit gates: `server/tests/test_classify_decoder.py` +
  `server/tests/test_serving_classify.py` (12/12, incl. an HTTP-routing test
  over fakes on an ephemeral port, mlx-free). En-route catch: the Viterbi DP
  gather was row/col-swapped (`candidates[np.arange(count), bp]` →
  `candidates[bp, np.arange(count)]`) — the all-O flattening symptom in the
  unit tests pinned it.
- **Loading bug 1 — MLX `__setattr__` trap in the emitted template** (this
  was the `/v1/classify` 500: `_embedding() missing 1 required positional
  argument 'ids'`): the emitted `load_state_dict` installs shadow modules
  (`self._embedding = nn.Embedding(...)`) that make one-argument call sites
  resolve. `nn.Module` subclasses `dict`, so a module value always takes the
  container branch of `Module.__setattr__`; when the name only exists as a
  class attribute (the always-emitted `_embedding` helper method), its
  stale-attr guard `delattr`s that name and raises AttributeError. The
  harnesses always drove these classes with a `__setattr__` fallback patch,
  so the trap only surfaced on the server's direct construction. Fixed in
  the emitter template: `_bind_static_module` helper (setattr →
  `object.__setattr__` on AttributeError); a container entry could not
  shadow a class method anyway (normal lookup finds methods before
  `__getattr__`), so the instance attribute is the only binding that
  satisfies the call sites. Gate:
  `tests/test_codegen2_mlx_static_module_binding.py` — synthetic static-
  embedding graph (constant `GraphPath("embedding")` input → collector
  registers the static op → emitter emits the one-arg call), unpatched
  `from_state_dict` + one-arg forward; plus the no-shadow case keeps the
  two-arg helper bound. Parity re-verified after the template change
  (v0/v1/v3 identical to pre-change).
- **Loading bug 2 — checkpoint key naming**: `generic-privacy-filter.axon`
  binds gpt-oss-derived opf paths (`embedding.weight`, `block.N.attn.qkv.*`,
  `norm.scale`, `unembedding.weight`) while the HF checkpoint ships raw HF
  names (`model.embed_tokens.weight`, separate q/k/v projections,
  `score.weight`). The rename+concat mapping lives (correctly) in the
  model-specific harness `scripts/stream_privacy_filter_axon.py`
  (`_convert_hf_to_opf_state_dict`). Resolution: materialize once —
  `scripts/materialize_privacy_filter_opf.py` writes
  `models/privacy-filter/opf/` (opf-keyed bf16 safetensors + copied
  config/tokenizer/calibration; the `bifrost_v05` self-contained variant-dir
  pattern) — and the server stays fully generic (no model-specific code in
  `server/`). Re-run the script after replacing the HF download.
- **Compile-settings parity** *(superseded 2026-11-21 — see the flag-correction
  addendum below: the ad-hoc `ClassifySession` pin was removed and the bare-grant
  gating fixed; the loader defaults now reproduce this artifact exactly)*: the
  loader defaults
  (`MLX_INTRINSICS_SPEC = "codegen2-mlx:__mlx_sdpa,__mlx_rope"` +
  `optimize_safe_flat_typed_axon_file`) emit a *different artifact* than the
  parity-tested harness pipeline (full `codegen2-mlx` intrinsics, no AST
  optimization): restricted spec leaves gegelu/MoE unfused with extra
  `_def_*` bodies, and was never parity-verified for this model.
  `ClassifySession.from_axon` now pins `optimize_ast=False,
  backend_intrinsics="codegen2-mlx"`; the resulting server artifact is
  **bit-identical** to the stream artifact (max|Δ|=0.0 on a probe input).
- **End-to-end** (`log/probe-serve-classify.py`, server + materialized
  checkpoint): `/health` ✓, `/v1/models` task=token-classification ✓,
  `/v1/completions` rejected 400 ✓; argmax vs HF bf16: 0/60 short, 4/483
  long (same near-ties as the parity probe), 0/12 clean; viterbi groups the
  expected entities and recovers the full `55102` account number where raw
  argmax broke the span at `551`; latency 227 ms viterbi / 584 ms argmax
  (first batch includes fast-path compile warmup) for 3 texts / 555 tokens.
  Probe gotchas that cost time: raw emitted-array outputs are `[1,S,V]`
  (index `[0]` twice), and a 1-token sequence can never take a transition
  bias (test expectation, not a bug).
- **Pre-existing failure flagged, out of scope**:
  `tests/test_axon_graph_ir.py::test_codegen2_mlx_materializes_final_logits_bias_flat_alias`
  fails at clean HEAD (verified in a throwaway worktree at `dc0077e`):
  a `_linear` node with a bare `GraphPath` as `inputs[0]` loses the base in
  `_compose_path` (`@weight` used raw → KeyError). Emit-pipeline operand
  rendering gap, unrelated to today's changes; needs its own investigation.

### Addendum 2026-11-21 — serving-intrinsics flag correction (supersedes the compile-settings bullet above)

- User directive: intrinsics that do not work for both training and inference
  must only be grantable through the named-spec flag, never the bare target
  grant. Evidence gathered: `__mlx_rope` is the only serving-only MLX
  intrinsic — its emitted code owns per-instance state
  (`_rope_freqs`/`_rope_inv_freqs`/`_rope_cached_sin`/`_rope_cached_off`,
  first-call table freeze) and the S==1 decode-offset machinery. The other
  seven (`__mlx_sdpa`, `__mlx_rmsnorm_scaled`, `__mlx_swiglu_activation`,
  `__mlx_gegelu_activation`, `__mlx_expert_swiglu_ffn`,
  `__mlx_expert_packed_swiglu_ffn`, `__mlx_weighted_topk_sum`) are stateless
  function rewrites (three share the torch-target rewrites verbatim) and stay
  in the bare grant. `__jax_rope` has no lowering at all in codegen2_jax, so
  there is no serving-only state to protect there; set membership unchanged.
- Change: `__mlx_rope` added to `_OPT_IN_ONLY_BACKEND_INTRINSICS`
  (`synapse/axon/graph_ir/optimize.py`) — a bare `codegen2-mlx` now grants
  seven, and rope is granted only when named. `server/loading.py::
  MLX_INTRINSICS_SPEC` names the full serving set (all eight) explicitly;
  `ClassifySession.from_axon`'s ad-hoc pin
  (`optimize_ast=False, backend_intrinsics="codegen2-mlx"`) removed — loader
  defaults now carry the parity artifact. `scripts/stream_privacy_filter_axon.py`,
  `bench_mlx_privacy_filter.py`, `viz_privacy_filter.py` moved off the bare
  spec onto the named one (imported from `server.loading`, so the spec has
  one home).
- Evidence: `log/probe-intrinsics-grant-parity.py` — named-full+noast sha
  `1d22937fe92f9b7a` matches the pre-change artifact byte-for-byte (the spec
  extension is artifact-preserving); `optimize_ast` has no effect on the
  emitted artifact for this checkpoint; post-change bare grant emits a
  different, rope-less artifact (163,634 B vs 115,749 B — generic rope
  lowering is far larger); the former loader two-name spec emitted 123,325 B
  (fusions left ungranted — recorded as history).
- Gates: new policy guard `tests/test_backend_intrinsic_grants.py` (10
  tests); rope gate 6/6; static-binding gate 2/2; server suite 93/93; mlx
  subset green except the pre-existing final_logits_bias failure above;
  parity probe re-run identical (v3 4/483, same four positions); serve probe
  end-to-end pass (argmax 0/60, 4/483, 0/12; viterbi recovers `55102`;
  303 ms for 3 texts / 555 tokens through the loader-default path).


## 2026-11-23 — classify fast path: gather_mm MoE routing (4.6× end-to-end)

- User picked (A) classify fast path, (B) Bifrost decode kernels, (C) batched
  prefill — sequenced A → B → C so GPU-heavy measurement campaigns don't
  contaminate each other's timings.
- **Profile** (`log/probe-classify-profile.py`): the classify forward was
  97% Python-side — 28 ms fixed at S=12 (GPU only 2.5 ms), 98 ms at S=483
  (GPU 10 ms). Root cause: the artifact is MoE (8 layers × **128 experts,
  top-4**, hidden 640) and `_expert_linear` routed on the host: sort →
  `mx.eval` + `.tolist()` → Python loop, i.e. **16 GPU syncs per forward**
  plus generic per-node Python dispatch. The emitted `_compiled_fn`
  fast-path hook was dead (never set), and `mx.compile` of the raw artifact
  fails on the in-graph eval.
- **Fix** (`synapse/axon/codegen2_mlx/core.py`, approved via direction
  choice): `_expert_linear` now emits `mx.gather_mm`-based grouped GEMM —
  pairs sorted by expert with `mx.argsort` (pure MLX), gathered as
  `[N,1,D]×[E,D,D']` with `sorted_indices=True`, unsorted, bias gathered
  per pair. Eval-free → compile-compatible; no host routing. Validated
  first on-machine: bf16 gather_mm supported; unsorted reads the expert
  weight per pair (3.2 GB ⇒ 8.1 ms at S=483) while `sorted_indices=True`
  dedupes (2.2 ms, bit-identical to unsorted).
- **Results** (steady, same machine): classify request totals
  31.4/56.0/111.8 ms → **6.3/11.1/48.9 ms** (S=12/60/483) — 2.3–5×; the
  serve probe end-to-end went 303 → **66 ms** for 3 texts/555 tokens
  (4.6×), decomposing exactly as the per-phase profile predicts.
  Forward dispatch is now ~1 ms; the path is GPU-bound.
- **Parity held**: probe-pf-variants re-run — short 0/60, long 4/483 at the
  same four near-tie positions; server suite 93/93; focused gates 18/18.
  The probe now re-emits the v3 stream artifact when missing and skips the
  historical v0/v1 variants whose /tmp artifacts were wiped.
- **mx.compile after the fix: dead end, recorded** — steady ≈ uncompiled
  (dispatch already ~1 ms), first call 0.5–3 s *per new sequence length*,
  `shapeless=True` crashes (`Slice cannot infer output shapes`), and it
  shifts logits by up to Δ=4.75 (near-tie parity would need re-establishing).
  The uncompiled gather_mm artifact is the endpoint.
- **RESOLVED 2026-11-24 — not a bug: shape-dependent kernel numerics.**
  `probe-batch-shape-parity.py` discriminator matrix: same-shape rerun B=1
  is bit-exact (0.000000); B=3 of the *same text, zero padding* reproduces
  max|Δ|=4.125 exactly (B=2 gives 4.250 — not monotonic in B); identical
  rows within one batch are bit-exact. The artifact's S>1 attention builds
  masks from positions only (`banded_mask_for_input` is dead code), which is
  mathematically safe for pad-right batching — the delta is MLX GEMM
  tiling/accumulation order changing with the M dimension (B·S), amplified
  through 8 bf16 layers onto logits (scale ~28). Label impact measured
  (`probe-batch-label-impact.py`): argmax and Viterbi paths identical on
  all three probe rows — batching is numerically safe for classify labels.
  We still serve [1,S] because batching is *slower* post-gather_mm (125 vs
  59 ms). Same mechanism explains the Bifrost fp16 stepwise-vs-batched
  prefill flips (11/24): execution-shape contract, not a KV-dtype bug.


## 2026-11-24 — batch divergence root-caused; C = order-preserving batched prefill

- **Batch divergence root cause (supersedes "latent bug" framing):** pure
  shape-dependent kernel numerics. Discriminator matrix
  (`probe-batch-shape-parity.py`): same-shape rerun bit-exact; B=3 same-text
  zero-padding reproduces Δ=4.125 exactly (B=2 → 4.250, not monotonic);
  identical rows within a batch bit-exact. MLX GEMM tiling changes with the
  M dimension; bf16 rounding diffs amplify through depth. Label impact zero
  (`probe-batch-label-impact.py`: argmax + Viterbi identical on all rows).
  The artifact's S>1 masks are position-based and pad-right-safe;
  `banded_mask_for_input` is dead code.
- **Deeper finding:** the server's batched prefill (`backend.forward`,
  plain MLX ops incl. SDPA) is a *different op set* than the engine/reference
  step (q4 gemv family + fattn r4) — the 11/24 `probe_prefill_parity.py`
  flips are server-vs-engine op-set differences, not a KV-dtype issue.
- **Decision (user direction: keep the compiler fully general):** C proceeds
  as **order-preserving batched prefill** — no reference re-anchor. Build
  M=S prefill kernels whose per-output accumulation order matches the M=1
  decode kernels exactly (q4 GEMM mirroring the gemv group-loop; attention
  reuses fattn r4 per query row, which is bitwise-identical given written
  KV; elementwise/rope/norm are order-free). Then batched ≡ stepwise
  bitwise *by construction*: `gen_ref.py` and `tests/generate` stay valid
  unchanged, and the engine gains ~0.47 s/request (prefill stops paying
  full decode-step cost per prompt token; 28 tokens × ~16.7 ms today).
  New Rust self-consistency gate: batched-prefill KV + last logits ==
  stepwise-prefill KV + last logits, bitwise.
- First milestone: Python-side prototype of the M=S q4 GEMM in
  `kernel_qgemv.py` style, bitwise A/B vs the gemv kernels on Bifrost
  shapes, before any Rust port.

## 2026-11-25 — Phase 1 gate PASS: order-preserving M=S q4 GEMM

- `log/bifrost-mlx/kernel_qgemm.py`: v6/v6r/v7b/v8a M=S siblings derived
  MECHANICALLY from the `_V*_SOURCE` strings by counted string surgery
  (insert `mrow` from grid.y + row-base offsets; assert every replacement
  count). `probe_qgemm_order.py`: on real Bifrost packs (gqkv 6144×1536,
  o 1536×1536, down 1536×4096, lm_head 262144×1536), batched output is
  **bitwise identical** to the per-row M=1 kernel loop at every
  M ∈ {1, 2, 28, 128, 512} — all variants PASS. Steady-state timing favors
  batched throughout (o_proj M=512: 20.7 → 2.6 ms; gqkv: 14.1 → 7.6 ms;
  first-call rows are kernel-compile artifacts).
- **The v7b `x_shape[0]` quirk**: the fused-rms gemv reads its row length
  from x's shape — harmless for 1D decode inputs, silently wrong for 2D
  batched inputs (denominator becomes M). The derivation rewrites it to
  `x_shape[1]` with a counted assert. This is the exact failure class the
  mechanical-derivation + bitwise-gate approach exists to catch — a hand
  Rust port could have shipped it invisibly.

## 2026-11-25 — Cross-model response parsers: design agreed

- User decisions (via decision page): **explicit config keys** for the
  parser spec (`config.json` → `reasoning_parser` / `tool_call_parser`,
  absent = raw passthrough, no auto-detection); first pass covers
  `think`, `hermes`, `harmony` **plus the gemma-4 pair** (user note:
  HRM-Mimir and Bifrost need the gemma-4 chat template, so serving them
  with thinking/tools needs `gemma4_thought` + `gemma4_calls` from day
  one). Design page: `wiki/response-parsers.md`.
- Facts established while writing the design:
  - Bifrost's `tokenizer_config.json` declares **zero special tokens** —
    every marker (`<|turn>`, `<|channel>thought`, `<|tool_call>call:`) is
    plain text split arbitrarily across BPE tokens. Parsing must therefore
    be text-based with holdback; no token-id dispatch exists for this
    family (harmony's single-token specials still go through the same
    text matcher for uniformity).
  - The current `rust/.../chat_template.rs` is a hand-port of the gemma-4
    template (`models/hrm_text/bifrost_v05/chat_template.jinja`) — this is
    what "needs gemma 4 chattemplate" refers to; minijinja at R1 makes it
    generic, gemma-4 family first.
  - The gemma-4 template's `strip_thinking` + `reasoning`/`reasoning_content`
    re-injection defines the multi-turn contract the parser must keep
    round-trip-consistent (vector-tested).
- Server today: raw text deltas only — no `reasoning_content`, no
  `tool_calls` anywhere in `server/`. The parser layer is new surface;
  Python reference first (`server/response_parsers.py` + shared JSON
  vectors), Rust port second with a parity gate.
- **Step 1 landed (same day)**: `server/response_parsers.py` —
  `MarkerSegmenter` (earliest-match + longest-suffix holdback), event
  dataclasses, OpenAI mapping helpers, `ParserSpec`; `ThinkReasoningParser`
  on top. Vectors: `server/tests/parsers/vectors/think.json`, 11 cases with
  markers split at hostile boundaries (`\u003c` JSON escapes keep the
  marker bytes exact) plus a chunking-invariance property test. Wired into
  the chat surface default-off: SSE deltas and the non-stream message route
  through the parser when `--reasoning-parser` is set; `/v1/completions`
  keeps raw completion semantics. 103/103 server tests pass. One contract
  refinement fell out of implementation: think requires the OPEN tag to
  classify reasoning — text streamed before a close-without-open cannot be
  retroactively reclassified, so R1-style bare reasoning needs its own
  `deepseek` format (deferred).
- **Step 2 landed (same day)**: tool parsers + the gemma-4 pair + combo
  wiring. `server/response_parsers.py` now has a generalized
  `_ToggleReasoningParser` (think + `gemma4_thought` subclasses; gemma-4
  open stays bare, framing newlines consumed by close marker
  `\n<channel|>` + one-shot leading-newline trim), and two tool machines,
  each owning its own marker segmenter and routing body text to the
  reasoning parser (combo = composition in stream order, not two parsers
  racing): `_HermesToolMachine` (head buffered until the `"arguments"` key
  + colon completes so the name is extractable; args streamed by
  string/escape-aware brace counting; scalar fallback) and
  `_Gemma4ToolMachine` (template-exact `<|tool_call>call:NAME{args}`; args
  streamed raw incl. outer braces; the `<|"|>` quote token toggles string
  state so braces inside quoted values stay literal). Vectors:
  `hermes.json` (8 cases), `combo_think_hermes.json` (2), `gemma4.json`
  (7) — 109/109 server tests, ruff clean.
- The gemma4 vector caught a real design bug before it shipped: when the
  tool machine removes a block from the text stream, the reasoning
  parser's held marker-prefix never resolves (its continuation became
  block interior), so a held `\n` that could open `\n<channel|>` would
  merge across the removed block. Fix: block-boundary flush —
  `MarkerSegmenter.flush_text()` + reasoning `.flush()`, invoked by the
  tool machine at every tool-open (the raw stream continuing with a tool
  marker proves the held suffix is not a reasoning marker).
- Round-trip gate `log/parsers/probe_gemma4_roundtrip.py` (probe, not
  pytest — loads the real bifrost_v05 tokenizer/template): parsed gemma-4
  output re-renders through `apply_chat_template` byte-identically on both
  the args-string path (template expects the INNER body — it adds the
  braces itself at lines 246/257) and the args-mapping path
  (`dictsort` + `format_argument`: strings quoted `<|"|>`, numbers bare).
  Template-facts consequence: converting parsed gemma args to a dict is
  required for multi-turn re-render AND for OpenAI JSON arguments — same
  converter, queued after the parser steps.
- **Step 3 landed (same day)**: `harmony`, the gpt-oss channel protocol,
  as a **full-stream parser** — the protocol classifies every character
  (analysis → reasoning, final → content, commentary + `to=` recipient →
  tool call, commentary without → content preamble), so it does not fit
  the composition model; new `STREAM_PARSERS` registry resolved via the
  same `tool_call_parser` key, `from_spec` rejects a co-configured
  reasoning parser. Ground truth: the official openai/gpt-oss chat
  template fetched from HuggingFace (no local checkpoint — vectors pin
  the contract; round-trip probe deferred until a checkpoint is hosted).
  Template fact that mattered: the recipient lives in the **start header**
  (`<|start|>assistant to=functions.NAME<|channel|>commentary
  json<|message|>`), not the channel header; parser accepts both, start
  first. Args terminators are explicit markers (`<|call|>`), so no brace
  counting and no args converter (already JSON — unlike gemma4).
  `harmony.json` 9 cases incl. hostile marker splits, two calls,
  unclosed call at EOS, no-marker passthrough; 112/112 server tests,
  ruff clean.

## 2026-11-23 (later) — B: fattn r4 adopted in Rust (−0.95 ms/step, 63.9 tok/s)

- The kernel generator already shipped alternative middle loops (`r4`
  flash-style 4-row merge, `t2` two-pass) that were never adopted — the
  active set everywhere was `base`, and no A/B between them was recorded.
- Python-runner A/B, adjacent same-window runs (`bench_fast --kern --mm2d
  --q4-nt --softmax32 --tokens 64`, 3 rounds each): base 18.1/18.1/18.3,
  **r4 17.4/17.3/17.5** (−0.7 ms/step), t2 18.2–18.4 (neutral-to-worse).
  Window scaling (2 rounds): w=512 base 20.7 vs r4 19.8; w=1024 base 24.4
  vs r4 23.0 — r4's edge grows with KV length, as expected for a wider
  per-iteration merge.
- Adopted: `export_msl.py` now exports `FATTN_LOOP_R4`;
  `axon-backend/src/kernels.rs` assembles `fattn_r4_so`. The bit-exact
  port gates (`refstep`, `gen_ref`) re-anchored to r4 references
  (`export_refstep.py`, `gen_ref.py` now build with `fattn_variant="r4"`):
  r4 vs base differs by fp16 accumulation order (max abs 0.0078125 = one
  ULP; greedy text unchanged on the bench prompt) so both sides must run
  the same variant for the bit-exact port check to stay meaningful.
- `bench_decode` no longer breaks on EOS mid-run — it keeps stepping past
  it (feeding the id back) so variant A/Bs compare equal step counts.
- Rust same-window adjacent A/B (128 steps, minutes apart):
  base 16.74/16.87 ms mean (59.7 tok/s) vs **r4 15.80/15.76 (63.3 tok/s)**
  ⇒ **−0.95 ms/step (~5.7%)**. Confirm run after restore: 15.65 ms median
  (**63.9 tok/s**). New decode headline: ~15.7–15.8 ms/step contended,
  vs llama.cpp same-window 19.6 ms (51.35 tok/s) ⇒ **~21% faster**; still
  below llama.cpp's quiet 17.9 ms baseline. All Rust gates green
  (kernels 5, refstep 1, gen 1, chatrender/http suites).
- The remaining "middle ~32 vs ~10 µs/slot" expectation came from
  bandwidth arithmetic at full window occupancy; r4 recovered ~5.5 µs/slot
  of it at w=128. Deeper gains would need occupancy work (grid is
  NH×128 threads, 4 warps/threadgroup) — parked until C is done.

## 2026-11-20 — Rust serving stack (engine + server) ported and gated

- Task: remove Python from the serving runtime while keeping the Python server
  working in parallel; user chose Rust + MLX via C API. New `rust/` workspace
  mirrors `server/` layer-for-layer (mlx-c-sys → mlx → axon-backend →
  axon-engine → axon-server); nothing in `synapse/` touched.
- Gates, all bit-exact vs the Python stack (`cargo test --release --workspace`):
  q4 packing + Metal kernels (5), full compiled decode step — logits, argmax,
  updated 50 MB KV buffers at pos=24 and pos=0 (`export_refstep.py`), greedy
  generation ids + streamed text (`gen_ref.py`), chat template byte-exact vs
  transformers over a 13-case matrix incl. tools/thinking/parts
  (`export_chatref.py`), HTTP endpoint shapes live (`tests/http_api`).
- Same-window A/B (contended desktop): Rust median **16.9 ms/step (59 tok/s)**
  vs Python `bench_fast --kern` 22.2 — Rust ≥5 % faster; median already below
  the 17.9 llama.cpp baseline, quiet-window absolute confirmation pending.
  Startup 4.7 s (Rust) vs ~46 s (Python pack + artifact compile).
- Fixed en route: fattn k/v view must be `[NH, WINDOW, HD]` (kernel reads NH/W
  from the view shape — the `[1, NH, W, HD]` slice would read garbage); safetensors
  Load nodes are CPU-eval-only → CPU-stream load+cast (`Stream::cpu_stream()`).
- Chat template ported by hand (Rust `tokenizers` has no template support);
  gotchas that cost time: transformers raises on empty conversations (Python's
  fallback must be mirrored), rendered prompts + `add_special_tokens=True` =
  **double BOS** (Python-server behavior, reproduced), content-part markers are
  the literal specials `<|image|>`/`<|video|>`/`<|audio|>` (byte-check them —
  some terminals garble the template source), tool-turn closer sets
  `tool_response` inside the per-tool scan.
- Durable: wiki/rust-server.md (gates, mlx-c API facts, template notes);
  numbers in `log/bifrost-mlx/RESULTS.md` § "Rust port"; setup in `rust/README.md`.
- Open: quiet-window headline vs llama.cpp; `codegen2_mlx` intrinsics-landing
  proposal after that.

## 2026-11-19 — Bifrost v0.5 on MLX: decode optimization campaign (M3 Max)

- Task: beat the llama.cpp fork (Q4_K_M, 56.0 tok/s tg128) with MLX for the
  Bifrost v0.5 HRM-Text checkpoint; request came from the Bifrost-app session.
- Built: checkpoint normalization (`log/bifrost-mlx/normalize_checkpoint.py` →
  `models/hrm_text/bifrost_v05/`, 131 tensors), eager benchmarks
  (`bench_decode.py`), compiled+quantized standalone runner (`bench_fast.py`),
  microbenches, bisect tool. Full numbers in `log/bifrost-mlx/RESULTS.md`.
- Outcome: MLX best = 23.5 tok/s fp16 compiled (eager path: 23.7 — no compile win);
  quantized variants slower still (7.6–15.1). llama.cpp stays 2.4× ahead.
- Root cause: 128 slot-executions × 4 matmuls = 512 serial M=1 matmuls/step at
  ~80 µs each in MLX (in-graph, size-independent); non-matmul graph ≈ 2 ms after
  mx.compile fusion. llama.cpp's Q4 gemv ≈ 28 µs avg + 2.2 GB/token traffic.
- Parity: compiled runner vs eager artifact fp32 diff 3.8e-06 (exact), fp16 7.8e-03.
- Details and validated gotchas: wiki/mlx-hrm-text-decode.md (validated-by:
  ablation battery in `log/bifrost-mlx/bench_fast.py`).
- Next lever if MLX must win: custom Metal kernels (Q4 gemv + fused ops) via an
  MLX extension; quantized prefill untested.

## 2026-11-19 (later) — custom Metal kernel era: o_proj bug, v7b, same-window A/B

- Custom Metal q4-gemv kernels landed earlier in the day (v6/v6r/v7rms/v8a + fattn)
  took the compiled runner 42–44 → 20.6 ms/step (quiet window). Afternoon session
  found and fixed three kernel-level losses; details in
  `log/bifrost-mlx/RESULTS.md` § "Kernel era", measured by the new slot probe
  `log/bifrost-mlx/bench_slotqmm.py`.
- **o_proj was never quantized**: `kern_pack_weights` gated on QUANT_PATHS
  substrings that don't match `o_proj`, so the v8g branch was dead and o ran as
  eager sigmoid + fp16 GEMV (4× weight traffic). Fixed (explicit `"o_proj"`).
- **v7b**: v7rms's separate rms prologue re-reads x and stalls the weight
  pipeline when chained (gqkv 42.5 → 25.0 µs/slot when ssq is folded into the
  gemv loop; exact, max abs 0.001953). Eager gate + v6r beats v8g for o
  (18.6 → 12.5) — per-row g re-reads, not sigmoid cost (exp→exp2 was a null
  result). v8a kept for down.
- Same-window A/B (old vs new config, adjacent runs): 30.5/30.6 vs 25.7/25.9
  ms/step ⇒ **−4.8 ms/step**. Quiet-window projection ~16–17 ms vs 17.9 target;
  absolute confirmation pending (desktop load inflated all afternoon numbers —
  load avg spiked to 7.6; single-run deltas across time were shown worthless:
  an earlier "diet −2 ms" claim was a noise artifact, the node diet is neutral).
- Shapes corrected: I = 4096 (gate_up [8192,1536], down [1536,4096]); supersedes
  the "I ≈ 2048" timing guess in the morning entry.
- Remaining known gaps: fattn middle ~32 µs/slot vs ~10 expected; down solo
  ~36 vs ~14 GPU; lm_head+argmax ~1–2 ms.

## 2026-11-20 — serving-layer A/B + tokenizer parity fix (rust)

- Full HTTP A/B (same window, interleaved 64-token greedy completions): Rust
  1.468 s/req (43.6 tok/s) vs `python -m server` 2.86 s (22.4 tok/s) — ~1.9×
  full-stack. Rust HTTP ≈ free (16.7 ms/step through the socket ≈ in-process
  bench); Python's server uses the generic artifact engine (~31.5 ms/step,
  no custom kernels) — the honest serving comparison, since `bench_fast
  --kern` has no HTTP server.
- Found+fixed a real tokenizer divergence by live A/B: the Python server
  encodes via `AutoTokenizer`, which applies the checkpoint's
  `fix_mistral_regex` patch (config.json lacks `transformers_version`,
  vocab > 100k, flag set in tokenizer_config.json) — a raw `tokenizers`
  crate load (what the Rust engine did, and what `gen_ref.py` did) skips it
  and encodes differently (24 vs 25 prompt tokens on the dragon prompt;
  `"dragon, at"` merges vs splits). Fix: `axon-engine::load_tokenizer`
  reproduces transformers' `_patch_mistral_regex` decision tree at the JSON
  level; `gen_ref.py` switched to `AutoTokenizer`; new gate
  `tests/encode_parity` vs `export_tokref.py` (14-prompt matrix). HTTP gate
  canned values re-derived from the Python server path (chat answer changed:
  "Det Danske Flag" → "Dannebrog" — the old pinned value was stepwise-twin
  output, not server output).
- New known divergence (resolution pending): Python `Session.prefill` is
  batched (one forward over the prompt); the Rust engine prefills stepwise
  (mirrors `bench_fast --verify`, and stepwise-Python reproduces the Rust
  outputs exactly). fp16 tie-flips change greedy outputs on some prompts.
  Evidence and facts in `wiki/rust-server.md`; 19/19 tests green post-fix.

## 2026-11-20 — same-window llama.cpp + memory work (rust)

- Same-window llama.cpp (fork build-ax-bench, `llama-bench -p 0 -n 128`):
  tg128 51.35 ± 0.16 tok/s (19.6 ms/step) vs Rust bench_decode 16.82 ms
  median (59.5 tok/s) minutes apart, both contended ⇒ Rust decode ~14%
  faster than llama.cpp; quiet-window projection now supported from both
  sides (llama.cpp 19.6→17.9 quiet).
- Memory: Rust server phys_footprint 5.7 GB → **1.9 GB** (RSS 2186 MB) by
  dropping the bf16 source map after packing + `mlx::clear_cache` — MLX
  retains freed buffers in its allocator cache, so the load-time peak
  (bf16 safetensors 3.33 GiB) stays resident unless released. Python server
  11.0 GB footprint; llama.cpp ~1.5 GB RSS (GGUF 1.07 GiB). Both stacks run
  4-bit matmul weights (ours Q4_0-style group-64 f16 scale+min incl.
  lm_head; theirs Q4_K_M) — speed comparison is same-precision; the residual
  memory gap is mostly our f16 embedding table (768 MiB gather, kept for
  parity).
- `mlx::clear_cache` wrapped (`mlx-c` exposes `mlx_clear_cache`); 20/20
  tests green (encode_parity gate added earlier today; HTTP gate chat-text
  assertions annotated as stepwise-prefill outputs pending the batched
  prefill decision — batched-Python answer is "Dannebrog").
- New probe: `log/bifrost-mlx/probe_prefill_parity.py` — quantifies
  batched-vs-stepwise prefill divergence: 11/24 prompts diverge at greedy,
  flips also mid-generation (batched prefill writes different fp16 KV).

## 2026-11-26 — remote GPU serving gates online (python server, torch/CUDA)

- SDU UCloud box (RTX PRO 6000 Blackwell 96 GB) aligned to `feat/axon-server`
  via worktree `/work/dfm/jacobwashere/axon-gates`; suite green there after
  three portability fixes (lazy mlx import in classify; two Mac-assumptive
  tests). Runbook + quirks in `wiki/remote-gates.md` (new topic page).
- Offline gate (canonical axon-benchmark, cuda:0, float32, max_len 256): 8/8
  checkpoint pairs parity-green across five families (smollm2-135m,
  llama3.2-1b, gemma3-1b, olmo2-1b, qwen2.5-0.5b); Axon 0.90–0.96× HF eager
  generate. Evidence: `log/remote-small-20261126/` on the box.
- Online gate reached: fleet engine + paged attention served Qwen2.5-0.5B over
  HTTP on cuda:0 — solo 39 tok/s (offline standalone generate: 40.95 tok/s),
  4-concurrent 153 tok/s aggregate. First family gated end-to-end
  offline+online outside Apple Silicon.
- Three serving-generalization fixes landed to get there (paged KV trace
  through specialized repeat clones; vacuous full-capacity mask window
  dropped; qwen2 artifact moved to the config-driven qwen3 style so the block
  module survives optimize), plus the fleet KV-pool dtype binding. Details and
  follow-up list in `wiki/remote-gates.md`.
- Concurrency sweep on the clean fleet server (256-tok completions, 1→128
  streams): near-linear to 16 streams (542 tok/s aggregate, 13.6× solo),
  2507 tok/s at 128 streams (63× the 40 tok/s solo / 40.95 offline
  standalone); zero connection errors after the backlog fix. Two more
  serving fixes landed: HTTP listen backlog 5→256 (`753d77a`), KV-pool
  budget from available CUDA memory (`96f838c`). Reporting preference set
  with the user: plain tok/s + batching speedup only (OpenChamber note).
- During stale-process cleanup a co-tenant training job (`study.py`,
  gemma3-270m ternary run, ~12 min in) was killed by mistake alongside the
  stale server. Lesson recorded in `wiki/remote-gates.md`: the box GPU is
  shared — read `nvidia-smi --query-compute-apps` output before killing,
  and never combine ps+kill in one command.
- Online gate extended to Llama-3.2-1B (+Instruct) and OLMo-2-0425-1B:
  offline re-gates green after the artifact modernization (57.61 / 56.68 /
  52.87 tok/s standalone vs HF 64.16 / 63.65 / 58.25); fleet serving solo
  56 / 58 tok/s — at or above the standalone scripts — and 2489 / 2481
  tok/s aggregate at 128 streams (44× / 43× solo). All three gated
  families converge to ~2500 tok/s at 128 streams in float32 — the decode
  ceiling of this GPU at that batch depth. Evidence:
  `log/remote-gate4-20261126/` on the box.
- Two more generic serving-transform fixes landed for that
  (`a9323f2` positions select found when specialization inlined it into a
  call operand; `8f59bd1` head split accepts inline linear branches with
  shared dim refs and unconditional heads). Artifact changes: llama3
  header config-driven incl. dotted rope-scaling paths; both artifacts'
  vacuous windows dropped; olmo2 attention scale dropped (equals the
  runtime default).

### 2026-11-26 — device→host sync audit of generation paths

Swept codegen2_{torch,common,jax} + serving runtime for `.tolist/.item/.cpu/.numpy/.nonzero`.
Fleet serving: one sync per step by design (sampler token materialization); everything
host-known travels via `cu_seqlens_*_host` / `context_lens_max`, device tensors in `*_host`
fields are TypeError-rejected. Emitted greedy loop: per-step `finished.all().item()` stop
check = the standard eager pattern (HF pays the same). MoE `offsets.tolist()` only in the
non-CUDA fallback (grouped_mm takes device `offs=`). Details: `wiki/remote-gates.md`
"Device→host sync audit"; guard added in `server/tests/test_sync_hygiene.py` (`2dd3200`).
Local suite 115/115.

## 2026-11-29 — merge of node Fix A+B with the serving-perf ladder; llama.cpp beaten at concurrency

- Merged the node's `feat/axon-server` line (`f66d123d`, Fix A+B compile
  fixes) into the local serving-perf ladder (`0ca7522`); final merge commit
  `3a27e5b9`, pushed, node deployed. Resolution principles: server.py = union
  of both CLIs; optimize.py = intrinsics-set union (`__jax_paged_attention`
  added to opt-in-only); paged rewrite = ours' dispatcher with theirs'
  validation machinery; `__mlx_rope` stays opt-in-only (node's deliberate
  `9196648`); node's `topk sorted=True` emission kept as the better contract
  (aligned with codegen2_tinygrad), ours' test updated.
- Merge damage caught by the per-function body audit + AST sweep: truncated
  trailing `return` in `_rewrite_neutral_fused_qk_norm_rope` (auto-merge
  spliced a neighbor in), duplicate `_encoder_session` def, duplicate kwargs
  in `main()`'s `serve()` call (`backend=`, then `max_batch_size=`,
  `max_batch_wait_ms=` — the second pair surfaced via the 280-model matrix
  going 100% `OTHER`). Procedure recorded in [decode latency regimes](decode-latency-regimes.md).
- Validation: node battery 229 passed; 280-model paged matrix = zero
  regressions vs ours (ours passes 1/271, merged 14 — the delta is
  loop/MoE/HRM families ours' stricter program never supported; all ladder
  target families pass). Greedy parity (graph vs eager, exact match) PASS on
  Qwen2.5-0.5B and Llama-3.2-1B.
- Benchmarks (RTX PRO 6000, HTTP probes, qwen2.5-0.5B unless noted): probe-256
  legs — axon f32 362 solo / 885 4-conc vs llama.cpp f32 443/896; axon fp16
  437/1276; Llama-3.2-1B f32 242/758 vs llama.cpp 249/700. Concurrency sweeps
  (agg tok/s c1→128): llama.cpp f32 peak 1905 @c32 then degrades; llama.cpp
  q8_0 peak 2027 @c16 then degrades; axon f32 still rising at c128 = 12151
  (6.4× llama.cpp f32 peak); axon fp16 5311 (2.6× llama q8_0 peak). Axon beats
  llama.cpp f32 from c4 up. Full tables: `log/llamacpp-compare-20261129.md`
  (node-side; summarized in [decode latency regimes](decode-latency-regimes.md)).
- Regime lesson: the climb was host-dispatch → CUDA graphs → fusion →
  precision, each fix revealing the next constraint; written up as the regime
  ladder + CUDA-graph capture mechanics in [decode latency regimes](decode-latency-regimes.md).
- Same-day addendum: the non-decoder families under the same probes —
  privacy-filter (encoder engine, classify sweep) saturates ~10k tok/s from
  c16 with fp16 ≈ f32 (eager GEMM-shaped forward: precision is not a lever
  there), ettin-decoder stays the honest band reject on the fleet path and
  serves ~44 tok/s on the session engine. Tables + reasoning:
  `log/encoder-ettin-compare-20261129.md` (node).
- Follow-ups: qwen f32 solo gap (327 vs 434 — profiler attribution on the
  fused stack), fp16 promotion path for half-precision serving defaults,
  loop/MoE family support in ours' serving program (the 64 lost matrix rows).
- Confidence: high for the recorded measurements and merge state (both
  validated); numbers apply to RTX PRO 6000 + these two models only.
  Last confirmed: 2026-11-29.

## 2026-11-30 — serving emission coverage 14 → 45 (Objective 1)

Raised the 280-model paged serving-emission matrix from 14 PASS to 45 PASS with
two typed-graph fixes (commit `57a533a`), zero regressions, and gated the new
path end-to-end.

- Methodology correction first: the earlier "78 vs 14" comparison was
  apples-to-oranges — 78 was a *compile-stage* matrix (optimize only), 14 was
  the *emission-stage* matrix (optimize + serving transform). Re-measured on
  the same tree: node Fix A+B emission = 14, merged emission = 14, i.e. the
  merge cost nothing on this axis and Objective 1 was coverage extension, not
  regression repair.
- Fix 1, `Attention.mask_to_additive_for_input`
  (`synapse/builtins/Attention.axon`): `Tensor.where` unifies operand dims at
  the definition level, so the `[B,1,Q,K]` keep mask fused the symbolic head
  dims `HM` and `heads` into one; the flattened builtin signature then claimed
  output `[B,HM,Q,K]`, and the optimizer's type refresh recomputed the call
  site as `[B,1,...]`, crashing `initial_prune` on 19 families. Fix: expand
  the condition to `[B,heads,Q,K]` with `Tensor.expand` before the `where`,
  so all three operands share `heads` and the declared signature survives.
  Runtime semantics unchanged (a `[B,1,...]` mask still broadcasts through
  expand). The 8 gemma-2/3 models this un-masked turned out to be *genuine*
  sliding-window honest rejects (BAND/NOPAGED), previously hidden behind the
  prune crash.
- Fix 2, inlined-block serving transform
  (`synapse/axon/codegen2_common/serving.py`): when the paged block is
  inlined into the loop step (block module no longer a separate callee), the
  step's weight paths keep `{i}` loop-index templates, but
  `_drop_unused_formals` did not count path-template placeholders as uses and
  dropped the loop-index formal; and the paged sites inside the step never
  got a layer index. Fix: `_used_formal_names` counts `GraphPath`
  `{placeholder}` templates as formal uses; `_transform_loop_step` gained
  `paged_intrinsic=` and appends the loop-variable `GraphValueRef` directly
  to inlined paged sites (no fresh `layer_idx` formal that no call would
  bind). Unblocks pleias, llama2 named variants, mistral/Devstral/Ministral
  (~24 more).
- Matrix (node, `/tmp/matrix_emit_parallel.py`): before 14 PASS → after 45
  PASS; 31 OTHER→PASS, 7 OTHER→BAND, 1 OTHER→NOPAGED, zero PASS→anything.
- Validation: local graph-ir suites 208 passed; new pinning tests
  `tests/test_serving_inlined_block.py` 3 passed; server/tests failure set
  byte-identical before/after (11 pre-existing env failures; roundtrip suite
  truncation also pre-existing, verified by stash diff). Node battery 229
  passed + the new tests.
- Parity gates (greedy, 4 prompts × 96 tok, exact match graph vs
  `--enforce-eager`, f32 fleet + ladder flags, GPU shared with a co-tenant
  training job): Qwen2.5-0.5B PASS (re-gate after the Attention change —
  the builtin is used by 224 artifacts), Llama-3.2-1B PASS, and
  **Pleias-Pico PASS — the first end-to-end serve of the inlined-block
  path**, checkpoint freshly downloaded for the purpose.
- Remaining actionable classes unchanged by these fixes: multi-position_ids
  (14), loop-assumption "exactly one layer loop" (9), first-output-ref (3),
  nopaged (7), plus HRM nested loops and two singletons; ~182 of the 266
  failures are honest rejects (encoder/mixed-encoder/banded families a
  causal paged decode profile cannot serve). Census lives in
  [serving emission coverage](serving-emission-coverage.md).
- Confidence: high (matrix before/after on the same harness, three parity
  gates, both test batteries). Last confirmed: 2026-11-30.

# Agent run log

Links under `log/` refer to local, Git-ignored evidence. Topic pages keep the checked-in
results and limitations; raw run artifacts are not part of a PR.

## 2026-10-27 — Timestral MLX comparison benchmark for the Axon paper

Added `scripts/timestral_bench/`, a benchmark-only harness that restores the NumPy
forecasting host removed in `cedc83d` and compares Axon-generated MLX (fused, unfused,
fused with opt-in pruning) with `vikiival/timestral-mlx` 0.1.0 and the original
`mistralai/timestral` on CPU (2 and 8 threads) over the four FP32 checkpoints.

Benchmark semantics: one fresh process per implementation, size and round; three rounds;
implementation and workload order rotated; CPU idle guard before each worker; two warmup
and seven timed complete forecasts per workload on nine fixed workloads; Axon adds a
generated-core replay on preloaded MLX arrays. Aggregation is the median of samples per
process, the median across rounds, ratios to `axon-fused` per workload and the geometric
mean over workloads. Agreement uses the `torch-2` output as reference on 23 cases per
checkpoint with the gate `abs(actual - reference) <= 2e-4 + 2e-4 * abs(reference)`.
MLX workers must not import PyTorch or `synapse`; PyTorch workers must not import MLX.

Result (`log/timestral-mlx-comparison-20261027/`): 72 timing processes,
4536 timed forecasts, 2268 core replays, 20 parity processes, all
accepted; 42 workers re-dispatched once under the >10% round-deviation rule, first pass kept under `timing-superseded/pass1/`. Geometric-mean latency ratio of vikiival MLX to Axon fused: 1.23×, 1.23×, 1.04×, 1.10× for
5M/28M/123M/209M; original PyTorch CPU at 2 threads 3.25×, 4.07×, 3.88×, 4.00×, at 8 threads 3.68×, 4.05×, 3.71×, 3.62×.
Unfused Axon 1.09×, 1.14×, 1.06×, 1.05×; pruned Axon 0.95×, 0.96×, 0.95×, 0.95×. Agreement with the PyTorch CPU
reference: Axon fused 21/23, 22/23, 20/23, 21/23; vikiival 21/23, 23/23, 20/23, 21/23;
PyTorch 8 threads 23/23, 23/23, 21/23, 22/23. 5 idle-guard timeouts and 15/216 cells
with more than 10% round spread are recorded on the topic page.

Uses [Timestral MLX comparison](timestral-mlx-comparison.md) and
[maintained scripts](scripts.md); validated-by `log/timestral-mlx-comparison-20261027/`
(`summary.json`, `comparison.csv`, `samples.csv`, per-worker JSON and logs) and the three
`tests/test_timestral_bench_*.py` files. Confidence: high for the recorded measurements;
timing applies to the recorded M1 Pro and conditions only. Last confirmed: 2026-10-27.

