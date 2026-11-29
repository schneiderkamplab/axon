# Axon serving layer

OpenAI-compatible HTTP serving over compiled Axon artifacts. Four ways to
run the same artifact, one throughput story.

## The four paths

1. **Barebone artifact** — the compiled inference-profile artifact carries its
   own greedy `generate(input_ids, max_new_tokens=...)` loop. No harness at
   all: import the model class, load weights, call `generate`.
2. **Session shim** (`server.engine.Session`) — one decode step per forward
   per request, shared weights across concurrent requests through a
   concurrency cap. Adds streaming, sampling and detokenization.
3. **Fleet engine** (`server.fleet`, `--engine fleet`) — continuous batching
   over the paged serving artifact: one shared engine step carries every
   scheduled sequence through a paged KV pool with block tables and prefix
   cache.
4. **Encoder engine** (`server.encoder`, `--engine encoder`) — micro-batched
   forward passes for encoder models (no decode loop, no KV pool): concurrent
   `/v1/classify` requests are queued and padded into shared forwards.

The HTTP layer (`server.server`, `python -m server`) sits over any engine
and is deliberately thin — stdlib `ThreadingHTTPServer`, JSON in, text or SSE
out. It adds no decode logic; `POST /v1/completions`,
`POST /v1/chat/completions`, `POST /v1/classify`, `GET /v1/models`,
`GET /health`.

## Token classification (`/v1/classify`)

A checkpoint whose metadata marks it a token classifier (`id2label` with more
than the background label, or a `*ForTokenClassification` architecture — no
model-family name checks) serves a fourth route instead of generation:
`POST /v1/classify` takes `input` (string or list of strings), runs one
forward per text over the same compiled MLX artifact, and decodes the label
path with a constrained Viterbi decoder (`decoder: "viterbi"`, default) or
raw argmax. The decoder is generic BIOES built from the checkpoint's own
label scheme; optional transition biases come from
`viterbi_calibration.json` when present. Entities are grouped into spans with
character offsets from the tokenizer. The two kinds are mutually exclusive
per server: a classifier rejects `/v1/completions` with a 400 naming
`/v1/classify`, a generator rejects `/v1/classify` the other way, and the
fleet engine rejects classifier checkpoints outright (it decodes
autoregressively). The classifier follows the checkpoint's declared `dtype`
rather than the engine's float16 default.

The checkpoint's weight layout must match what the materialized `.axon`
binds. When it does not (e.g. the privacy-filter `.axon` binds opf paths
while the HF download ships raw HF names), materialize a variant checkpoint
dir once and serve that:

```bash
python scripts/materialize_privacy_filter_opf.py          # writes models/privacy-filter/opf/
python -m server --axon synapse/models/privacy-filter/generic-privacy-filter.axon \
    --checkpoint models/privacy-filter/opf
```

```bash
python -m server --axon synapse/models/qwen3/generic-qwen3.axon \
    --checkpoint models/qwen3 --engine fleet --device mps --dtype bfloat16
```

## Encoder engine (`--engine encoder`)

For encoder models the interesting work is not decode but batching: an
encoder has no KV pool and no step loop — one forward classifies every token —
so serving throughput is decided by how concurrent requests become real
batches. `server.encoder.EncoderSession` queues requests; a worker drains up
to `--max-batch-size` of them (waiting at most `--max-batch-wait-ms` for the
first arrival's company, default 8 / 20 ms), tokenizes, right-pads to the
batch maximum, and runs ONE forward with an `attn_mask` validity vector
(`[B, S]` floats) — the same optional input the privacy-filter graph binds.
The HTTP semaphore is bypassed for this engine (`per_request_slots=False`):
the queue is the backpressure, and capping arrivals below the batch size
would defeat batching.

The response contract mirrors vLLM's `/pooling` `token_classify` payload
(`data[i].data` = per-token softmaxed class probabilities, `usage` counts
prompt tokens), so a benchmark client can treat both servers identically.

```bash
python -m server --axon synapse/models/privacy-filter/generic-privacy-filter.axon \
    --engine encoder --device cuda --dtype bfloat16 \
    --max-batch-size 8 --max-batch-wait-ms 20 --max-concurrency 16
```

```bash
curl -s http://127.0.0.1:8000/v1/classify -H 'Content-Type: application/json' \
    -d '{"model": "generic-privacy-filter", "input": "Email me at wolfgang@example.com"}'
```

Correctness contract (verified): a padded batch is numerically equivalent to
unpadded singles — argmax agreement 1.0, max probability deviation 2.4e-07
(short row) / 1.8e-02 (long row, bf16 GEMM tile-order noise); 8 concurrent
requests agree with singles at 1.0. The tokenizer must carry a
`pad_token_id` (the engine refuses to start otherwise), and tokenizers are
looked up in the checkpoint dir with a fallback to the sibling `hf/` layout
dir (the opf-native binding dir carries only weights/config).

## Throughput: the online server is what makes it scale

All numbers from one measurement session on the qwen3 0.6B-class checkpoint,
torch MPS (Apple GPU), bfloat16, greedy, decode to a 56-token total length.
Barebone rows come from the canonical runner (`synapse axon-benchmark
--benchmark-mode generate`, default `__torch_sdpa` intrinsics, artifact's own
`generate()`), logged under `log/qwen3-barebone-bench/`; server rows from
`log/probe-http-throughput.py` against `python -m server`. The runner prints
per-sequence tok/s; aggregates below multiply the batch back in.

| path                                    | per step (ms) | aggregate tok/s |
|-----------------------------------------|--------------:|----------------:|
| barebone `generate()`, 1 sequence        | 29.5          | 33              |
| barebone `generate()`, static batch 2    | 31.7          | 63              |
| barebone `generate()`, static batch 4    | 34.1          | 117             |
| **fleet engine over HTTP, 1 stream**     | 28.3          | **35**          |
| **fleet engine over HTTP, 4 concurrent** | ~42 in-process| **88**          |

- If every client arrives at once and you statically batch them, the barebone
  loop is the ceiling: per-step cost is nearly flat in batch width on MPS
  (29.5 → 34.1 ms from batch 1 to 4), so a static batch 4 reaches 117 tok/s.
  That path has no server around it, though: the batch is fixed when the call
  starts, KV memory grows with the longest sequence in the batch, and request
  5 waits for the whole batch to drain.
- The online server turns asynchronous arrivals into the same kind of batch:
  four streams that connected independently finish at 88 tok/s aggregate over
  HTTP (93 in-process) — 2.5× the server's own solo rate. The solo rate
  itself (35) matches the barebone solo loop (33): the paged serving layer
  costs nothing measurable per step solo. Because per-step cost grows slowly
  with batch width (41.5 → 56.7 ms from 4 to 8 rows), the aggregate keeps
  climbing: 137 tok/s in-process at 8 concurrent (~130 over HTTP) — past the
  static batch-4 ceiling. Per-user decode rate is the shared step time:
  35 solo, 22 at four users, 17 at eight.
- The HTTP layer costs ~6% (88 over HTTP vs 93 in-process); the rest of the
  gap to the static ceiling is per-step engine work: at batch 4 the fleet's
  step is ~42 ms versus the static path's 34 ms (1.2×) — the paged kernel
  rebuilds layer-invariant state (the decode mask, position range, metadata
  casts) once per layer instead of once per step, and aligns rope-promoted
  q/k to the pool dtype. hoisting those to per-step work is the remaining
  lever, worth up to the 117 tok/s static ceiling.
- Step-end syncs are engineered down to exactly one (the sampled token's
  readback). An earlier build additionally synced once per layer during
  prefill because the "host-side" cu_seqlens were smuggled through the
  context as device tensors — `bool()`/`int()` on their elements bypass
  `.item()`-style instrumentation, so only aten-level profiling exposed it.

**Absolute numbers are session-bound**: the machine's clock/thermal state
shifts every row by tens of percent between sessions (the composed fleet @8
measured 137 tok/s in the session that produced the table above and 99–102 in
the kernel session below). Only back-to-back, same-session comparisons are
evidence; the rows still hold as a same-session snapshot of the three paths.

## Fused KV-cache decode kernels (`--kv-kernel metal` / `--kv-kernel triton`)

Opt-in fleet flag that replaces the composed decode-attention chain (block-table
gather → context mask → SDPA, ~6 GPU launches per layer per step over data the
GPU already holds) with ONE fused kernel per layer per step. The mechanism is
backend-generic — an `accelerator` tag on the paged-attention op, validated at
config parse, at runner construction (device check), and per call — while each
backend ships its own kernel behind the same flag. Decode only either way:
prefill keeps the composed varlen path.

### Metal (`mps`)

A flash-style online softmax over the block-addressed pool, one simdgroup (32
lanes) per (sequence, query head), each lane owning `head_dim/32` output dims.
The library is compiled lazily per (dtype, head geometry, block size) via
`torch.mps.compile_shader` (torch ≥ 2.11, Apple silicon) and dispatches on
torch's own MPS stream, so ordering against the surrounding torch ops is
automatic.

```bash
python -m server --axon synapse/models/qwen3/generic-qwen3.axon \
    --checkpoint models/qwen3 --engine fleet --device mps --dtype bfloat16 \
    --port 8123 --max-concurrency 4 --kv-kernel metal
```

Back-to-back on the qwen3 0.6B-class checkpoint (one session, two runs per
cell, bfloat16, greedy, decode to 56 total length; isolated rows are sustained
per-call rates at batch 8 against the same pool):

| measurement                              | composed (`torch`)            | metal kernel                  |
|------------------------------------------|------------------------------:|------------------------------:|
| decode attention, ctx 56, batch 8         | 526 µs/call                   | 24–26 µs/call (~20×)          |
| decode attention, ctx 512, batch 8        | 2268 µs/call                  | 213 µs/call (~10×)            |
| in-process solo (8 reqs × 32 tok, serial) | 5768 ms; attention 429 µs/call| 4308 ms; attention 20 µs/call |
| in-process, 4 concurrent                  | 69 tok/s                      | 98 tok/s                      |
| in-process, 8 concurrent                  | 99–102 tok/s (78–81 ms/step)  | 141–145 tok/s (55–57 ms/step) |
| HTTP, 1 stream                            | 23–25 tok/s                   | 29–30 tok/s                   |
| HTTP, 4 concurrent                        | 57–58 tok/s                   | 87–95 tok/s                   |

- The comparison the flag was built for, same session as the rows above: the
  barebone artifact's own `generate()` loop (static batch, no server, default
  `__torch_sdpa` attention) measured 67–72 tok/s at static batch 4 and 125 at
  static batch 8 — the fleet with the metal kernel beats it at every width
  (98 at 4 concurrent in-process, 141–145 at 8). The serving layer stopped
  being a tax on the raw loop: the paged pool plus the fused decode kernel is
  now the fastest attention path on this machine, and the barebone loop
  cannot use it (no paged pool; the kernel is block-addressed by design).
  The static-ceiling rows in the table above described the earlier session's
  machine state; treat them as history, not as the current ceiling.
- The win grows with batch width because the composed attention GPU time does
  (batch 4 → batch 8 doubles it while the per-step CPU floor stays): +25% solo,
  +42% at 4, +40% at 8, +55% over HTTP at 4. At HTTP @4 the metal solo step
  (33–34 ms) sits near the barebone static-1 floor (29.5 ms in the earlier
  session) — the serving layer plus decode attention now cost almost nothing.
- Contract: decode only — prefill keeps the composed varlen path (a varlen
  Metal kernel is deferred phase 2; this is a documented scope limit, not a
  fallback). Requires mps device, bfloat16 or float32 pool, a power-of-two
  `kvcache_block_size`, and `head_dim` divisible by 64; every unsupported
  configuration raises loudly (`ValueError`/`RuntimeError`), nothing falls
  back silently. The `metal` choice is validated at config parse, at runner
  construction (device check), and per call (shapes/dtypes/contiguity).
- Token parity vs the composed path on the real model (bf16, greedy, 32
  tokens, 8 prompts): 3/8 streams identical; the 5 divergences all start at
  token ≥ 20 — bf16 argmax flips from fp32 accumulation-order differences,
  the same class as the composed path's own flips against the fp32 CPU
  oracle (recorded: 1 of 4 prompts). Early tokens match everywhere; on the
  probed prompt the metal stream tracked the fp32 shim for 10 tokens while
  the composed stream degenerated into a repetition loop — the kernel is not
  systematically worse, bf16 greedy generation is simply chaotic past the
  first handful of tokens.
- `torch.mps.compile_shader` facts the implementation depends on (see
  `synapse/axon/codegen2_torch/paged_attention.py`, `_metal_decode_source`):
  arguments bind **positionally** against the MSL parameter order — the
  output buffer must be passed in its declared position, and passing it
  first when the MSL lists it later silently writes into the wrong buffer
  (the kernel "succeeds" and the output stays untouched); `threads=` is
  total threads (dispatchThreads semantics) and `group_size=` the threadgroup
  shape; scalars bind by value; int64 tensors bind to `device const int64_t*`.
- torch compiles MSL **without** the optimizer passes MLX applies: runtime-
  bound loops over per-thread arrays spill to threadgroup-local memory,
  runtime div/mod emit real (emulated) udiv, and precise `exp` is slow. The
  generated kernel therefore bakes all geometry as compile-time `#define`s,
  emits manually unrolled per-lane code (no register arrays), uses
  `fast::exp`, and addresses blocks with shift/mask — which is also why
  block sizes must be powers of two. bf16 rows load/store as 4-byte uint
  pairs unpacked with `as_type<float>(bits << 16)`; the fp32 variant uses
  plain float loads/stores from the same generator.
- Isolated per-call numbers need sustained repetitions (3×300 calls): one-shot
  timings are clock-ramp artifacts with a ~3× spread. Enqueue cost is ~8.5 µs
  per call, so 28 layers add ~0.24 ms of CPU per step — the win is GPU time.

Reproduce the barebone rows (the runner maps a declared checkpoint id to
`<repo-root>/models/<id>`; this checkout's layout puts `models/` one level
above the package, hence the pragma rewrite into a log-local copy):

```
sed '1s/.*/{-# CHECKPOINTS ["qwen3"] #-}/' synapse/models/qwen3/generic-qwen3.axon \
    > log/qwen3-barebone-bench/qwen3-bench.axon
synapse axon-benchmark log/qwen3-barebone-bench/qwen3-bench.axon \
    --checkpoint qwen3 --device mps --dtype bfloat16 \
    --benchmark-mode generate --max-len 56 --generate-warmup 1 --generate-repeat 3 \
    --skip-hf --tokenizer models/qwen3 --text "The future of AI is" \
    --log-dir log/qwen3-barebone-bench
```

Repeat `--text` for the static batches (2 prompts → 63 tok/s, 4 → 117).

Backend note: these numbers are torch-MPS. On MLX the shim reaches
75 tok/s solo / 113 tok/s at four streams — the fleet is torch-only until
the deferred `__mlx_paged_attention` kernel lands, at which point batching
and the backend win compound.

### Triton (`cuda`)

The CUDA analog: same flash-style online softmax, one program per (sequence,
query head), fp32 accumulators, looping over exactly the blocks each row's
live `context_len` covers — so `-1`-padded table entries are never read and a
bucketed `context_lens_max` (baked by CUDA-graph capture) is never consulted.
The over-declaration tolerance documented on `decode_paged_sdpa` holds
structurally rather than by masking. JIT-compiled per geometry at first call;
warm it eagerly before CUDA-graph capture (the engine's capture warmup
already runs the step live). No autotuning, so captured launches stay
replay-safe. Requires a cuda device, a float16/float32 pool, a power-of-two
`head_dim`, and a `kvcache_block_size` that is a multiple of 16; unsupported configurations
raise loudly, nothing falls back silently (bfloat16 pools on sm80+ are a
possible follow-up; use `kv_kernel=torch` for them today).

```bash
python -m server --axon synapse/models/qwen3/generic-qwen3.axon \
    --checkpoint models/qwen3 --engine fleet --device cuda --dtype float16 \
    --port 8901 --max-concurrency 32 --kv-kernel triton
```

## CUDA-graph decode capture (default on CUDA, `--enforce-eager` to disable)

On CUDA the eager decode step is dispatch-bound, not math-bound: profiling
(`scripts/profile_fleet_step.py`, Qwen3-0.6B fp16, RTX 2080 Ti) measured
~2597 CUDA kernel launches per decode step at batch 1 (~93 per layer),
~11.4 ms/step inside `cudaLaunchKernel` alone against ~8–10 ms of actual GPU
work — the GPU idles ~75% of the step waiting on the CPU to dispatch. The
fix is the one vLLM ships: capture the whole decode step — the generated
model forward plus `compute_logits` — as a CUDA graph and replay it per
step. Implemented in `server/fleet/engine/cudagraphs.py`
(`DecodeGraphCache`), wired into the runner's decode branch; prefill always
stays eager (varlen shapes are unbounded).

Why capture is possible at all: every per-step dynamic is a device tensor.
`input_ids`/`positions`/`slot_mapping`/`context_lens`/`block_tables` are
copied into static buffers before each replay, and the paged decode mask
(`k_index < lens`) tolerates an over-max `context_lens_max`, so the one
host-side scalar in the contract is baked at capture time to the bucket
bound while real per-row lengths stay live in the `context_lens` tensor.
Graphs are bucketed by (batch bucket ∈ {1,2,4,8,16,32,…}, block-table width
bucket ∈ {1,2,4,8,16,…} blocks) with an LRU cap (8); the pool carries one
extra physical block the block manager never allocates, and batch-padded
rows park their KV writes and table entries there (`context_lens=1` keeps
their attention finite; their logits rows are sliced off before sampling).
Capture warms up on the live step's values — the KV store is idempotent
(same token, same slot, same k/v), so capturing mid-generation is safe. Any
capture/replay failure disables the cache permanently with one loud line
and the engine degrades to the eager path. Non-CUDA devices (MPS/CPU) run
eager unchanged — this is a torch-runtime capability gate in the runner,
not a backend branch.

Feasibility probe (`scripts/probe_cudagraph_decode.py`): replay is
bitwise-identical to an eager run on the same padded shapes; argmax matches
the unpadded eager twin at every checkpoint; the 300-token greedy stream
was identical to eager. Same-process steady measurements (Qwen3-0.6B fp16,
greedy, RTX 2080 Ti):

| measurement                              | eager        | captured     |
|------------------------------------------|-------------:|-------------:|
| run_model CPU wall, batch 1              | 30.5 ms/step | 0.56 ms/step |
| raw replay floor (GPU work, batch 1)     | —            | 10.35 ms     |
| engine loop solo (64-tok gen)            | 31 tok/s     | 99 tok/s     |
| engine loop, 16 concurrent               | ~            | 586 tok/s    |
| HTTP `/v1/completions`, 128 tok, c=1     | 31 tok/s     | 98 tok/s     |
| HTTP c=4 / c=8 / c=16                    | 107/216/371  | 260/379/471  |

(vLLM 0.33 on the same card/model: 282/930/1612/2679 tok/s at c=1/4/8/16 —
capture closes ~two-thirds of the solo gap; the rest is GPU-side kernel
count, see below.)

- The captured graph still EXECUTES ~2600 tiny kernels per replay
  (~4–10 µs device-side each): the GPU floor is 10.35 ms at batch 1 and
  ~25 ms at batch 16. Capture cured the CPU dispatch disease; the remaining
  one is kernel count, which is the fused decode-attention kernel's job
  (`--kv-kernel triton`, the CUDA analog of `--kv-kernel metal` — the same
  op-level `accelerator` dispatch, now a third branch). That, not
  more capture machinery, is the next step-loop lever.
- Greedy streams can diverge from eager past near-ties: bucket padding
  widens the masked softmax (ctx 12 runs SDPA over 256 columns), a
  ~0.02–0.03 logit perturbation that flips argmax when the eager top-2
  margin is smaller (measured flip at margin 0.0156; both continuations
  coherent). Same class as vLLM's own cudagraph batch-padding behavior;
  `--enforce-eager` restores bit-exact eager semantics.
- First request at a new bucket pays one ~0.36 s capture; long-lived
  servers amortize it instantly. Startup prewarm of common buckets is a
  known follow-up.

