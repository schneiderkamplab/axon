# Decode latency regimes — where the time goes and what to do next

Canonical page for reasoning about small-model decode throughput on a single
GPU, from the serving-perf ladder work (feat/axon-server, 2026-11-27/29) and
the llama.cpp comparison (`log/llamacpp-compare-20261129.md`). The value of
this page is the *regime ladder*: at each level of optimization the binding
constraint changes, and an optimization from the wrong regime is a no-op or a
regression. Evidence: probe tables in the run record, capture-mechanics logs in
`/tmp/serve-merged-qwen*.log` (node, transient), and the 2026-11-28/29 cycle's
before/after numbers. Confidence: high for Qwen2.5-0.5B/Llama-3.2-1B on RTX PRO
6000; the regime *ordering* is expected to transfer, the absolute numbers are
not. Last confirmed: 2026-11-29.

## The regime ladder

For batch-1 to mid-concurrency decode of a 0.5–1B model, each fix reveals the
next constraint. In the order we climbed them:

1. **Host-dispatch bound** — per-token Python/scheduler overhead dominates
   (kernel launch calls, tensor staging, token readback). Symptom: tok/s far
   below even naive bandwidth math, profiler shows CPU gaps between steps.
   Fix: pipelined scheduler (book the next step while one runs) + async token
   readback + one pinned staging upload per step. Gain observed: 36→210 tok/s
   (qwen f32 solo, simple-runner era).
2. **CUDA-graph capture** — removes remaining per-step launch overhead by
   replaying the whole decode step. Gain observed: 210→362 tok/s solo.
   After this, batch-1 time is launch-free; the residual is kernel time.
3. **GPU launch-latency bound (inside the graph)** — dozens of small kernels
   each pay microseconds of fixed launch cost even under graph replay.
   Symptom: many tiny kernels, each < 20 µs. Fix: graph-IR fusion into
   backend intrinsics (fused add+rmsnorm, fused rope, fused gate/up) behind
   explicit opt-in grants. This is the compile-side program, not the engine's.
4. **Bandwidth/precision bound** — once kernels are fused, weight traffic and
   element width dominate. fp16 halves weight bytes: solo 362→437 tok/s, and
   the fp16 Triton kernels beat f32 ones. This is the floor for the shape;
   only quantization/sparsity moves it further.

**Diagnostics, not vibes:** a loud rejection is a regime reading. When the
Triton norm kernel rejected bf16 (`supports float16/float32; got torch.bfloat16`)
it confirmed the fp16 path was the promoted one and that bf16 needed its own
kernel pass — do not widen such checks silently, read them as data.

**Precision is a regime lever, not a constant win.** fp16 halves weight bytes
and paid ~20% on memory-bound decode — but did nothing for the batched encoder
forward (privacy-filter classify: fp16 within ±10% of f32, see
`log/encoder-ettin-compare-20261129.md`), which is eager and GEMM-shaped at
those sequence lengths. Before promising a precision win, ask which side of
the compute/bandwidth line the workload sits on; a one-leg A/B answers it
cheaply.

## Where batching changes the answer

- Batch-1 (solo): latency regime; llama.cpp-style engines win here today.
- Concurrency ≥ 4: batched decode amortizes weight traffic; the axon ladder
  crossed llama.cpp f32 at c4 and reached 6–7× its aggregate by c64–c128.
- Slot-batched engines (`-np N` fixed slots) peak around N≈slots then
  *degrade*; continuous batching with graph capture saturates and keeps
  rising. If you benchmark a slot-batched engine past its slot count you are
  measuring its scheduler, not its kernels.

## CUDA-graph capture mechanics (the reusable part)

What the engine's capture layer must get right (learned expensively on
2026-11-27/28; see `wiki/log.md` entries):

- **Bucket batch and width, capture each.** Capture decode graphs per
  (batch-bucket, width-bucket) pair — `1..512` batch buckets × `1..64` KV
  width blocks — and route a live batch to the smallest covering bucket.
  Prefill stays eager; capture is decode-only.
- **One shared graph memory pool.** Graphs replaying out of separate pools
  multiply reserved memory; one pool shared across all captures is what makes
  hundreds of buckets affordable.
- **Static staging buffers.** Inputs must live at fixed addresses: stage
  ids/positions/slot-mapping/lengths into one pinned upload copied into
  device-static tensors, then replay. Any per-step reallocation invalidates
  capture.
- **Inference-tensor trap.** Tensors created under `torch.inference_mode()`
  during capture cannot be mutated by later replays outside it — build the
  capture-time inputs outside the mode or make them explicit graph inputs.
- **Pad rows need scratch destinations.** When a live batch is smaller than
  its bucket, pad rows must scatter into a scratch block, not into pool rows
  that a later real sequence will claim.
- **Capture is memory; cap it.** Each captured graph holds workspace. A
  capture sweep that ignores the KV-pool budget OOMs at the high bucket end;
  cap capture to the configured concurrency and keep a floor of blocks for
  the longest sequence.

## Benchmark methodology that survived the cycle

- Compare full concurrency sweeps, not solo points: engines with different
  scheduling models (slot-batched vs continuous) invert their ranking between
  c1 and c32.
- Same prompt across the engines within one probe; different probes are not
  comparable at c1 (prompt length shifts prefill/decode mix).
- Greedy parity gate (graph path vs `--enforce-eager`, exact string match) on
  every promoted configuration before believing its numbers.
- Check `nvidia-smi --query-compute-apps` between legs; a co-tenant invalidates
  the comparison silently.
- Validate the compile matrix *before* benchmarking; a broken serving profile
  (e.g. duplicate `backend=` kwarg from a bad merge) shows up as 100% `OTHER`
  in the matrix and would otherwise waste a benchmark cycle.

## Related

- Run record: `log/llamacpp-compare-20261129.md` (tables, setup, artifacts)
- [Serving kernels](serving-kernels.md) — which intrinsics may exist and why
  (inference-only, opt-in-only grants)
- [Kernel order-contracts](kernel-order-contracts.md) — batched ≡ unbatched
  bitwise rule that makes graph capture safe to trust
- [Maintained scripts](scripts.md) — the probe files under `log/`
