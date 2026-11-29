"""Batched-forward tok/s benchmark for the encoder families (torch, cuda).

Generic version of the privacy-filter bench (one script per preset): variants
``hf`` / ``hf-compiled`` (transformers eager / torch.compile) vs ``axon`` /
``axon-intrinsics`` / ``axon-compiled`` (codegen2-torch inference profile, with
or without the opt-in torch serving intrinsics, with or without torch.compile).
One worker subprocess per cell so torch state never leaks between cells, plus
an fp32 CPU axon-vs-HF numerics check (max diff + argmax agreement).

Usage:
    python scripts/bench_encoder_torch.py --model privacy-filter \
        [--batch-sizes 1 4 16] [--seq-len 128 256 512] [--variants ...] [--check]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

PRESETS = {
    "privacy-filter": {
        "axon": "synapse/models/privacy-filter/generic-privacy-filter.axon",
        "hf_dir": "models/openai/privacy-filter",
        "checkpoint_dir": "models/openai/privacy-filter/opf",
        # the architecture is native in transformers but only maps through the
        # explicit class (Auto*ForMaskedLM does not list it)
        "hf_model_code": "from transformers import OpenAIPrivacyFilterForTokenClassification as _HF\nmodel = _HF.from_pretrained(str(HF_DIR), dtype=torch_dtype).to('cuda').eval()",
        "hf_check_code": "from transformers import OpenAIPrivacyFilterForTokenClassification as _HF\nhf = _HF.from_pretrained(str(HF_DIR), dtype=torch.float32).eval()",
    },
    "modernbert": {
        "axon": "synapse/models/bert/generic-modernbert.axon",
        "hf_dir": "models/answerdotai/ModernBERT-base",
        "checkpoint_dir": "models/answerdotai/ModernBERT-base",
        "hf_model_code": "from transformers import AutoModelForMaskedLM as _HF\nmodel = _HF.from_pretrained(str(HF_DIR), dtype=torch_dtype).to('cuda').eval()",
        "hf_check_code": "from transformers import AutoModelForMaskedLM as _HF\nhf = _HF.from_pretrained(str(HF_DIR), dtype=torch.float32).eval()",
    },
}

ALL_VARIANTS = ("hf", "hf-compiled", "axon", "axon-intrinsics", "axon-compiled")

# PII-style prompt pool; tiled/repeated to fill the requested sequence length.
PROMPTS = (
    "My name is Wolfgang and I live in Berlin.",
    "Email me at wolfgang.smith@example.com or call +49 30 1234567.",
    "The patient record lists a diagnosis of hypertension on 2024-03-11.",
    "Credit card 4111 1111 1111 1111 expires 08/27, cvv 123.",
    "Please ship the order to 1600 Pennsylvania Avenue, Washington DC.",
    "Her social security number is 123-45-6789 and her IP is 192.168.1.44.",
    "Meeting notes: the API key sk-abc123 was rotated on Tuesday.",
    "Contact Dr. Anna Mueller at the clinic on Hauptstrasse 12, Munich.",
)


# ---------------------------------------------------------------------------
# Worker (one variant/batch/seq per subprocess)
# ---------------------------------------------------------------------------

_WORKER = r'''
import json, sys, time
import torch

preset, variant, batch, seq, duration, warmup, dtype = (
    sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]),
    float(sys.argv[5]), int(sys.argv[6]), sys.argv[7],
)
torch_dtype = getattr(torch, dtype)

sys.path.insert(0, sys.argv[8])
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("bench_encoder_torch", sys.argv[8] + "/scripts/bench_encoder_torch.py")
_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
PROMPTS, PRESETS = _mod.PROMPTS, _mod.PRESETS

spec = PRESETS[preset]
from pathlib import Path
HF_DIR = Path(spec["hf_dir"])
MODEL_PATH = Path(spec["axon"])
CHECKPOINT_DIR = Path(spec["checkpoint_dir"])

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(HF_DIR))
ids = []
i = 0
while len(ids) < seq:
    chunk = tok(PROMPTS[i % len(PROMPTS)], add_special_tokens=False)["input_ids"]
    ids.extend(chunk[: seq - len(ids)] if len(chunk) > seq - len(ids) else chunk)
    i += 1
input_ids = torch.tensor([ids[:seq]] * batch, dtype=torch.long, device="cuda")
tokens_per_call = batch * seq

def time_loop(fn):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    iters = 0
    while time.perf_counter() - start < duration:
        fn()
        iters += 1
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return iters, elapsed, tokens_per_call * iters / elapsed

result = {"variant": variant, "batch": batch, "seq": seq, "dtype": dtype, "compiled": False, "compile_note": None}

if variant.startswith("hf"):
    namespace = {"HF_DIR": HF_DIR, "torch_dtype": torch_dtype}
    exec(spec["hf_model_code"], namespace)
    model = namespace["model"]
    def call():
        with torch.inference_mode():
            return model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids)).logits
    if variant == "hf-compiled":
        model = torch.compile(model)
        result["compiled"] = True
else:
    from server.loading import load_torch_model
    intrinsics = "codegen2-torch" if variant == "axon-intrinsics" else None
    model = load_torch_model(
        MODEL_PATH, checkpoint_dir=CHECKPOINT_DIR, dtype=dtype, device="cuda",
        emit_profile="inference", backend_intrinsics=intrinsics,
    )
    def call():
        with torch.inference_mode():
            out = model.forward(input_ids=input_ids)
            return out if torch.is_tensor(out) else out.get("logits", out)
    if variant == "axon-compiled":
        model.forward = torch.compile(model.forward)
        result["compiled"] = True

# one correctness probe (values only meaningful against a second variant run)
probe = call().detach().float().cpu()
result["probe_checksum"] = float(probe[:, : min(seq, 32), :].sum())

iters, elapsed, tps = time_loop(call)
result.update({"iters": iters, "seconds": elapsed, "tokens_per_s": tps,
               "ms_per_call": 1000.0 * elapsed / iters, "tokens_per_call": tokens_per_call})
print("RESULT " + json.dumps(result))
'''


_CHECK_WORKER = r'''
import sys
import torch
preset = sys.argv[1]
sys.path.insert(0, sys.argv[2])
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("bench_encoder_torch", sys.argv[2] + "/scripts/bench_encoder_torch.py")
_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
PROMPTS, PRESETS = _mod.PROMPTS, _mod.PRESETS
from pathlib import Path

spec = PRESETS[preset]
HF_DIR = Path(spec["hf_dir"])
MODEL_PATH = Path(spec["axon"])
CHECKPOINT_DIR = Path(spec["checkpoint_dir"])

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(HF_DIR))
enc = tok(PROMPTS[1], return_tensors="pt")
ids, am = enc["input_ids"], enc["attention_mask"]

namespace = {"HF_DIR": HF_DIR, "torch": torch}
exec(spec["hf_check_code"], namespace)
hf = namespace["hf"]
with torch.inference_mode():
    ref = hf(input_ids=ids, attention_mask=am).logits.float()

from server.loading import load_torch_model
axon = load_torch_model(
    MODEL_PATH, checkpoint_dir=CHECKPOINT_DIR, dtype="float32", device="cpu",
    emit_profile="inference", backend_intrinsics=None,
)
with torch.inference_mode():
    out = axon.forward(input_ids=ids)
    got = out if torch.is_tensor(out) else out.get("logits", out)
diff = (got - ref).abs()
import json
print("CHECK " + json.dumps({
    "max_diff": diff.max().item(),
    "mean_diff": diff.mean().item(),
    "argmax_agreement": (got.argmax(-1) == ref.argmax(-1)).float().mean().item(),
}))
'''


def _run_cell(preset: str, variant: str, batch: int, seq: int, args: argparse.Namespace, log_dir: Path) -> dict | None:
    cmd = [
        sys.executable, "-c", _WORKER, preset, variant, str(batch), str(seq),
        str(args.duration), str(args.warmup), args.dtype, str(REPO_ROOT),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO_ROOT)
    result = None
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT "):
            result = json.loads(line[len("RESULT "):])
    if result is None:
        tail = "\n".join((proc.stderr or proc.stdout).splitlines()[-6:])
        print(f"  FAIL {variant} b{batch} s{seq}: {tail}", flush=True)
        result = {"variant": variant, "batch": batch, "seq": seq, "error": tail}
    with (log_dir / "results.jsonl").open("a") as handle:
        handle.write(json.dumps(result) + "\n")
    return result


def _numerics_check(preset: str, log_dir: Path) -> None:
    """Axon (fp32, CPU) vs HF (fp32, CPU) argmax agreement on a real prompt."""
    cmd = [sys.executable, "-c", _CHECK_WORKER, preset, str(REPO_ROOT)]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO_ROOT)
    line = next((l for l in proc.stdout.splitlines() if l.startswith("CHECK ")), None)
    payload = json.loads(line[len("CHECK "):]) if line else {"error": (proc.stderr or proc.stdout)[-800:]}
    with (log_dir / "results.jsonl").open("a") as handle:
        handle.write(json.dumps({"kind": "check", "model": preset, **payload}) + "\n")
    print(f"numerics[{preset}]: {payload}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(PRESETS), required=True)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--seq-len", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument("--variants", nargs="+", default=list(ALL_VARIANTS))
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--check", action="store_true", help="run the fp32 axon-vs-HF numerics check first")
    args = parser.parse_args(argv)

    log_dir = Path(args.log_dir or f"log/serving-families-20261128/offline/{args.model}")
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "results.jsonl").open("a") as handle:
        handle.write(json.dumps({"kind": "meta", "argv": argv, "started": time.time()}) + "\n")

    if args.check:
        _numerics_check(args.model, log_dir)

    rows: list[dict] = []
    for variant in args.variants:
        for seq in args.seq_len:
            for batch in args.batch_sizes:
                print(f"[{args.model}][{variant}] seq={seq} batch={batch} ...", flush=True)
                result = _run_cell(args.model, variant, batch, seq, args, log_dir)
                if result and "tokens_per_s" in result:
                    rows.append(result)
                    print(
                        f"  {result['tokens_per_s']:.0f} tok/s"
                        f"  ({result['ms_per_call']:.1f} ms/call, compiled={result['compiled']})",
                        flush=True,
                    )

    if rows:
        print(f"\n{'variant':<18}{'seq':>6}{'batch':>7}{'tok/s':>12}{'ms/call':>10}")
        for row in rows:
            print(
                f"{row['variant']:<18}{row['seq']:>6}{row['batch']:>7}"
                f"{row['tokens_per_s']:>12.0f}{row['ms_per_call']:>10.1f}"
            )


if __name__ == "__main__":
    main()
