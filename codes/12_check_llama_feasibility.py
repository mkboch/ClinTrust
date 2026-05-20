#!/usr/bin/env python3
import json
import os
import subprocess
from pathlib import Path

ROOT = Path.home() / "clintrust_mimic"

SEARCH_ROOTS = [
    Path("/home/manikm/lab_chatbot_h100/cache/hf/hub"),
    Path("/home/manikm/.cache/huggingface/hub"),
    Path("/tmp/manikm_hf_llama/hub"),
    Path("/tmp/manikm_hf_mistral/hub"),
]

LLAMA_PATTERNS = [
    "models--meta-llama",
    "models--Meta-Llama",
    "models--NousResearch--Meta-Llama",
    "models--hugging-quants--Meta-Llama",
    "models--neuralmagic--Meta-Llama",
    "models--TheBloke--Llama",
    "models--unsloth--Llama",
    "models--casperhansen--llama",
]

def run(cmd):
    print("\n===== " + " ".join(cmd) + " =====")
    subprocess.run(cmd)

def resolve(p: Path):
    try:
        return p.resolve(strict=True)
    except Exception:
        return None

def snapshot_complete(snapshot: Path):
    config = snapshot / "config.json"
    if not config.exists():
        return False, "missing config.json", 0, 0

    index = snapshot / "model.safetensors.index.json"
    safes = list(snapshot.glob("*.safetensors"))
    bins = list(snapshot.glob("*.bin"))

    if index.exists():
        try:
            data = json.loads(index.read_text(encoding="utf-8"))
            expected = sorted(set(data.get("weight_map", {}).values()))
            missing = []
            total = 0
            for fname in expected:
                p = snapshot / fname
                r = resolve(p)
                if r is None or not r.exists():
                    missing.append(fname)
                else:
                    total += r.stat().st_size
            return len(missing) == 0, f"indexed safetensors, missing={len(missing)}", len(expected) - len(missing), round(total / 1e9, 2)
        except Exception as e:
            return False, f"bad index: {e}", 0, 0

    if safes:
        total = 0
        ok = 0
        for p in safes:
            r = resolve(p)
            if r and r.exists():
                ok += 1
                total += r.stat().st_size
        return ok > 0, "direct safetensors", ok, round(total / 1e9, 2)

    if bins:
        total = 0
        ok = 0
        for p in bins:
            r = resolve(p)
            if r and r.exists():
                ok += 1
                total += r.stat().st_size
        return ok > 0, "pytorch bin", ok, round(total / 1e9, 2)

    return False, "no weights found", 0, 0

print("===== DISK STATUS =====")
run(["df", "-h", "/home", "/tmp", "/var/lib/docker"])

print("\n===== GPU STATUS =====")
run(["nvidia-smi"])

print("\n===== FIND LOCAL LLAMA SNAPSHOTS =====")
candidates = []
for root in SEARCH_ROOTS:
    if not root.exists():
        continue
    for model_dir in sorted(root.glob("models--*")):
        name = model_dir.name
        if not any(p.lower() in name.lower() for p in LLAMA_PATTERNS):
            continue
        snap_root = model_dir / "snapshots"
        if not snap_root.exists():
            continue
        for snap in sorted(snap_root.iterdir()):
            if not snap.is_dir():
                continue
            ok, reason, nweights, size_gb = snapshot_complete(snap)
            candidates.append({
                "model_dir": str(model_dir),
                "snapshot": str(snap),
                "complete": ok,
                "reason": reason,
                "num_weight_files_present": nweights,
                "size_gb": size_gb,
            })

if not candidates:
    print("No local LLaMA snapshots found.")
else:
    for c in candidates:
        print(json.dumps(c, indent=2))

out = ROOT / "results/phase4_n1000/llama_feasibility"
out.mkdir(parents=True, exist_ok=True)
(out / "llama_snapshot_candidates.json").write_text(json.dumps(candidates, indent=2), encoding="utf-8")

complete = [c for c in candidates if c["complete"]]
print("\n===== FEASIBILITY DECISION =====")
if complete:
    print("At least one complete local LLaMA snapshot exists.")
    print("Next step: run it on Task B n=1000.")
    print("Best candidate:")
    print(json.dumps(sorted(complete, key=lambda x: x["size_gb"], reverse=True)[0], indent=2))
else:
    print("No complete local LLaMA model is available.")
    print("A large LLaMA download is probably not possible right now because /home is almost full and /tmp has limited space.")
    print("For Llama-70B, we need either a pre-existing cache, a large writable disk, or a quantized model small enough for available storage.")

print(f"\n[DONE] Candidate report: {out / 'llama_snapshot_candidates.json'}")
