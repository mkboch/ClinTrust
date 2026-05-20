#!/usr/bin/env python3
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path.home() / "clintrust_mimic"
HF_HUB = Path("/home/manikm/lab_chatbot_h100/cache/hf/hub")
TASK_FILE = ROOT / "data/processed/task_b_n1000/task_b_n1000.jsonl"

PREFERRED_PATTERNS = [
    "Meta-Llama", "Llama", "mistral", "Mistral", "gemma", "Gemma",
    "Phi", "phi", "DeepSeek", "deepseek", "Yi", "Mixtral"
]

EXCLUDE_PATTERNS = ["Qwen", "BAAI"]

def resolve_link(p: Path):
    try:
        return p.resolve(strict=True)
    except Exception:
        return None

def snapshot_is_complete(snapshot: Path):
    config = snapshot / "config.json"
    if not config.exists():
        return False, "missing config.json", 0, 0

    index = snapshot / "model.safetensors.index.json"
    direct = list(snapshot.glob("*.safetensors"))

    if index.exists():
        try:
            data = json.loads(index.read_text(encoding="utf-8"))
            weight_map = data.get("weight_map", {})
            expected = sorted(set(weight_map.values()))
            missing = []
            total_size = 0
            for fname in expected:
                p = snapshot / fname
                real = resolve_link(p)
                if real is None or not real.exists():
                    missing.append(fname)
                else:
                    total_size += real.stat().st_size
            if missing:
                return False, f"missing {len(missing)} weight shards", len(expected) - len(missing), round(total_size / 1e9, 2)
            return True, "complete indexed safetensors", len(expected), round(total_size / 1e9, 2)
        except Exception as e:
            return False, f"bad index: {e}", 0, 0

    if direct:
        total_size = 0
        ok_count = 0
        for p in direct:
            real = resolve_link(p)
            if real and real.exists():
                ok_count += 1
                total_size += real.stat().st_size
        if ok_count > 0:
            return True, "complete direct safetensors", ok_count, round(total_size / 1e9, 2)

    pytorch = list(snapshot.glob("*.bin"))
    if pytorch:
        total_size = sum((resolve_link(p) or p).stat().st_size for p in pytorch if (resolve_link(p) or p).exists())
        return True, "pytorch bin weights present", len(pytorch), round(total_size / 1e9, 2)

    return False, "no model weights found", 0, 0

def discover_models():
    candidates = []
    if not HF_HUB.exists():
        return []

    for model_dir in sorted(HF_HUB.glob("models--*")):
        name = model_dir.name
        if any(x.lower() in name.lower() for x in EXCLUDE_PATTERNS):
            continue
        if not any(x.lower() in name.lower() for x in PREFERRED_PATTERNS):
            continue

        snap_root = model_dir / "snapshots"
        if not snap_root.exists():
            continue

        for snap in sorted(snap_root.iterdir()):
            if not snap.is_dir():
                continue
            ok, reason, nweights, size_gb = snapshot_is_complete(snap)
            candidates.append({
                "name": name,
                "snapshot": str(snap),
                "complete": ok,
                "reason": reason,
                "num_weight_files": nweights,
                "size_gb": size_gb,
            })

    def score(c):
        name = c["name"].lower()
        # Prefer smaller complete non-Qwen instruction/chat models first.
        s = 0
        if c["complete"]:
            s += 1000
        if "instruct" in name or "chat" in name:
            s += 100
        if "mistral" in name:
            s += 50
        if "gemma" in name:
            s += 45
        if "phi" in name:
            s += 40
        if "llama" in name:
            s += 35
        size = c.get("size_gb") or 999
        s -= size
        return s

    return sorted(candidates, key=score, reverse=True)

def run_cmd(cmd, env=None):
    print("\n===== RUNNING =====")
    print(" ".join(str(x) for x in cmd), flush=True)
    p = subprocess.run(cmd, env=env)
    if p.returncode != 0:
        raise SystemExit(p.returncode)

def main():
    out_dir = ROOT / "results/phase4_n1000/non_qwen_model_search"
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = discover_models()
    (out_dir / "non_qwen_cached_model_candidates.json").write_text(json.dumps(candidates, indent=2), encoding="utf-8")

    print("===== COMPLETE / PARTIAL NON-QWEN LOCAL MODEL CANDIDATES =====")
    if not candidates:
        print("No non-Qwen candidate snapshots found in:", HF_HUB)
        print("[STOP] Add/download another model family first, or provide its local snapshot path.")
        return

    for c in candidates[:20]:
        print(json.dumps(c, indent=2))

    complete = [c for c in candidates if c["complete"]]
    if not complete:
        print("\n[STOP] Non-Qwen model folders exist, but none are complete.")
        print("Saved candidate report:", out_dir / "non_qwen_cached_model_candidates.json")
        return

    chosen = complete[0]
    model_path = chosen["snapshot"]
    safe_name = chosen["name"].replace("models--", "").replace("--", "_").replace("/", "_")
    tag = f"non_qwen_{safe_name}_n1000"

    print("\n===== SELECTED NON-QWEN MODEL =====")
    print(json.dumps(chosen, indent=2))
    print("Tag:", tag)

    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": "1",
        "HF_HOME": "/home/manikm/lab_chatbot_h100/cache/hf",
        "HF_HUB_CACHE": "/home/manikm/lab_chatbot_h100/cache/hf/hub",
        "XDG_CACHE_HOME": "/tmp/manikm_cache",
        "TMPDIR": "/tmp",
        "VLLM_CACHE_ROOT": "/tmp/manikm_vllm_cache",
        "VLLM_USE_V1": "0",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "HF_HUB_OFFLINE": "1",
    })

    run_cmd([
        sys.executable,
        str(ROOT / "codes/08b_run_vllm_task_b_file_chat.py"),
        "--model", model_path,
        "--input_file", str(TASK_FILE),
        "--tag", tag,
        "--limit", "1000",
        "--max_model_len", "8192",
        "--max_tokens", "2048",
        "--temperature", "0.0",
        "--gpu_memory_utilization", "0.90",
    ], env=env)

    output_file = ROOT / "results/phase4_n1000" / tag / "task_b_outputs_n1000.jsonl"

    run_cmd([
        sys.executable,
        str(ROOT / "codes/08b_eval_task_b_any_file_robust.py"),
        "--file", str(output_file),
        "--tag", tag,
    ], env=env)

    eval_summary = ROOT / "results/phase4_n1000" / f"{tag}_eval" / "task_b_eval_summary.txt"
    print("\n===== NON-QWEN MODEL RESULT SUMMARY =====")
    print(eval_summary.read_text(encoding="utf-8"))

    final_info = {
        "selected_model": chosen,
        "tag": tag,
        "output_file": str(output_file),
        "eval_summary": str(eval_summary),
    }
    (out_dir / "selected_non_qwen_model_run.json").write_text(json.dumps(final_info, indent=2), encoding="utf-8")
    print("[DONE] Selected model run info:", out_dir / "selected_non_qwen_model_run.json")

if __name__ == "__main__":
    main()
