#!/usr/bin/env python3
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path.home() / "clintrust_mimic"
MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"
HF_HOME = Path("/tmp/manikm_hf_mistral")
TASK_FILE = ROOT / "data/processed/task_b_n1000/task_b_n1000.jsonl"
TAG = "mistral_7b_instruct_v03_chat_n1000"

def run(cmd, env=None):
    print("\n===== RUNNING =====")
    print(" ".join(str(x) for x in cmd), flush=True)
    p = subprocess.run(cmd, env=env)
    if p.returncode != 0:
        raise SystemExit(p.returncode)

def main():
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": "1",
        "HF_HOME": str(HF_HOME),
        "HF_HUB_CACHE": str(HF_HOME / "hub"),
        "TRANSFORMERS_CACHE": str(HF_HOME / "hub"),
        "XDG_CACHE_HOME": "/tmp/manikm_cache",
        "TMPDIR": "/tmp",
        "VLLM_CACHE_ROOT": "/tmp/manikm_vllm_cache",
        "VLLM_USE_V1": "0",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    })

    print("===== DISK BEFORE DOWNLOAD =====", flush=True)
    run(["bash", "-lc", "df -h /tmp /home"], env=env)

    print("===== DOWNLOAD NON-QWEN MODEL FAMILY: MISTRAL =====", flush=True)
    code = f"""
from huggingface_hub import snapshot_download
path = snapshot_download(
    repo_id="{MODEL_ID}",
    cache_dir="{HF_HOME / 'hub'}",
    local_files_only=False,
    resume_download=True
)
print(path)
"""
    run([sys.executable, "-c", code], env=env)

    print("===== FIND SNAPSHOT PATH =====", flush=True)
    code = f"""
from pathlib import Path
root = Path("{HF_HOME / 'hub'}")
snaps = sorted(root.glob("models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/*"))
if not snaps:
    raise SystemExit("No Mistral snapshot found after download.")
print(snaps[-1])
"""
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    print(result.stdout, flush=True)
    if result.returncode != 0:
        print(result.stderr, flush=True)
        raise SystemExit(result.returncode)
    snapshot = result.stdout.strip().splitlines()[-1]

    print("===== RUN MISTRAL TASK B n=1000 WITH VLLM CHAT JSON-ONLY =====", flush=True)
    env["HF_HUB_OFFLINE"] = "1"
    run([
        sys.executable,
        str(ROOT / "codes/08b_run_vllm_task_b_file_chat.py"),
        "--model", snapshot,
        "--input_file", str(TASK_FILE),
        "--tag", TAG,
        "--limit", "1000",
        "--max_model_len", "8192",
        "--max_tokens", "2048",
        "--temperature", "0.0",
        "--gpu_memory_utilization", "0.90",
    ], env=env)

    print("===== EVALUATE MISTRAL TASK B n=1000 =====", flush=True)
    output_file = ROOT / "results/phase4_n1000" / TAG / "task_b_outputs_n1000.jsonl"
    run([
        sys.executable,
        str(ROOT / "codes/08b_eval_task_b_any_file_robust.py"),
        "--file", str(output_file),
        "--tag", TAG,
    ], env=env)

    print("===== MISTRAL RESULT SUMMARY =====", flush=True)
    summary = ROOT / "results/phase4_n1000" / f"{TAG}_eval" / "task_b_eval_summary.txt"
    print(summary.read_text(encoding="utf-8"))

    info_dir = ROOT / "results/phase4_n1000/non_qwen_model_search"
    info_dir.mkdir(parents=True, exist_ok=True)
    info = {
        "selected_model": {
            "name": "mistralai/Mistral-7B-Instruct-v0.3",
            "snapshot": snapshot,
            "family": "Mistral",
            "note": "Downloaded into /tmp cache, not /home."
        },
        "tag": TAG,
        "output_file": str(output_file),
        "eval_summary": str(summary),
    }
    (info_dir / "selected_non_qwen_model_run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
