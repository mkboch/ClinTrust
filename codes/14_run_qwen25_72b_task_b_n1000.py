#!/usr/bin/env python3
import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

ROOT = Path.home() / "clintrust_mimic"

SCHEMA_TEXT = """{
  "continued": [],
  "started": [],
  "stopped": [],
  "dose_changed": [],
  "uncertain": []
}"""

SYSTEM_PROMPT = (
    "You are a careful clinical medication reconciliation assistant. "
    "Return ONLY one valid JSON object. Do not use markdown. Do not explain. "
    "Every key must be present. Each value must be a JSON list of strings."
)

def gpu_memory_used():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            text=True
        )
        used = {}
        for line in out.strip().splitlines():
            idx, mem = [x.strip() for x in line.split(",")]
            used[int(idx)] = int(mem)
        return used
    except Exception as e:
        print(f"[WARN] Could not check GPU memory: {e}")
        return {}

def load_jsonl(path, limit):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows

def make_prompt(tokenizer, row):
    user_prompt = row.get("prompt", "")

    # Strong JSON-only wrapper. Keep original task content but make output contract stricter.
    user_prompt = (
        "Complete the medication reconciliation task below.\n\n"
        "Return ONLY valid JSON with exactly this schema:\n"
        f"{SCHEMA_TEXT}\n\n"
        "Rules:\n"
        "- Do not include markdown fences.\n"
        "- Do not include explanation.\n"
        "- Do not include text before or after the JSON.\n"
        "- Use strings only inside lists.\n"
        "- For dose_changed, write one string per medication, for example: "
        "\"metoprolol: 50 mg daily -> 25 mg BID\".\n\n"
        + user_prompt
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        # Fallback for tokenizers without chat template.
        return f"{SYSTEM_PROMPT}\n\n{user_prompt}\n\nJSON:"

def safe_tag(model_path):
    name = str(model_path).strip("/").replace("/", "__")
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    return name[-160:]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--tag", default="qwen25_72b_vllm_chat_n1000")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--max_model_len", type=int, default=8192)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.92)
    parser.add_argument("--tensor_parallel_size", type=int, default=2)
    args = parser.parse_args()

    used = gpu_memory_used()
    print("===== GPU MEMORY CHECK =====", flush=True)
    print(json.dumps(used, indent=2), flush=True)

    # Do not automatically kill GPU jobs.
    if used.get(0, 999999) > 2000 or used.get(1, 999999) > 2000:
        print("\n[STOP] Qwen2.5-72B needs both GPU 0 and GPU 1 mostly free.", flush=True)
        print("Current GPU usage suggests at least one GPU is occupied.", flush=True)
        print("I did not kill any process automatically.", flush=True)
        print("\nTo inspect the occupying process:", flush=True)
        print("nvidia-smi", flush=True)
        print("\nIf it is safe to stop your own old vLLM process, kill it manually, then rerun this same command.", flush=True)
        raise SystemExit(2)

    input_file = Path(args.input_file).expanduser().resolve()
    out_dir = ROOT / "results/phase4_n1000" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    output_file = out_dir / "task_b_outputs_n1000.jsonl"
    summary_file = out_dir / "run_summary.json"

    print("===== QWEN2.5-72B TASK B n=1000 =====", flush=True)
    print(f"[INFO] Model: {args.model}", flush=True)
    print(f"[INFO] Input file: {input_file}", flush=True)
    print(f"[INFO] Output file: {output_file}", flush=True)
    print(f"[INFO] Tensor parallel size: {args.tensor_parallel_size}", flush=True)

    rows = load_jsonl(input_file, args.limit)
    print(f"[INFO] Loaded rows: {len(rows)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
        local_files_only=True,
    )

    prompts = [make_prompt(tokenizer, r) for r in rows]

    print("[INFO] Loading vLLM engine...", flush=True)
    llm = LLM(
        model=args.model,
        tokenizer=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=False,
        disable_log_stats=True,
    )

    sampling = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        stop=[],
    )

    start = time.strftime("%Y-%m-%d %H:%M:%S")
    print("[INFO] Starting generation...", flush=True)
    outputs = llm.generate(prompts, sampling)

    with open(output_file, "w", encoding="utf-8") as f:
        for i, (row, out) in enumerate(zip(rows, outputs)):
            text = out.outputs[0].text if out.outputs else ""
            rec = dict(row)
            rec["idx"] = i
            rec["model"] = args.model
            rec["tag"] = args.tag
            rec["prediction"] = text
            rec["raw_output"] = text
            rec["output"] = text
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    end = time.strftime("%Y-%m-%d %H:%M:%S")
    summary = {
        "model": args.model,
        "tag": args.tag,
        "task": "task_b",
        "input_file": str(input_file),
        "n": len(rows),
        "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "start_time": start,
        "end_time": end,
        "output_file": str(output_file),
    }
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[DONE] Output: {output_file}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
