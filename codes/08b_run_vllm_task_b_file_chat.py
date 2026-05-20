#!/usr/bin/env python3
import argparse
import json
import os
import time
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

ROOT = Path(os.path.expanduser("~/clintrust_mimic"))

def read_jsonl(path, limit=None):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows

def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def build_chat_prompt(tokenizer, user_prompt):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a careful clinical NLP evaluator. "
                "Return ONLY valid JSON. "
                "Do not write explanations. "
                "Do not write notes. "
                "Do not use markdown fences. "
                "Do not continue or copy the medication list. "
                "Your first character must be { and your last character must be }."
            ),
        },
        {
            "role": "user",
            "content": (
                user_prompt
                + "\n\nReturn ONLY this JSON object and nothing else:\n"
                + '{\n  "continued": [],\n  "started": [],\n  "stopped": [],\n  "dose_changed": [],\n  "uncertain": []\n}'
            ),
        },
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input_file", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    args = ap.parse_args()

    out_dir = ROOT / "results/phase4_n1000" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading tokenizer: {args.model}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)

    rows = read_jsonl(args.input_file, limit=args.limit)
    prompts = [build_chat_prompt(tokenizer, r["prompt"]) for r in rows]

    print(f"[INFO] Loading model: {args.model}", flush=True)
    print(f"[INFO] Input file: {args.input_file}", flush=True)
    print(f"[INFO] Samples: {len(rows)}", flush=True)
    print(f"[INFO] Output dir: {out_dir}", flush=True)

    llm = LLM(
        model=args.model,
        tokenizer=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        disable_log_stats=True,
    )

    sampling = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    start_time = time.strftime("%Y-%m-%d %H:%M:%S")
    outputs = llm.generate(prompts, sampling)

    out_rows = []
    for row, out in zip(rows, outputs):
        text = out.outputs[0].text if out.outputs else ""
        out_rows.append({
            "task": "task_b",
            "model": args.model,
            "note_id": row.get("note_id"),
            "subject_id": row.get("subject_id"),
            "hadm_id": row.get("hadm_id"),
            "reference": row.get("reference"),
            "model_output": text,
        })

    out_path = out_dir / f"task_b_outputs_n{len(out_rows)}.jsonl"
    write_jsonl(out_path, out_rows)

    summary = {
        "model": args.model,
        "tag": args.tag,
        "task": "task_b",
        "input_file": args.input_file,
        "n": len(out_rows),
        "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "prompt_mode": "chat_template_json_only",
        "start_time": start_time,
        "end_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "output_file": str(out_path),
    }
    with open(out_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("[DONE]", out_path, flush=True)
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
