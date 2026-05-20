#!/usr/bin/env python3
import argparse
import json
import os
import time
from pathlib import Path

from vllm import LLM, SamplingParams

ROOT = Path(os.path.expanduser("~/clintrust_mimic"))

TASK_FILES = {
    "task_a": ROOT / "data/processed/pilot_v3_noleak/task_a_pilot.jsonl",
    "task_b": ROOT / "data/processed/pilot_v3_noleak/task_b_pilot.jsonl",
    "task_c": ROOT / "data/processed/pilot_v3_noleak/task_c_pilot.jsonl",
}

def read_jsonl(path, limit=None):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows

def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def build_chat_prompt(tokenizer, user_prompt):
    messages = [
        {
            "role": "system",
            "content": "You are a careful clinical NLP evaluator. Return only valid JSON. Do not include explanations outside JSON."
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--tasks", nargs="+", default=["task_a", "task_b"])
    parser.add_argument("--limit_per_task", type=int, default=20)
    parser.add_argument("--max_model_len", type=int, default=8192)
    parser.add_argument("--max_tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    args = parser.parse_args()

    model_safe = args.model.replace("/", "__")
    out_dir = ROOT / "results/phase3_inference" / model_safe
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Loading model:", args.model, flush=True)
    print("[INFO] Output dir:", out_dir, flush=True)

    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype="auto",
    )

    tokenizer = llm.get_tokenizer()
    sampling = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    run_summary = {
        "model": args.model,
        "tasks": args.tasks,
        "limit_per_task": args.limit_per_task,
        "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "outputs": {}
    }

    for task in args.tasks:
        rows = read_jsonl(TASK_FILES[task], limit=args.limit_per_task)
        prompts = [build_chat_prompt(tokenizer, r["prompt"]) for r in rows]

        print(f"[INFO] Running {task}: {len(rows)} samples", flush=True)
        outputs = llm.generate(prompts, sampling)

        result_rows = []
        for row, output in zip(rows, outputs):
            text = output.outputs[0].text if output.outputs else ""
            result_rows.append({
                "task": task,
                "model": args.model,
                "note_id": row.get("note_id"),
                "subject_id": row.get("subject_id"),
                "hadm_id": row.get("hadm_id"),
                "num_admissions_in_context": row.get("num_admissions_in_context"),
                "reference": row.get("reference"),
                "model_output": text,
            })

        out_path = out_dir / f"{task}_pilot_outputs_n{len(rows)}.jsonl"
        write_jsonl(out_path, result_rows)
        run_summary["outputs"][task] = str(out_path)
        print("[DONE]", out_path, flush=True)

    run_summary["end_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(out_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2)

    print("[DONE] All requested pilot tasks completed.", flush=True)
    print(json.dumps(run_summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
