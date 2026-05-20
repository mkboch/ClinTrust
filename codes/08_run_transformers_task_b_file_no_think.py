#!/usr/bin/env python3
import argparse
import json
import os
import time
from pathlib import Path
from tqdm import tqdm

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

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
                "Do not write reasoning. "
                "Do not use <think> tags. "
                "Your first character must be { and your last character must be }."
            )
        },
        {
            "role": "user",
            "content": user_prompt + "\n\nImportant: Return ONLY the JSON object. No <think>. No prose."
        }
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input_file", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    args = ap.parse_args()

    out_dir = ROOT / "results/phase4_n1000" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Loading tokenizer:", args.model, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)

    print("[INFO] Loading model:", args.model, flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
        local_files_only=True,
    )
    model.eval()

    rows = read_jsonl(args.input_file, limit=args.limit)
    outputs = []
    start_time = time.strftime("%Y-%m-%d %H:%M:%S")

    print(f"[INFO] Running Task B no-think: {len(rows)} samples", flush=True)
    for row in tqdm(rows, total=len(rows)):
        prompt = build_chat_prompt(tokenizer, row["prompt"])
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.eos_token_id,
            )

        new_tokens = gen[0][inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        outputs.append({
            "task": "task_b",
            "model": args.model,
            "note_id": row.get("note_id"),
            "subject_id": row.get("subject_id"),
            "hadm_id": row.get("hadm_id"),
            "reference": row.get("reference"),
            "model_output": text,
        })

    out_path = out_dir / f"task_b_outputs_n{len(outputs)}.jsonl"
    write_jsonl(out_path, outputs)

    summary = {
        "model": args.model,
        "tag": args.tag,
        "task": "task_b",
        "input_file": args.input_file,
        "n": len(outputs),
        "max_new_tokens": args.max_new_tokens,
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
