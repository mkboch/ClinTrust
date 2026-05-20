#!/usr/bin/env python3
import argparse, json, time
from pathlib import Path
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

TASK_A_SCHEMA = {
    "discharge_diagnoses": [],
    "discharge_medications": [],
    "discharge_instructions": "",
    "followup_instructions": ""
}

TASK_C_SCHEMA = {
    "newly_documented_diagnoses": [],
    "persistent_diagnoses": [],
    "reappearing_diagnoses": [],
    "not_redocumented_diagnoses": [],
    "newly_documented_medications": [],
    "persistent_medications": [],
    "dropped_medications": [],
    "uncertain": []
}

def read_jsonl(path, limit=None):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows

def task_a_prompt(row):
    bhc = row.get("input", {}).get("brief_hospital_course", "")
    return f"""You are performing clinical discharge endpoint extraction.

Use only the provided Brief Hospital Course.
Return ONLY one valid JSON object.
Do not include markdown, code fences, explanations, or thinking text.

Required JSON schema:
{json.dumps(TASK_A_SCHEMA, ensure_ascii=False)}

Brief Hospital Course:
{bhc}
"""

def task_c_prompt(row):
    admissions = row.get("input", {}).get("admissions", [])
    admissions_txt = json.dumps(admissions, ensure_ascii=False, indent=2)
    return f"""You are performing longitudinal clinical note tracking.

Below are discharge diagnoses and discharge medications from repeated admissions for the same patient in chronological order.

Identify:
- newly documented diagnoses
- persistent diagnoses
- reappearing diagnoses
- diagnoses not redocumented later
- newly documented medications
- persistent medications
- dropped medications
- uncertain items

Do not claim that a diagnosis is clinically resolved only because it is absent from a later note.
Use "not_redocumented_diagnoses" for diagnoses absent from later notes.
Return ONLY one valid JSON object.
Do not include markdown, code fences, explanations, or thinking text.

Required JSON schema:
{json.dumps(TASK_C_SCHEMA, ensure_ascii=False)}

Admissions:
{admissions_txt}
"""

def make_messages(task, row):
    system = "You are a careful clinical information extraction system. Output only valid JSON."
    user = task_a_prompt(row) if task == "task_a" else task_c_prompt(row)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True, choices=["task_a", "task_c"])
    ap.add_argument("--input_file", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    outfile = outdir / f"{args.task}_outputs_n{args.limit}.jsonl"
    summary_file = outdir / "run_summary.json"

    rows = read_jsonl(args.input_file, args.limit)
    print(f"[INFO] task={args.task} tag={args.tag} rows={len(rows)}")
    print(f"[INFO] model={args.model}")
    print(f"[INFO] output={outfile}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
        use_fast=True,
    )
    prompts = []
    for row in rows:
        messages = make_messages(args.task, row)
        try:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        except Exception:
            prompt = messages[0]["content"] + "\n\n" + messages[1]["content"]
        prompts.append(prompt)

    llm = LLM(
        model=args.model,
        tokenizer=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )

    sampling = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        stop=["</s>", "<|im_end|>", "<|endoftext|>"]
    )

    start = time.strftime("%Y-%m-%d %H:%M:%S")
    outputs = llm.generate(prompts, sampling)
    end = time.strftime("%Y-%m-%d %H:%M:%S")

    with open(outfile, "w", encoding="utf-8") as f:
        for row, out in zip(rows, outputs):
            rec = {
                "task": args.task,
                "model": args.model,
                "tag": args.tag,
                "note_id": row.get("note_id"),
                "subject_id": row.get("subject_id"),
                "hadm_id": row.get("hadm_id"),
                "num_admissions_in_context": row.get("num_admissions_in_context"),
                "reference": row.get("reference"),
                "model_output": out.outputs[0].text if out.outputs else "",
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "task": args.task,
        "model": args.model,
        "tag": args.tag,
        "input_file": args.input_file,
        "n": len(rows),
        "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "start_time": start,
        "end_time": end,
        "output_file": str(outfile),
    }
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[DONE]", outfile)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
