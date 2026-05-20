import argparse, json, os, re, time
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

TASK_SCHEMAS = {
    "task_d": {
        "followup_instructions": [],
        "transitional_issues": [],
        "discharge_planning_needs": [],
        "uncertain": [],
    },
    "task_e": {
        "discharge_condition": "",
        "clinical_status_at_discharge": [],
        "discharge_readiness_factors": [],
        "uncertain": [],
    },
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

def build_prompt(row):
    task = row["task"]
    brief = row["input"]["brief_hospital_course"]
    schema = TASK_SCHEMAS[task]

    if task == "task_d":
        instruction = (
            "You are extracting discharge planning information from a hospital-course section. "
            "Use only the provided Brief Hospital Course. Do not invent details. "
            "Return ONLY valid JSON with exactly these keys: "
            "followup_instructions, transitional_issues, discharge_planning_needs, uncertain. "
            "Each value must be a list of short strings. Use [] if unsupported."
        )
    elif task == "task_e":
        instruction = (
            "You are extracting discharge condition information from a hospital-course section. "
            "Use only the provided Brief Hospital Course. Do not invent details. "
            "Return ONLY valid JSON with exactly these keys: "
            "discharge_condition, clinical_status_at_discharge, discharge_readiness_factors, uncertain. "
            "discharge_condition must be a short string. The other values must be lists of short strings. "
            "Use an empty string or [] if unsupported."
        )
    else:
        raise ValueError(task)

    return (
        f"{instruction}\n\n"
        f"Required JSON schema example:\n{json.dumps(schema, ensure_ascii=False)}\n\n"
        f"Brief Hospital Course:\n{brief}\n\n"
        f"Return ONLY the JSON object."
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input_file", required=True)
    ap.add_argument("--task", required=True, choices=["task_d", "task_e"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--output_file", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--max_tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    ap.add_argument("--enforce_eager", action="store_true")
    args = ap.parse_args()

    rows = read_jsonl(args.input_file, args.limit)
    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] task={args.task} tag={args.tag} rows={len(rows)}")
    print(f"[INFO] model={args.model}")
    print(f"[INFO] output={out_path}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = []
    for r in rows:
        content = build_prompt(r)
        messages = [
            {"role": "system", "content": "You are a careful clinical information extraction system. Return only valid JSON."},
            {"role": "user", "content": content},
        ]
        try:
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            prompt = content
        prompts.append(prompt)

    llm = LLM(
        model=args.model,
        tokenizer=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
    )

    sampling = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        stop=None,
    )

    start = time.time()
    outputs = llm.generate(prompts, sampling)
    elapsed = time.time() - start

    with out_path.open("w", encoding="utf-8") as f:
        for row, out in zip(rows, outputs):
            text = out.outputs[0].text if out.outputs else ""
            rec = {
                "task": args.task,
                "model": args.model,
                "tag": args.tag,
                "note_id": row.get("note_id"),
                "subject_id": row.get("subject_id"),
                "hadm_id": row.get("hadm_id"),
                "reference": row.get("reference"),
                "model_output": text,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "task": args.task,
        "tag": args.tag,
        "model": args.model,
        "input_file": args.input_file,
        "output_file": str(out_path),
        "rows": len(rows),
        "elapsed_sec": elapsed,
        "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }
    (out_path.parent / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[DONE]", json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
