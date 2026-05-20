import argparse, json, os, re, time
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


def first_text(row, keys):
    for k in keys:
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def build_prompt(row, task):
    # Prefer existing task prompt if present.
    for k in ["prompt", "input_prompt", "user_prompt"]:
        if isinstance(row.get(k), str) and row[k].strip():
            base = row[k].strip()
            if task == "task_a":
                return (
                    "Return ONLY the final valid JSON object. Do not include reasoning, markdown, or code fences.\n"
                    "Required JSON keys: discharge_diagnoses, discharge_medications, discharge_instructions, followup_instructions.\n\n"
                    + base
                )
            return (
                "Return ONLY the final valid JSON object. Do not include reasoning, markdown, or code fences.\n"
                "Required JSON keys: newly_documented_diagnoses, persistent_diagnoses, reappearing_diagnoses, "
                "not_redocumented_diagnoses, newly_documented_medications, persistent_medications, dropped_medications, uncertain.\n\n"
                + base
            )

    if task == "task_a":
        bhc = first_text(row, [
            "brief_hospital_course",
            "brief_hospital_course_text",
            "hospital_course",
            "input_text",
            "source_text",
            "text",
        ])
        if not bhc:
            bhc = json.dumps(row, ensure_ascii=False)

        return f"""You are extracting discharge endpoints from a clinical discharge summary.

Use only the Brief Hospital Course. Return ONLY valid JSON with exactly these keys:
{json.dumps(TASK_A_SCHEMA)}

Brief Hospital Course:
{bhc}
"""

    # task_c
    context = ""
    if isinstance(row.get("admissions"), list):
        parts = []
        for i, adm in enumerate(row["admissions"], 1):
            parts.append(f"Admission {i}:")
            if isinstance(adm, dict):
                for k in ["charttime", "discharge_diagnosis", "discharge_diagnoses", "discharge_medications"]:
                    if adm.get(k):
                        parts.append(f"{k}: {adm[k]}")
            else:
                parts.append(str(adm))
        context = "\n".join(parts)
    elif isinstance(row.get("reference"), dict):
        context = json.dumps(row["reference"], ensure_ascii=False, indent=2)
    else:
        context = first_text(row, ["longitudinal_context", "context", "input_text", "source_text", "text"])
        if not context:
            context = json.dumps(row, ensure_ascii=False)

    return f"""You are evaluating longitudinal clinical note tracking.

Below are discharge diagnoses and discharge medications from repeated admissions for the same patient in chronological order.

Identify:
- newly documented diagnoses
- persistent diagnoses
- reappearing diagnoses
- not redocumented diagnoses
- newly documented medications
- persistent medications
- dropped medications
- uncertain items

Do not claim that a diagnosis is clinically resolved only because it is absent from a later note. Use not_redocumented instead.

Return ONLY valid JSON with exactly these keys:
{json.dumps(TASK_C_SCHEMA)}

Longitudinal patient context:
{context}
"""


def apply_chat(tokenizer, prompt):
    messages = [
        {
            "role": "system",
            "content": "You are a clinical information extraction system. Output only valid JSON. No reasoning. No markdown."
        },
        {
            "role": "user",
            "content": prompt
        }
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            return prompt
    except Exception:
        return prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model_tag", required=True)
    ap.add_argument("--task", required=True, choices=["task_a", "task_c"])
    ap.add_argument("--input_file", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--max_tokens", type=int, default=1536)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.88)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    output_file = os.path.join(args.output_dir, f"{args.task}_outputs_n{args.limit or 'all'}.jsonl")
    run_summary_file = os.path.join(args.output_dir, "run_summary.json")

    rows = read_jsonl(args.input_file, args.limit)
    print(f"[INFO] model={args.model}", flush=True)
    print(f"[INFO] tag={args.model_tag}", flush=True)
    print(f"[INFO] task={args.task}", flush=True)
    print(f"[INFO] rows={len(rows)}", flush=True)
    print(f"[INFO] output={output_file}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = [apply_chat(tokenizer, build_prompt(r, args.task)) for r in rows]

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
    )

    start = time.strftime("%Y-%m-%d %H:%M:%S")
    outputs = llm.generate(prompts, sampling)
    end = time.strftime("%Y-%m-%d %H:%M:%S")

    with open(output_file, "w", encoding="utf-8") as f:
        for row, out in zip(rows, outputs):
            text = out.outputs[0].text if out.outputs else ""
            rec = {
                "task": args.task,
                "model": args.model,
                "model_tag": args.model_tag,
                "note_id": row.get("note_id"),
                "subject_id": row.get("subject_id"),
                "hadm_id": row.get("hadm_id"),
                "num_admissions_in_context": row.get("num_admissions_in_context"),
                "reference": row.get("reference"),
                "model_output": text,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "model": args.model,
        "model_tag": args.model_tag,
        "task": args.task,
        "input_file": args.input_file,
        "output_file": output_file,
        "n": len(rows),
        "start_time": start,
        "end_time": end,
        "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }

    with open(run_summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[DONE] {output_file}", flush=True)


if __name__ == "__main__":
    main()
