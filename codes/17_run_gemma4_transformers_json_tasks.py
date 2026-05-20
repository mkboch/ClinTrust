#!/usr/bin/env python3
import argparse, json, re, sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


TASK_SCHEMAS = {
    "task_a": {
        "discharge_diagnoses": [],
        "discharge_medications": [],
        "discharge_instructions": "",
        "followup_instructions": ""
    },
    "task_b": {
        "continued": [],
        "started": [],
        "stopped": []
    },
    "task_c": {
        "newly_documented_diagnoses": [],
        "persistent_diagnoses": [],
        "reappearing_diagnoses": [],
        "not_redocumented_diagnoses": [],
        "newly_documented_medications": [],
        "persistent_medications": [],
        "dropped_medications": [],
        "uncertain": []
    },
    "task_d": {
        "followup_actions": [],
        "followup_timing": [],
        "transitional_issues": [],
        "pending_tests": [],
        "uncertain": []
    },
    "task_e": {
        "discharge_condition": "",
        "functional_status": "",
        "disposition": "",
        "condition_evidence": [],
        "uncertain": []
    },
}


def load_jsonl(path, limit=None):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def compact_json_schema(task):
    return json.dumps(TASK_SCHEMAS[task], ensure_ascii=False)


def find_text(row, keys):
    # Direct keys first
    for k in keys:
        if k in row and isinstance(row[k], str) and row[k].strip():
            return row[k].strip()

    # Common nested containers
    for container_key in ["input", "inputs", "sections", "reference", "data"]:
        obj = row.get(container_key)
        if isinstance(obj, dict):
            for k in keys:
                if k in obj and isinstance(obj[k], str) and obj[k].strip():
                    return obj[k].strip()

    # Recursive fallback
    def walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in keys and isinstance(v, str) and v.strip():
                    return v.strip()
                got = walk(v)
                if got:
                    return got
        elif isinstance(obj, list):
            for v in obj:
                got = walk(v)
                if got:
                    return got
        return None

    return walk(row) or ""


def build_prompt(task, row):
    schema = compact_json_schema(task)

    if "prompt" in row and isinstance(row["prompt"], str) and row["prompt"].strip():
        return row["prompt"].strip() + "\n\nReturn ONLY valid JSON."

    if task == "task_a":
        course = find_text(row, ["brief_hospital_course", "Brief Hospital Course", "hospital_course"])
        return f"""You are extracting structured discharge endpoints from a MIMIC-IV discharge summary.

Use ONLY the Brief Hospital Course below. Do not invent information.

Return ONLY valid JSON with exactly this schema:
{schema}

Brief Hospital Course:
{course}
"""

    if task == "task_b":
        admit = find_text(row, ["medications_on_admission", "admission_medications", "meds_on_admission"])
        discharge = find_text(row, ["discharge_medications", "discharge_meds"])
        return f"""You are performing medication reconciliation from a MIMIC-IV discharge summary.

Compare medications on admission against discharge medications.
Classify medications as:
- continued: present before admission and still present at discharge
- started: absent before admission but present at discharge
- stopped: present before admission but absent at discharge

Return ONLY valid JSON with exactly this schema:
{schema}

Medications on admission:
{admit}

Discharge medications:
{discharge}
"""

    if task == "task_c":
        # Use the row itself as compact longitudinal evidence, excluding huge prompt if present.
        evidence = json.dumps(row.get("reference", row), ensure_ascii=False)[:24000]
        return f"""You are evaluating longitudinal clinical note tracking across repeated admissions.

Identify newly documented diagnoses, persistent diagnoses, reappearing diagnoses, not-redocumented diagnoses, newly documented medications, persistent medications, and dropped medications.
Do not claim that a diagnosis is clinically resolved only because it is absent from a later note. Use not_redocumented instead.

Return ONLY valid JSON with exactly this schema:
{schema}

Longitudinal admissions:
{evidence}
"""

    if task == "task_d":
        course = find_text(row, ["brief_hospital_course", "hospital_course"])
        followup = find_text(row, ["followup_instructions", "follow_up_instructions"])
        transitional = find_text(row, ["transitional_issues", "transitional_issue"])
        return f"""You are extracting follow-up and transitional-care requirements from a MIMIC-IV discharge summary.

Use only the provided sections. Identify follow-up actions, timing, transitional issues, and pending tests.
Return ONLY valid JSON with exactly this schema:
{schema}

Brief Hospital Course:
{course}

Follow-up Instructions:
{followup}

Transitional Issues:
{transitional}
"""

    if task == "task_e":
        course = find_text(row, ["brief_hospital_course", "hospital_course"])
        diagnosis = find_text(row, ["discharge_diagnosis", "discharge_diagnoses"])
        condition = find_text(row, ["discharge_condition"])
        return f"""You are extracting discharge condition and disposition-related status from a MIMIC-IV discharge summary.

Use only the provided sections. Do not invent missing status.
Return ONLY valid JSON with exactly this schema:
{schema}

Brief Hospital Course:
{course}

Discharge Diagnosis:
{diagnosis}

Discharge Condition:
{condition}
"""

    raise ValueError(task)


def extract_json(text):
    text = text.strip()
    # Remove markdown fences
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()

    # Try direct parse
    try:
        return json.loads(text), text
    except Exception:
        pass

    # Try first object
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        candidate = m.group(0)
        try:
            return json.loads(candidate), candidate
        except Exception:
            return None, candidate

    return None, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True, choices=sorted(TASK_SCHEMAS))
    ap.add_argument("--input_file", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_new_tokens", type=int, default=384)
    ap.add_argument("--max_input_tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    rows = load_jsonl(args.input_file, args.limit)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    outpath = outdir / f"{args.task}_outputs_n{len(rows)}.jsonl"

    print(f"[INFO] task={args.task} rows={len(rows)} model={args.model}")
    print(f"[INFO] output={outpath}")

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        low_cpu_mem_usage=True,
    )
    model.eval()

    written = 0
    with open(outpath, "w", encoding="utf-8") as out:
        for i, row in enumerate(rows, start=1):
            prompt = build_prompt(args.task, row)
            messages = [
                {"role": "system", "content": "You are a careful clinical information extraction system. Return only valid JSON."},
                {"role": "user", "content": prompt},
            ]

            try:
                text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                text = messages[0]["content"] + "\n\n" + messages[1]["content"]

            enc = tok(text, return_tensors="pt", truncation=True, max_length=args.max_input_tokens).to(model.device)

            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=(args.temperature > 0),
                    temperature=args.temperature if args.temperature > 0 else None,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )

            new_tokens = gen[0][enc["input_ids"].shape[1]:]
            raw = tok.decode(new_tokens, skip_special_tokens=True).strip()
            parsed, extracted = extract_json(raw)

            rec = {
                "task": args.task,
                "model": args.model,
                "model_tag": args.tag,
                "note_id": row.get("note_id"),
                "subject_id": row.get("subject_id"),
                "hadm_id": row.get("hadm_id"),
                "reference": row.get("reference"),
                "model_output": raw,
                "model_output_extracted_json": extracted,
                "model_output_parse_ok": parsed is not None,
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1

            if i % 25 == 0 or i == len(rows):
                print(f"[PROGRESS] {args.task} {i}/{len(rows)} written={written}", flush=True)

    summary = {
        "task": args.task,
        "tag": args.tag,
        "rows": len(rows),
        "output_file": str(outpath),
    }
    (outdir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[DONE]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
