#!/usr/bin/env python3
import json
import os
import re
from pathlib import Path
from collections import Counter

ROOT = Path(os.path.expanduser("~/clintrust_mimic"))
RESULTS_ROOT = ROOT / "results/phase3_inference"

EXPECTED_KEYS = {
    "task_a": [
        "discharge_diagnoses",
        "discharge_medications",
        "discharge_instructions",
        "followup_instructions",
    ],
    "task_b": [
        "continued",
        "started",
        "stopped",
        "dose_changed",
        "uncertain",
    ],
}

STOPWORDS = {
    "the", "and", "or", "of", "to", "in", "for", "with", "a", "an", "on", "by",
    "is", "are", "was", "were", "as", "at", "from", "this", "that", "be", "patient",
    "sig", "tablet", "capsule", "po", "daily", "day", "days", "one", "two", "mg",
    "ml", "q", "prn", "refills", "disp", "please", "take", "use"
}

def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def extract_json_object(text):
    text = (text or "").strip()

    # Remove common markdown fences if present.
    text = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text.strip()).strip()

    try:
        return json.loads(text), None
    except Exception:
        pass

    # Fallback: parse first {...} block.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start:end+1]
        try:
            return json.loads(candidate), None
        except Exception as e:
            return None, str(e)

    return None, "no_json_object_found"

def normalize_text(x):
    if isinstance(x, list):
        x = " ".join(str(i) for i in x)
    elif isinstance(x, dict):
        x = json.dumps(x, ensure_ascii=False)
    else:
        x = str(x or "")

    x = x.lower()
    x = re.sub(r"[_]+", " ", x)
    x = re.sub(r"[^a-z0-9]+", " ", x)
    x = re.sub(r"\s+", " ", x).strip()
    return x

def tokens(x):
    toks = normalize_text(x).split()
    return {t for t in toks if len(t) >= 3 and t not in STOPWORDS}

def jaccard(a, b):
    A, B = tokens(a), tokens(b)
    if not A and not B:
        return 1.0
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)

def value_empty(v):
    if v is None:
        return True
    if isinstance(v, str):
        return len(v.strip()) == 0
    if isinstance(v, list):
        return len(v) == 0
    if isinstance(v, dict):
        return len(v) == 0
    return False

def evaluate_file(path):
    rows = read_jsonl(path)
    task = rows[0].get("task") if rows else "unknown"
    expected = EXPECTED_KEYS.get(task, [])

    parse_ok = 0
    schema_ok = 0
    total = len(rows)
    parse_errors = Counter()
    missing_key_counter = Counter()
    empty_key_counter = Counter()
    overlap_scores = []

    examples = []

    for idx, row in enumerate(rows):
        parsed, err = extract_json_object(row.get("model_output", ""))

        if parsed is None:
            parse_errors[err or "parse_error"] += 1
            examples.append({
                "idx": idx,
                "note_id": row.get("note_id"),
                "status": "parse_failed",
                "model_output_preview": row.get("model_output", "")[:700]
            })
            continue

        parse_ok += 1

        missing = [k for k in expected if k not in parsed]
        if not missing:
            schema_ok += 1
        else:
            for k in missing:
                missing_key_counter[k] += 1

        for k in expected:
            if k in parsed and value_empty(parsed[k]):
                empty_key_counter[k] += 1

        ref = row.get("reference", {})

        if task == "task_a":
            # Compare each output field against corresponding reference field.
            field_scores = {}
            for out_key, ref_key in [
                ("discharge_diagnoses", "discharge_diagnoses"),
                ("discharge_medications", "discharge_medications"),
                ("discharge_instructions", "discharge_instructions"),
                ("followup_instructions", "followup_instructions"),
            ]:
                field_scores[out_key] = jaccard(parsed.get(out_key, ""), ref.get(ref_key, ""))
            overlap_scores.append(field_scores)

        elif task == "task_b":
            # Compare all medication-reconciliation output against admission+discharge med references.
            output_all = " ".join(normalize_text(parsed.get(k, "")) for k in expected)
            ref_all = normalize_text(ref.get("medications_on_admission", "")) + " " + normalize_text(ref.get("discharge_medications", ""))
            overlap_scores.append({"medication_reference_overlap": jaccard(output_all, ref_all)})

        if len(examples) < 5:
            examples.append({
                "idx": idx,
                "note_id": row.get("note_id"),
                "status": "parsed",
                "parsed_preview": json.dumps(parsed, ensure_ascii=False)[:700]
            })

    avg_scores = {}
    if overlap_scores:
        keys = sorted({k for d in overlap_scores for k in d})
        for k in keys:
            vals = [d[k] for d in overlap_scores if k in d]
            avg_scores[k] = sum(vals) / len(vals) if vals else None

    return {
        "file": str(path),
        "task": task,
        "total_rows": total,
        "json_parse_ok": parse_ok,
        "json_parse_rate": parse_ok / total if total else 0,
        "schema_ok": schema_ok,
        "schema_ok_rate": schema_ok / total if total else 0,
        "parse_errors": dict(parse_errors),
        "missing_key_counts": dict(missing_key_counter),
        "empty_key_counts": dict(empty_key_counter),
        "average_lexical_overlap": avg_scores,
        "examples": examples[:5],
    }

def main():
    output_files = sorted(RESULTS_ROOT.glob("**/*_pilot_outputs_n20.jsonl"))
    if not output_files:
        raise FileNotFoundError(f"No pilot output files found under {RESULTS_ROOT}")

    reports = []
    for path in output_files:
        reports.append(evaluate_file(path))

    out_dir = RESULTS_ROOT / "pilot_eval_summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_json = out_dir / "pilot_n20_eval_summary.json"
    out_txt = out_dir / "pilot_n20_eval_summary.txt"

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2, ensure_ascii=False)

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("ClinTrust Phase 3: Pilot n=20 Evaluation Summary\n")
        f.write("=" * 80 + "\n\n")

        for r in reports:
            f.write(f"File: {r['file']}\n")
            f.write(f"Task: {r['task']}\n")
            f.write(f"Total rows: {r['total_rows']}\n")
            f.write(f"JSON parse ok: {r['json_parse_ok']} / {r['total_rows']} = {r['json_parse_rate']:.3f}\n")
            f.write(f"Schema ok: {r['schema_ok']} / {r['total_rows']} = {r['schema_ok_rate']:.3f}\n")
            f.write(f"Parse errors: {r['parse_errors']}\n")
            f.write(f"Missing key counts: {r['missing_key_counts']}\n")
            f.write(f"Empty key counts: {r['empty_key_counts']}\n")
            f.write("Average lexical overlap:\n")
            for k, v in r["average_lexical_overlap"].items():
                f.write(f"  {k}: {v:.3f}\n")
            f.write("\nExamples:\n")
            for ex in r["examples"]:
                f.write(f"  idx={ex['idx']} note_id={ex.get('note_id')} status={ex['status']}\n")
                preview = ex.get("parsed_preview") or ex.get("model_output_preview") or ""
                f.write(f"  preview: {preview[:500]}\n")
            f.write("\n" + "-" * 80 + "\n\n")

    print(open(out_txt, "r", encoding="utf-8").read())
    print(f"[DONE] JSON report: {out_json}")

if __name__ == "__main__":
    main()
