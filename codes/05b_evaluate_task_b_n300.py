#!/usr/bin/env python3
import json
import os
import re
from pathlib import Path
from collections import Counter

ROOT = Path(os.path.expanduser("~/clintrust_mimic"))
RESULTS_ROOT = ROOT / "results/phase3_inference"

EXPECTED_KEYS = ["continued", "started", "stopped", "dose_changed", "uncertain"]

STOPWORDS = {
    "the", "and", "or", "of", "to", "in", "for", "with", "a", "an", "on", "by",
    "is", "are", "was", "were", "as", "at", "from", "this", "that", "be", "patient",
    "sig", "tablet", "capsule", "po", "daily", "day", "days", "one", "two", "mg",
    "ml", "q", "prn", "refills", "disp", "please", "take", "use", "solution",
    "suspension", "injection", "oral", "subcutaneous", "intravenous"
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
    text = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text.strip()).strip()
    try:
        return json.loads(text), None
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end+1]), None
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
    return {t for t in normalize_text(x).split() if len(t) >= 3 and t not in STOPWORDS}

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

def list_len(v):
    if isinstance(v, list):
        return len(v)
    if value_empty(v):
        return 0
    return 1

def main():
    files = sorted(RESULTS_ROOT.glob("**/task_b_pilot_outputs_n300.jsonl"))
    if not files:
        raise FileNotFoundError("No task_b_pilot_outputs_n300.jsonl found.")

    path = files[-1]
    rows = read_jsonl(path)

    parse_ok = 0
    schema_ok = 0
    parse_errors = Counter()
    missing_key_counts = Counter()
    empty_key_counts = Counter()
    field_lengths = {k: [] for k in EXPECTED_KEYS}
    overlap_scores = []
    examples_bad = []
    examples_good = []

    for idx, row in enumerate(rows):
        parsed, err = extract_json_object(row.get("model_output", ""))
        if parsed is None:
            parse_errors[err or "parse_error"] += 1
            if len(examples_bad) < 5:
                examples_bad.append({
                    "idx": idx,
                    "note_id": row.get("note_id"),
                    "reason": "parse_failed",
                    "preview": row.get("model_output", "")[:800]
                })
            continue

        parse_ok += 1
        missing = [k for k in EXPECTED_KEYS if k not in parsed]
        if not missing:
            schema_ok += 1
        else:
            for k in missing:
                missing_key_counts[k] += 1

        for k in EXPECTED_KEYS:
            if k in parsed:
                if value_empty(parsed[k]):
                    empty_key_counts[k] += 1
                field_lengths[k].append(list_len(parsed[k]))

        output_all = " ".join(normalize_text(parsed.get(k, "")) for k in EXPECTED_KEYS)
        ref = row.get("reference", {})
        ref_all = normalize_text(ref.get("medications_on_admission", "")) + " " + normalize_text(ref.get("discharge_medications", ""))
        overlap_scores.append(jaccard(output_all, ref_all))

        if len(examples_good) < 5:
            examples_good.append({
                "idx": idx,
                "note_id": row.get("note_id"),
                "parsed_preview": json.dumps(parsed, ensure_ascii=False)[:1000]
            })

    def avg(xs):
        return sum(xs) / len(xs) if xs else 0.0

    summary = {
        "file": str(path),
        "total_rows": len(rows),
        "json_parse_ok": parse_ok,
        "json_parse_rate": parse_ok / len(rows) if rows else 0,
        "schema_ok": schema_ok,
        "schema_ok_rate": schema_ok / len(rows) if rows else 0,
        "parse_errors": dict(parse_errors),
        "missing_key_counts": dict(missing_key_counts),
        "empty_key_counts": dict(empty_key_counts),
        "avg_medication_reference_overlap": avg(overlap_scores),
        "field_length_avg": {k: avg(v) for k, v in field_lengths.items()},
        "field_length_min": {k: min(v) if v else 0 for k, v in field_lengths.items()},
        "field_length_max": {k: max(v) if v else 0 for k, v in field_lengths.items()},
        "examples_good": examples_good,
        "examples_bad": examples_bad,
    }

    out_dir = RESULTS_ROOT / "task_b_n300_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "task_b_n300_eval_summary.json"
    out_txt = out_dir / "task_b_n300_eval_summary.txt"

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("ClinTrust Task B n=300 Evaluation Summary\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"File: {summary['file']}\n")
        f.write(f"Total rows: {summary['total_rows']}\n")
        f.write(f"JSON parse ok: {summary['json_parse_ok']} / {summary['total_rows']} = {summary['json_parse_rate']:.3f}\n")
        f.write(f"Schema ok: {summary['schema_ok']} / {summary['total_rows']} = {summary['schema_ok_rate']:.3f}\n")
        f.write(f"Parse errors: {summary['parse_errors']}\n")
        f.write(f"Missing key counts: {summary['missing_key_counts']}\n")
        f.write(f"Empty key counts: {summary['empty_key_counts']}\n")
        f.write(f"Average medication-reference lexical overlap: {summary['avg_medication_reference_overlap']:.3f}\n\n")
        f.write("Average output item counts by field:\n")
        for k in EXPECTED_KEYS:
            f.write(f"  {k}: avg={summary['field_length_avg'][k]:.2f}, min={summary['field_length_min'][k]}, max={summary['field_length_max'][k]}\n")
        f.write("\nExamples:\n")
        for ex in examples_good:
            f.write(f"  idx={ex['idx']} note_id={ex['note_id']}\n")
            f.write(f"  preview: {ex['parsed_preview']}\n\n")
        if examples_bad:
            f.write("\nBad examples:\n")
            for ex in examples_bad:
                f.write(f"  idx={ex['idx']} note_id={ex['note_id']} reason={ex['reason']}\n")
                f.write(f"  preview: {ex['preview']}\n\n")

    print(open(out_txt, "r", encoding="utf-8").read())
    print(f"[DONE] JSON report: {out_json}")

if __name__ == "__main__":
    main()
