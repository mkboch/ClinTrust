#!/usr/bin/env python3
import ast
import json
import os
import re
from pathlib import Path
from collections import Counter

ROOT = Path(os.path.expanduser("~/clintrust_mimic"))
RESULTS_ROOT = ROOT / "results/phase3_inference"
EXPECTED_KEYS = ["continued", "started", "stopped", "dose_changed", "uncertain"]

def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def basic_extract(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text.strip()).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start:end+1]
    return text

def try_parse(text):
    raw = basic_extract(text)

    # 1. Strict JSON
    try:
        return json.loads(raw), "strict_json", None
    except Exception as e1:
        pass

    # 2. Python literal fallback
    try:
        return ast.literal_eval(raw), "python_literal", None
    except Exception:
        pass

    # 3. Remove trailing commas
    repaired = re.sub(r",\s*([}\]])", r"\1", raw)
    try:
        return json.loads(repaired), "removed_trailing_commas", None
    except Exception:
        pass

    # 4. Escape unescaped internal newlines/tabs crudely
    repaired = repaired.replace("\t", " ")
    try:
        return json.loads(repaired), "tab_cleanup", None
    except Exception as e:
        return None, "failed", str(e)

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

def main():
    files = sorted(RESULTS_ROOT.glob("**/task_b_pilot_outputs_n300.jsonl"))
    if not files:
        raise FileNotFoundError("No task_b_pilot_outputs_n300.jsonl found.")

    path = files[-1]
    rows = read_jsonl(path)

    parse_method_counts = Counter()
    schema_ok = 0
    parsed_rows = []
    failed = []
    empty_key_counts = Counter()

    for idx, row in enumerate(rows):
        parsed, method, err = try_parse(row.get("model_output", ""))
        parse_method_counts[method] += 1

        if parsed is None:
            failed.append({
                "idx": idx,
                "note_id": row.get("note_id"),
                "error": err,
                "preview": row.get("model_output", "")[:1200]
            })
            continue

        missing = [k for k in EXPECTED_KEYS if k not in parsed]
        if not missing:
            schema_ok += 1

        for k in EXPECTED_KEYS:
            if k in parsed and value_empty(parsed[k]):
                empty_key_counts[k] += 1

        parsed_rows.append({
            "idx": idx,
            "note_id": row.get("note_id"),
            "subject_id": row.get("subject_id"),
            "hadm_id": row.get("hadm_id"),
            "parse_method": method,
            "parsed_output": parsed,
            "reference": row.get("reference")
        })

    out_dir = RESULTS_ROOT / "task_b_n300_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_parsed = out_dir / "task_b_n300_parsed_outputs.jsonl"
    with open(out_parsed, "w", encoding="utf-8") as f:
        for r in parsed_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "file": str(path),
        "total_rows": len(rows),
        "parsed_after_repair": len(parsed_rows),
        "parse_after_repair_rate": len(parsed_rows) / len(rows),
        "schema_ok_after_repair": schema_ok,
        "schema_ok_after_repair_rate": schema_ok / len(rows),
        "parse_method_counts": dict(parse_method_counts),
        "empty_key_counts_after_repair": dict(empty_key_counts),
        "failed_count": len(failed),
        "failed_examples": failed[:10],
        "parsed_output_file": str(out_parsed)
    }

    out_json = out_dir / "task_b_n300_repair_eval_summary.json"
    out_txt = out_dir / "task_b_n300_repair_eval_summary.txt"

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("ClinTrust Task B n=300 Repair Evaluation Summary\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"File: {summary['file']}\n")
        f.write(f"Total rows: {summary['total_rows']}\n")
        f.write(f"Parsed after repair: {summary['parsed_after_repair']} / {summary['total_rows']} = {summary['parse_after_repair_rate']:.3f}\n")
        f.write(f"Schema ok after repair: {summary['schema_ok_after_repair']} / {summary['total_rows']} = {summary['schema_ok_after_repair_rate']:.3f}\n")
        f.write(f"Parse method counts: {summary['parse_method_counts']}\n")
        f.write(f"Empty key counts after repair: {summary['empty_key_counts_after_repair']}\n")
        f.write(f"Failed count: {summary['failed_count']}\n")
        f.write(f"Parsed output file: {summary['parsed_output_file']}\n\n")

        if failed:
            f.write("Failed examples:\n")
            for ex in failed[:5]:
                f.write(f"  idx={ex['idx']} note_id={ex['note_id']} error={ex['error']}\n")
                f.write(f"  preview: {ex['preview'][:800]}\n\n")

    print(open(out_txt, "r", encoding="utf-8").read())
    print(f"[DONE] JSON report: {out_json}")

if __name__ == "__main__":
    main()
