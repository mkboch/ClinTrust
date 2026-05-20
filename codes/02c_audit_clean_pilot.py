#!/usr/bin/env python3
import json
import os
import re
from collections import defaultdict

ROOT = os.path.expanduser("~/clintrust_mimic")
PILOT_DIR = os.path.join(ROOT, "data/processed/pilot_v2_clean")
OUT_DIR = os.path.join(ROOT, "results/phase2_pilot_v2_clean")
os.makedirs(OUT_DIR, exist_ok=True)

BAD_MARKERS = [
    "Discharge Condition:",
    "Discharge Disposition:",
    "Facility:",
    "Followup Instructions:",
    "Follow-up Instructions:",
    "Discharge Instructions:",
    "Brief Hospital Course:",
    "Medications on Admission:",
    "Discharge Diagnosis:",
    "Discharge Medications:",
]

def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def has_leak(text):
    text_l = (text or "").lower()
    hits = []
    for marker in BAD_MARKERS:
        if marker.lower() in text_l:
            hits.append(marker)
    return hits

def audit_task_file(filename):
    path = os.path.join(PILOT_DIR, filename)
    rows = load_jsonl(path)
    leaks = []

    for i, row in enumerate(rows):
        ref = row.get("reference", {})

        def check_field(field_name, value):
            hits = has_leak(value)
            if hits:
                leaks.append({
                    "row_index": i,
                    "note_id": row.get("note_id", ""),
                    "subject_id": row.get("subject_id", ""),
                    "field": field_name,
                    "markers": hits,
                    "preview": (value or "")[:500]
                })

        if filename.startswith("task_a") or filename.startswith("task_b"):
            for k, v in ref.items():
                if isinstance(v, str):
                    check_field(k, v)

        if filename.startswith("task_c"):
            for adm, adm_ref in ref.items():
                for k, v in adm_ref.items():
                    if isinstance(v, str):
                        check_field(f"{adm}.{k}", v)

    return rows, leaks

def main():
    summary = {}

    for filename in ["task_a_pilot.jsonl", "task_b_pilot.jsonl", "task_c_pilot.jsonl"]:
        rows, leaks = audit_task_file(filename)
        summary[filename] = {
            "rows": len(rows),
            "leak_count": len(leaks),
            "leak_examples": leaks[:10]
        }

    out_json = os.path.join(OUT_DIR, "pilot_v2_leak_audit.json")
    out_txt = os.path.join(OUT_DIR, "pilot_v2_leak_audit.txt")

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("ClinTrust Pilot v2 Leak Audit\n")
        f.write("=" * 70 + "\n\n")
        for filename, obj in summary.items():
            f.write(f"{filename}\n")
            f.write(f"  rows: {obj['rows']}\n")
            f.write(f"  leak_count: {obj['leak_count']}\n")
            if obj["leak_examples"]:
                f.write("  first_examples:\n")
                for ex in obj["leak_examples"][:3]:
                    f.write(f"    row_index={ex['row_index']} note_id={ex.get('note_id','')} field={ex['field']} markers={ex['markers']}\n")
            f.write("\n")

    print(open(out_txt, "r", encoding="utf-8").read())
    print(f"[DONE] JSON audit: {out_json}")

if __name__ == "__main__":
    main()
