#!/usr/bin/env python3
import json
import os

ROOT = os.path.expanduser("~/clintrust_mimic")
IN_DIR = os.path.join(ROOT, "data/processed/pilot_v2_clean")
OUT_DIR = os.path.join(ROOT, "data/processed/pilot_v3_noleak")
REPORT_DIR = os.path.join(ROOT, "results/phase3_inference")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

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

def has_leak_text(text):
    text_l = (text or "").lower()
    return any(m.lower() in text_l for m in BAD_MARKERS)

def row_has_leak(row):
    ref = row.get("reference", {})

    if row.get("task_id") in [
        "task_a_section_grounded_endpoint_prediction",
        "task_b_medication_reconciliation"
    ]:
        for v in ref.values():
            if isinstance(v, str) and has_leak_text(v):
                return True

    if row.get("task_id") == "task_c_longitudinal_tracking":
        for adm_ref in ref.values():
            if isinstance(adm_ref, dict):
                for v in adm_ref.values():
                    if isinstance(v, str) and has_leak_text(v):
                        return True

    return False

def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

summary = {}

for name in ["task_a_pilot.jsonl", "task_b_pilot.jsonl", "task_c_pilot.jsonl"]:
    rows = read_jsonl(os.path.join(IN_DIR, name))
    clean = [r for r in rows if not row_has_leak(r)]
    removed = len(rows) - len(clean)
    write_jsonl(os.path.join(OUT_DIR, name), clean)
    summary[name] = {
        "input_rows": len(rows),
        "clean_rows": len(clean),
        "removed_rows": removed
    }

report_txt = os.path.join(REPORT_DIR, "pilot_v3_noleak_summary.txt")
with open(report_txt, "w", encoding="utf-8") as f:
    f.write("ClinTrust Pilot v3 No-Leak Summary\n")
    f.write("=" * 70 + "\n\n")
    for name, obj in summary.items():
        f.write(f"{name}\n")
        f.write(f"  input_rows: {obj['input_rows']}\n")
        f.write(f"  clean_rows: {obj['clean_rows']}\n")
        f.write(f"  removed_rows: {obj['removed_rows']}\n\n")

print(open(report_txt, "r", encoding="utf-8").read())
