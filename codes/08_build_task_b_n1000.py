#!/usr/bin/env python3
import csv
import json
import os
import random
import re
from pathlib import Path

ROOT = Path(os.path.expanduser("~/clintrust_mimic"))
RAW = ROOT / "data/raw/discharge.csv"
OUT_DIR = ROOT / "data/processed/task_b_n1000"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / "task_b_n1000.jsonl"
SUMMARY_FILE = OUT_DIR / "task_b_n1000_summary.txt"

RANDOM_SEED = 42
TARGET_N = 1000

SECTION_ALIASES = {
    "medications_on_admission": [
        "Medications on Admission",
        "Admission Medications",
        "Home Medications",
    ],
    "discharge_medications": [
        "Discharge Medications",
        "Discharge Medication",
        "Medications at Discharge",
    ],
}

STOP_HEADERS = [
    "Discharge Disposition",
    "Discharge Diagnosis",
    "Discharge Condition",
    "Discharge Instructions",
    "Followup Instructions",
    "Follow-up Instructions",
    "Transitional Issues",
    "Appointments",
    "Provider",
    "Facility",
]

def normalize_newlines(text):
    return (text or "").replace("\r\n", "\n").replace("\r", "\n")

def find_header_positions(text):
    positions = []
    for key, names in SECTION_ALIASES.items():
        for name in names:
            pattern = re.compile(rf"(?im)^\s*{re.escape(name)}\s*:\s*$")
            for m in pattern.finditer(text):
                positions.append((m.start(), m.end(), key, name))
    for name in STOP_HEADERS:
        pattern = re.compile(rf"(?im)^\s*{re.escape(name)}\s*:\s*$")
        for m in pattern.finditer(text):
            positions.append((m.start(), m.end(), "STOP", name))
    positions.sort(key=lambda x: x[0])
    return positions

def extract_section(text, key):
    text = normalize_newlines(text)
    positions = find_header_positions(text)
    starts = [p for p in positions if p[2] == key]
    if not starts:
        return ""

    start = starts[0]
    content_start = start[1]
    content_end = len(text)
    for p in positions:
        if p[0] > start[0]:
            content_end = p[0]
            break

    sec = text[content_start:content_end].strip()
    return sec

def has_leak(sec):
    if not sec:
        return True
    leak_markers = [
        "Discharge Medications:",
        "Medications on Admission:",
        "Discharge Diagnosis:",
        "Discharge Condition:",
        "Discharge Instructions:",
        "Followup Instructions:",
        "Follow-up Instructions:",
        "Transitional Issues:",
    ]
    low = sec.lower()
    return any(m.lower() in low for m in leak_markers)

def build_prompt(admission_meds, discharge_meds):
    return (
        "You are evaluating medication reconciliation in a discharge summary.\n\n"
        "Given the medications on admission and the discharge medications, identify which medications were continued, newly started, stopped, or changed. "
        "Use only evidence from the provided sections.\n\n"
        "Return ONLY valid JSON with this schema:\n"
        "{\n"
        '  "continued": [],\n'
        '  "started": [],\n'
        '  "stopped": [],\n'
        '  "dose_changed": [],\n'
        '  "uncertain": []\n'
        "}\n\n"
        "Medications on Admission:\n"
        f"{admission_meds.strip()}\n\n"
        "Discharge Medications:\n"
        f"{discharge_meds.strip()}\n"
    )

def main():
    random.seed(RANDOM_SEED)
    candidates = []
    scanned = 0
    have_sections = 0
    leak_removed = 0

    print(f"[INFO] Reading {RAW}", flush=True)
    with open(RAW, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            scanned += 1
            if scanned % 50000 == 0:
                print(f"[INFO] Scanned {scanned:,} rows; candidates={len(candidates):,}", flush=True)

            text = row.get("text", "")
            admission = extract_section(text, "medications_on_admission")
            discharge = extract_section(text, "discharge_medications")

            if not admission or not discharge:
                continue
            have_sections += 1

            if has_leak(admission) or has_leak(discharge):
                leak_removed += 1
                continue

            candidates.append({
                "task_id": "task_b_medication_reconciliation",
                "note_id": row.get("note_id", ""),
                "subject_id": row.get("subject_id", ""),
                "hadm_id": row.get("hadm_id", ""),
                "charttime": row.get("charttime", ""),
                "prompt": build_prompt(admission, discharge),
                "reference": {
                    "medications_on_admission": admission,
                    "discharge_medications": discharge,
                }
            })

    if len(candidates) < TARGET_N:
        raise RuntimeError(f"Only {len(candidates)} clean candidates found; need {TARGET_N}")

    sample = random.sample(candidates, TARGET_N)
    sample.sort(key=lambda x: x["note_id"])

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for r in sample:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = (
        "ClinTrust Task B n=1000 Dataset Build Summary\n"
        "======================================================================\n\n"
        f"random_seed: {RANDOM_SEED}\n"
        f"target_n: {TARGET_N}\n"
        f"rows_scanned: {scanned:,}\n"
        f"rows_with_required_sections: {have_sections:,}\n"
        f"leak_removed: {leak_removed:,}\n"
        f"clean_candidate_pool: {len(candidates):,}\n"
        f"output_file: {OUT_FILE}\n"
    )
    SUMMARY_FILE.write_text(summary, encoding="utf-8")
    print(summary, flush=True)

if __name__ == "__main__":
    main()
