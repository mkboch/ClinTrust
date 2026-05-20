#!/usr/bin/env python3
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict

csv.field_size_limit(sys.maxsize)

CSV_PATH = os.path.expanduser("~/clintrust_mimic/data/raw/discharge.csv")
OUT_DIR = os.path.expanduser("~/clintrust_mimic/results/phase1_inspection")
os.makedirs(OUT_DIR, exist_ok=True)

SECTION_PATTERNS = {
    "chief_complaint": r"(?im)^\s*Chief Complaint\s*:",
    "major_procedure": r"(?im)^\s*Major Surgical or Invasive Procedure\s*:",
    "history_present_illness": r"(?im)^\s*History of Present Illness\s*:",
    "brief_hospital_course": r"(?im)^\s*Brief Hospital Course\s*:",
    "medications_on_admission": r"(?im)^\s*Medications on Admission\s*:",
    "discharge_medications": r"(?im)^\s*Discharge Medications\s*:",
    "discharge_diagnosis": r"(?im)^\s*Discharge Diagnosis\s*:",
    "discharge_condition": r"(?im)^\s*Discharge Condition\s*:",
    "discharge_instructions": r"(?im)^\s*Discharge Instructions\s*:",
    "followup_instructions": r"(?im)^\s*Followup Instructions\s*:",
    "transitional_issues": r"(?im)^\s*Transitional Issues\s*:"
}

def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    k = int(round((len(values) - 1) * p))
    return values[k]

def main():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Could not find CSV at {CSV_PATH}")

    total_rows = 0
    note_types = Counter()
    subject_counter = Counter()
    hadm_counter = Counter()
    section_counts = Counter()
    char_lengths = []
    word_lengths = []
    sample_notes = []

    print(f"[INFO] Reading: {CSV_PATH}")

    with open(CSV_PATH, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required_cols = ["note_id", "subject_id", "hadm_id", "note_type", "note_seq", "charttime", "storetime", "text"]
        missing = [c for c in required_cols if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"Missing expected columns: {missing}")

        for row in reader:
            total_rows += 1
            subject_id = row.get("subject_id", "").strip()
            hadm_id = row.get("hadm_id", "").strip()
            note_type = row.get("note_type", "").strip()
            text = row.get("text", "") or ""

            note_types[note_type] += 1
            if subject_id:
                subject_counter[subject_id] += 1
            if hadm_id:
                hadm_counter[hadm_id] += 1

            char_lengths.append(len(text))
            word_lengths.append(len(text.split()))

            for sec, pat in SECTION_PATTERNS.items():
                if re.search(pat, text):
                    section_counts[sec] += 1

            if len(sample_notes) < 5:
                sample_notes.append({
                    "note_id": row.get("note_id", ""),
                    "subject_id": subject_id,
                    "hadm_id": hadm_id,
                    "note_type": note_type,
                    "charttime": row.get("charttime", ""),
                    "char_len": len(text),
                    "word_len": len(text.split()),
                    "sections_found": [sec for sec, pat in SECTION_PATTERNS.items() if re.search(pat, text)]
                })

            if total_rows % 50000 == 0:
                print(f"[INFO] Processed {total_rows:,} rows")

    patients_3plus = sum(1 for _, n in subject_counter.items() if n >= 3)
    patients_5plus = sum(1 for _, n in subject_counter.items() if n >= 5)

    summary = {
        "csv_path": CSV_PATH,
        "total_rows": total_rows,
        "unique_subjects": len(subject_counter),
        "unique_hadm_ids": len(hadm_counter),
        "patients_with_3plus_notes": patients_3plus,
        "patients_with_5plus_notes": patients_5plus,
        "note_type_counts": dict(note_types),
        "char_length": {
            "min": min(char_lengths) if char_lengths else None,
            "p25": percentile(char_lengths, 0.25),
            "median": percentile(char_lengths, 0.50),
            "p75": percentile(char_lengths, 0.75),
            "p90": percentile(char_lengths, 0.90),
            "p95": percentile(char_lengths, 0.95),
            "max": max(char_lengths) if char_lengths else None
        },
        "word_length": {
            "min": min(word_lengths) if word_lengths else None,
            "p25": percentile(word_lengths, 0.25),
            "median": percentile(word_lengths, 0.50),
            "p75": percentile(word_lengths, 0.75),
            "p90": percentile(word_lengths, 0.90),
            "p95": percentile(word_lengths, 0.95),
            "max": max(word_lengths) if word_lengths else None
        },
        "section_coverage": {
            sec: {
                "count": section_counts[sec],
                "coverage": round(section_counts[sec] / total_rows, 6) if total_rows else 0
            }
            for sec in SECTION_PATTERNS
        },
        "sample_note_metadata": sample_notes
    }

    out_json = os.path.join(OUT_DIR, "discharge_inspection_summary.json")
    out_txt = os.path.join(OUT_DIR, "discharge_inspection_summary.txt")

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("ClinTrust / ClinReason Phase 1 Discharge CSV Inspection\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Total rows: {total_rows:,}\n")
        f.write(f"Unique subjects: {len(subject_counter):,}\n")
        f.write(f"Unique admissions hadm_id: {len(hadm_counter):,}\n")
        f.write(f"Patients with 3+ notes: {patients_3plus:,}\n")
        f.write(f"Patients with 5+ notes: {patients_5plus:,}\n\n")

        f.write("Note type counts:\n")
        for k, v in note_types.most_common():
            f.write(f"  {k}: {v:,}\n")

        f.write("\nWord length statistics:\n")
        for k, v in summary["word_length"].items():
            f.write(f"  {k}: {v}\n")

        f.write("\nSection coverage:\n")
        for sec, obj in summary["section_coverage"].items():
            f.write(f"  {sec}: {obj['count']:,} / {total_rows:,} = {obj['coverage']:.4f}\n")

    print("[DONE] Inspection complete.")
    print(f"[DONE] JSON summary: {out_json}")
    print(f"[DONE] TXT summary:  {out_txt}")

if __name__ == "__main__":
    main()
