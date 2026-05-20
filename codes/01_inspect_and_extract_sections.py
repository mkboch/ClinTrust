#!/usr/bin/env python3
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict

csv.field_size_limit(sys.maxsize)

ROOT = os.path.expanduser("~/clintrust_mimic")
CSV_PATH = os.path.join(ROOT, "data/raw/discharge.csv")
OUT_DIR = os.path.join(ROOT, "results/phase1_inspection")
os.makedirs(OUT_DIR, exist_ok=True)

SECTION_ALIASES = {
    "chief_complaint": [
        r"chief complaint"
    ],
    "major_procedure": [
        r"major surgical or invasive procedure",
        r"major surgical procedure",
        r"surgical or invasive procedure"
    ],
    "history_present_illness": [
        r"history of present illness",
        r"hpi"
    ],
    "past_medical_history": [
        r"past medical history",
        r"pmh"
    ],
    "brief_hospital_course": [
        r"brief hospital course",
        r"hospital course"
    ],
    "medications_on_admission": [
        r"medications on admission",
        r"admission medications",
        r"home medications"
    ],
    "discharge_medications": [
        r"discharge medications",
        r"discharge medication"
    ],
    "discharge_diagnosis": [
        r"discharge diagnosis",
        r"discharge diagnoses"
    ],
    "discharge_condition": [
        r"discharge condition"
    ],
    "discharge_instructions": [
        r"discharge instructions",
        r"patient instructions"
    ],
    "followup_instructions": [
        r"followup instructions",
        r"follow-up instructions",
        r"follow up instructions",
        r"followup",
        r"follow-up"
    ],
    "transitional_issues": [
        r"transitional issues",
        r"issues to be addressed after discharge",
        r"pending results"
    ],
}

HEADER_TO_CANONICAL = {}
for canonical, aliases in SECTION_ALIASES.items():
    for alias in aliases:
        HEADER_TO_CANONICAL[alias] = canonical

HEADER_PATTERN = re.compile(
    r"(?im)^\s*(" + "|".join(re.escape(x) for x in HEADER_TO_CANONICAL.keys()) + r")\s*:\s*$"
)

def normalize_header(h):
    h = h.strip().lower()
    h = re.sub(r"\s+", " ", h)
    return HEADER_TO_CANONICAL.get(h)

def extract_sections(text):
    matches = list(HEADER_PATTERN.finditer(text))
    sections = {}

    for i, m in enumerate(matches):
        raw_header = m.group(1)
        canonical = normalize_header(raw_header)
        if not canonical:
            continue

        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip()

        if canonical not in sections or len(content) > len(sections[canonical]):
            sections[canonical] = content

    return sections

def pct(x, total):
    return round(x / total, 6) if total else 0.0

def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    idx = int(round((len(values) - 1) * p))
    return values[idx]

def main():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Missing input file: {CSV_PATH}")

    total = 0
    note_type_counts = Counter()
    subjects = Counter()
    admissions = Counter()
    section_counts = Counter()
    section_combo_counts = Counter()
    word_lengths = []
    char_lengths = []

    task_a_candidates = []
    task_b_candidates = []
    longitudinal_subjects = defaultdict(list)

    print(f"[INFO] Reading {CSV_PATH}")

    with open(CSV_PATH, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            total += 1
            note_id = row.get("note_id", "")
            subject_id = row.get("subject_id", "")
            hadm_id = row.get("hadm_id", "")
            note_type = row.get("note_type", "")
            charttime = row.get("charttime", "")
            text = row.get("text", "") or ""

            note_type_counts[note_type] += 1
            subjects[subject_id] += 1
            admissions[hadm_id] += 1
            word_lengths.append(len(text.split()))
            char_lengths.append(len(text))

            sections = extract_sections(text)

            for s in sections:
                section_counts[s] += 1

            combo = tuple(sorted(sections.keys()))
            section_combo_counts[combo] += 1

            has_task_a = all(k in sections for k in [
                "brief_hospital_course",
                "discharge_medications",
                "discharge_diagnosis"
            ])

            has_task_b = all(k in sections for k in [
                "medications_on_admission",
                "discharge_medications"
            ])

            if has_task_a:
                task_a_candidates.append({
                    "note_id": note_id,
                    "subject_id": subject_id,
                    "hadm_id": hadm_id,
                    "charttime": charttime,
                    "word_len": len(text.split()),
                    "sections": sorted(sections.keys())
                })

            if has_task_b:
                task_b_candidates.append({
                    "note_id": note_id,
                    "subject_id": subject_id,
                    "hadm_id": hadm_id,
                    "charttime": charttime,
                    "word_len": len(text.split()),
                    "sections": sorted(sections.keys())
                })

            if subject_id:
                longitudinal_subjects[subject_id].append({
                    "note_id": note_id,
                    "hadm_id": hadm_id,
                    "charttime": charttime,
                    "has_discharge_diagnosis": "discharge_diagnosis" in sections,
                    "has_discharge_medications": "discharge_medications" in sections,
                    "has_meds_on_admission": "medications_on_admission" in sections,
                    "word_len": len(text.split())
                })

            if total % 50000 == 0:
                print(f"[INFO] Processed {total:,} rows")

    longitudinal_3plus = {
        sid: sorted(notes, key=lambda x: x["charttime"])
        for sid, notes in longitudinal_subjects.items()
        if len(notes) >= 3
    }

    longitudinal_5plus = {
        sid: notes
        for sid, notes in longitudinal_3plus.items()
        if len(notes) >= 5
    }

    summary = {
        "input_csv": CSV_PATH,
        "total_rows": total,
        "unique_subjects": len(subjects),
        "unique_hadm_ids": len(admissions),
        "note_type_counts": dict(note_type_counts),
        "word_length": {
            "min": min(word_lengths) if word_lengths else None,
            "p25": percentile(word_lengths, 0.25),
            "median": percentile(word_lengths, 0.50),
            "p75": percentile(word_lengths, 0.75),
            "p90": percentile(word_lengths, 0.90),
            "p95": percentile(word_lengths, 0.95),
            "max": max(word_lengths) if word_lengths else None,
        },
        "char_length": {
            "min": min(char_lengths) if char_lengths else None,
            "p25": percentile(char_lengths, 0.25),
            "median": percentile(char_lengths, 0.50),
            "p75": percentile(char_lengths, 0.75),
            "p90": percentile(char_lengths, 0.90),
            "p95": percentile(char_lengths, 0.95),
            "max": max(char_lengths) if char_lengths else None,
        },
        "section_coverage": {
            s: {
                "count": section_counts[s],
                "coverage": pct(section_counts[s], total)
            }
            for s in sorted(SECTION_ALIASES.keys())
        },
        "task_candidate_counts": {
            "task_a_brief_course_to_endpoint": len(task_a_candidates),
            "task_b_medication_reconciliation": len(task_b_candidates),
            "longitudinal_subjects_3plus": len(longitudinal_3plus),
            "longitudinal_subjects_5plus": len(longitudinal_5plus),
        }
    }

    with open(os.path.join(OUT_DIR, "phase1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(OUT_DIR, "task_a_candidates_first1000.jsonl"), "w", encoding="utf-8") as f:
        for item in task_a_candidates[:1000]:
            f.write(json.dumps(item) + "\n")

    with open(os.path.join(OUT_DIR, "task_b_candidates_first1000.jsonl"), "w", encoding="utf-8") as f:
        for item in task_b_candidates[:1000]:
            f.write(json.dumps(item) + "\n")

    with open(os.path.join(OUT_DIR, "longitudinal_subjects_3plus_first500.jsonl"), "w", encoding="utf-8") as f:
        for sid, notes in list(longitudinal_3plus.items())[:500]:
            f.write(json.dumps({"subject_id": sid, "notes": notes}) + "\n")

    txt_path = os.path.join(OUT_DIR, "phase1_summary.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("ClinTrust Phase 1: discharge.csv inspection\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Total rows: {total:,}\n")
        f.write(f"Unique subjects: {len(subjects):,}\n")
        f.write(f"Unique admissions: {len(admissions):,}\n\n")

        f.write("Task candidate counts:\n")
        for k, v in summary["task_candidate_counts"].items():
            f.write(f"  {k}: {v:,}\n")

        f.write("\nWord length statistics:\n")
        for k, v in summary["word_length"].items():
            f.write(f"  {k}: {v}\n")

        f.write("\nSection coverage:\n")
        for s, obj in summary["section_coverage"].items():
            f.write(f"  {s}: {obj['count']:,} / {total:,} = {obj['coverage']:.4f}\n")

    print("\n[DONE] Phase 1 inspection complete.")
    print(f"[RESULT] {txt_path}")
    print("\nPreview:")
    print("-" * 70)
    with open(txt_path, "r", encoding="utf-8") as f:
        print(f.read())

if __name__ == "__main__":
    main()
