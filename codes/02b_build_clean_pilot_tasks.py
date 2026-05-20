#!/usr/bin/env python3
import csv
import json
import os
import re
import sys
import random
from collections import defaultdict

csv.field_size_limit(sys.maxsize)

ROOT = os.path.expanduser("~/clintrust_mimic")
CSV_PATH = os.path.join(ROOT, "data/raw/discharge.csv")
OUT_DIR = os.path.join(ROOT, "data/processed/pilot_v2_clean")
SUMMARY_DIR = os.path.join(ROOT, "results/phase2_pilot_v2_clean")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SUMMARY_DIR, exist_ok=True)

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

N_TASK_A = 300
N_TASK_B = 300
N_TASK_C_PATIENTS = 100

# Canonical sections we will actually use for task construction.
TARGET_SECTION_ALIASES = {
    "brief_hospital_course": [
        "brief hospital course",
        "hospital course"
    ],
    "medications_on_admission": [
        "medications on admission",
        "admission medications",
        "home medications"
    ],
    "discharge_medications": [
        "discharge medications",
        "discharge medication"
    ],
    "discharge_diagnosis": [
        "discharge diagnosis",
        "discharge diagnoses"
    ],
    "discharge_instructions": [
        "discharge instructions",
        "patient instructions"
    ],
    "followup_instructions": [
        "followup instructions",
        "follow-up instructions",
        "follow up instructions",
        "followup",
        "follow-up"
    ],
    "transitional_issues": [
        "transitional issues",
        "issues to be addressed after discharge",
        "pending results"
    ],
}

# Extra headers are used as boundaries only.
# They prevent one useful section from swallowing the next section.
BOUNDARY_ONLY_HEADERS = [
    "name",
    "unit no",
    "admission date",
    "discharge date",
    "date of birth",
    "sex",
    "service",
    "allergies",
    "attending",
    "chief complaint",
    "major surgical or invasive procedure",
    "major surgical procedure",
    "surgical or invasive procedure",
    "history of present illness",
    "hpi",
    "past medical history",
    "pmh",
    "social history",
    "family history",
    "physical exam",
    "physical examination",
    "admission physical exam",
    "discharge physical exam",
    "pertinent results",
    "labs",
    "laboratory data",
    "microbiology",
    "imaging",
    "radiology",
    "procedures",
    "operations/procedures",
    "brief hospital course",
    "hospital course",
    "medications on admission",
    "admission medications",
    "home medications",
    "discharge medications",
    "discharge medication",
    "discharge diagnosis",
    "discharge diagnoses",
    "discharge condition",
    "condition at discharge",
    "discharge disposition",
    "disposition",
    "facility",
    "discharge instructions",
    "patient instructions",
    "followup instructions",
    "follow-up instructions",
    "follow up instructions",
    "followup",
    "follow-up",
    "appointments",
    "future appointments",
    "transitional issues",
    "issues to be addressed after discharge",
    "pending results",
    "code status",
    "advance directive",
]

ALIAS_TO_CANONICAL = {}
for canonical, aliases in TARGET_SECTION_ALIASES.items():
    for alias in aliases:
        ALIAS_TO_CANONICAL[alias.lower()] = canonical

ALL_HEADER_ALIASES = sorted(set(list(ALIAS_TO_CANONICAL.keys()) + BOUNDARY_ONLY_HEADERS), key=len, reverse=True)

HEADER_PATTERN = re.compile(
    r"(?im)^[ \t]*("
    + "|".join(re.escape(x) for x in ALL_HEADER_ALIASES)
    + r")[ \t]*:[ \t]*(?:\n|$)"
)

def normalize_header(h):
    h = h.strip().lower()
    h = re.sub(r"\s+", " ", h)
    return ALIAS_TO_CANONICAL.get(h)

def extract_sections(text):
    matches = list(HEADER_PATTERN.finditer(text))
    sections = {}

    for i, m in enumerate(matches):
        canonical = normalize_header(m.group(1))

        # We use all headers as boundaries, but only store target sections.
        if not canonical:
            continue

        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip()

        if canonical not in sections or len(content) > len(sections[canonical]):
            sections[canonical] = content

    return sections

def clean_text(x):
    x = x or ""
    x = re.sub(r"\n{3,}", "\n\n", x)
    return x.strip()

def truncate_words(text, max_words):
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]) + "\n[TRUNCATED_FOR_PILOT]"

def has_bad_section_leak(text):
    bad_markers = [
        "\nDischarge Condition:",
        "\nDischarge Disposition:",
        "\nFacility:",
        "\nFollowup Instructions:",
        "\nFollow-up Instructions:",
        "\nDischarge Instructions:",
        "\nBrief Hospital Course:",
        "\nMedications on Admission:",
        "\nDischarge Diagnosis:",
        "\nDischarge Medications:",
    ]
    return any(m.lower() in text.lower() for m in bad_markers)

def make_task_a(row, sections):
    prompt = f"""You are evaluating clinical note understanding.

Given the Brief Hospital Course from a discharge summary, generate the physician-authored discharge endpoints that should follow from the clinical narrative.

Return ONLY valid JSON with this schema:
{{
  "discharge_diagnoses": [],
  "discharge_medications": [],
  "discharge_instructions": "",
  "followup_instructions": ""
}}

Brief Hospital Course:
{truncate_words(clean_text(sections["brief_hospital_course"]), 1800)}
"""
    reference = {
        "discharge_diagnoses": clean_text(sections.get("discharge_diagnosis", "")),
        "discharge_medications": clean_text(sections.get("discharge_medications", "")),
        "discharge_instructions": clean_text(sections.get("discharge_instructions", "")),
        "followup_instructions": clean_text(sections.get("followup_instructions", ""))
    }
    return {
        "task_id": "task_a_section_grounded_endpoint_prediction",
        "note_id": row["note_id"],
        "subject_id": row["subject_id"],
        "hadm_id": row["hadm_id"],
        "charttime": row["charttime"],
        "prompt": prompt,
        "reference": reference
    }

def make_task_b(row, sections):
    prompt = f"""You are evaluating medication reconciliation in a discharge summary.

Given the medications on admission and the discharge medications, identify which medications were continued, newly started, stopped, or changed. Use only evidence from the provided sections.

Return ONLY valid JSON with this schema:
{{
  "continued": [],
  "started": [],
  "stopped": [],
  "dose_changed": [],
  "uncertain": []
}}

Medications on Admission:
{truncate_words(clean_text(sections["medications_on_admission"]), 1000)}

Discharge Medications:
{truncate_words(clean_text(sections["discharge_medications"]), 1000)}
"""
    reference = {
        "medications_on_admission": clean_text(sections.get("medications_on_admission", "")),
        "discharge_medications": clean_text(sections.get("discharge_medications", ""))
    }
    return {
        "task_id": "task_b_medication_reconciliation",
        "note_id": row["note_id"],
        "subject_id": row["subject_id"],
        "hadm_id": row["hadm_id"],
        "charttime": row["charttime"],
        "prompt": prompt,
        "reference": reference
    }

def make_task_c(subject_id, notes):
    notes = sorted(notes, key=lambda x: x["charttime"])
    selected = notes[:5]

    blocks = []
    reference = {}

    for i, item in enumerate(selected, start=1):
        dx = clean_text(item["sections"].get("discharge_diagnosis", ""))
        meds = clean_text(item["sections"].get("discharge_medications", ""))

        blocks.append(f"""Admission {i}
Date: {item["charttime"]}
Discharge Diagnosis:
{truncate_words(dx, 400)}

Discharge Medications:
{truncate_words(meds, 500)}
""")

        reference[f"admission_{i}"] = {
            "note_id": item["note_id"],
            "hadm_id": item["hadm_id"],
            "charttime": item["charttime"],
            "discharge_diagnosis": dx,
            "discharge_medications": meds
        }

    prompt = f"""You are evaluating longitudinal clinical note tracking.

Below are discharge diagnoses and discharge medications from repeated admissions for the same patient in chronological order.

Identify newly documented diagnoses, persistent diagnoses, reappearing diagnoses, newly documented medications, persistent medications, and dropped medications across admissions.

Do not claim that a diagnosis is clinically resolved only because it is absent from a later note. Use "not_redocumented" instead.

Return ONLY valid JSON with this schema:
{{
  "newly_documented_diagnoses": [],
  "persistent_diagnoses": [],
  "reappearing_diagnoses": [],
  "not_redocumented_diagnoses": [],
  "newly_documented_medications": [],
  "persistent_medications": [],
  "dropped_medications": [],
  "uncertain": []
}}

{chr(10).join(blocks)}
"""
    return {
        "task_id": "task_c_longitudinal_tracking",
        "subject_id": subject_id,
        "num_admissions_in_context": len(selected),
        "note_ids": [x["note_id"] for x in selected],
        "hadm_ids": [x["hadm_id"] for x in selected],
        "prompt": prompt,
        "reference": reference
    }

def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def main():
    task_a_pool = []
    task_b_pool = []
    longitudinal = defaultdict(list)

    section_debug_counts = defaultdict(int)
    leak_counts = defaultdict(int)

    print(f"[INFO] Reading {CSV_PATH}")

    with open(CSV_PATH, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)

        for idx, row in enumerate(reader, start=1):
            text = row.get("text", "") or ""
            sections = extract_sections(text)

            for s, val in sections.items():
                section_debug_counts[s] += 1
                if has_bad_section_leak(val):
                    leak_counts[s] += 1

            if all(k in sections for k in [
                "brief_hospital_course",
                "discharge_diagnosis",
                "discharge_medications",
                "discharge_instructions",
                "followup_instructions"
            ]):
                task_a_pool.append((row, sections))

            if all(k in sections for k in [
                "medications_on_admission",
                "discharge_medications"
            ]):
                task_b_pool.append((row, sections))

            if all(k in sections for k in [
                "discharge_diagnosis",
                "discharge_medications"
            ]):
                sid = row.get("subject_id", "")
                if sid:
                    longitudinal[sid].append({
                        "note_id": row.get("note_id", ""),
                        "hadm_id": row.get("hadm_id", ""),
                        "charttime": row.get("charttime", ""),
                        "sections": sections
                    })

            if idx % 50000 == 0:
                print(f"[INFO] Processed {idx:,} rows")

    random.shuffle(task_a_pool)
    random.shuffle(task_b_pool)

    task_a = [make_task_a(row, sec) for row, sec in task_a_pool[:N_TASK_A]]
    task_b = [make_task_b(row, sec) for row, sec in task_b_pool[:N_TASK_B]]

    long_candidates = [(sid, notes) for sid, notes in longitudinal.items() if len(notes) >= 3]
    random.shuffle(long_candidates)
    task_c = [make_task_c(sid, notes) for sid, notes in long_candidates[:N_TASK_C_PATIENTS]]

    write_jsonl(os.path.join(OUT_DIR, "task_a_pilot.jsonl"), task_a)
    write_jsonl(os.path.join(OUT_DIR, "task_b_pilot.jsonl"), task_b)
    write_jsonl(os.path.join(OUT_DIR, "task_c_pilot.jsonl"), task_c)

    summary = {
        "random_seed": RANDOM_SEED,
        "section_debug_counts": dict(sorted(section_debug_counts.items())),
        "section_leak_marker_counts": dict(sorted(leak_counts.items())),
        "task_a_pool_size": len(task_a_pool),
        "task_b_pool_size": len(task_b_pool),
        "task_c_patient_pool_size": len(long_candidates),
        "task_a_pilot_size": len(task_a),
        "task_b_pilot_size": len(task_b),
        "task_c_pilot_size": len(task_c),
        "output_dir": OUT_DIR
    }

    with open(os.path.join(SUMMARY_DIR, "phase2_pilot_v2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    txt = os.path.join(SUMMARY_DIR, "phase2_pilot_v2_summary.txt")
    with open(txt, "w", encoding="utf-8") as f:
        f.write("ClinTrust Phase 2 v2: Clean Pilot Task Construction\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"random_seed: {RANDOM_SEED}\n")
        f.write(f"task_a_pool_size: {len(task_a_pool):,}\n")
        f.write(f"task_b_pool_size: {len(task_b_pool):,}\n")
        f.write(f"task_c_patient_pool_size: {len(long_candidates):,}\n")
        f.write(f"task_a_pilot_size: {len(task_a):,}\n")
        f.write(f"task_b_pilot_size: {len(task_b):,}\n")
        f.write(f"task_c_pilot_size: {len(task_c):,}\n")
        f.write(f"output_dir: {OUT_DIR}\n\n")

        f.write("section_debug_counts:\n")
        for k, v in sorted(section_debug_counts.items()):
            f.write(f"  {k}: {v:,}\n")

        f.write("\nsection_leak_marker_counts:\n")
        if leak_counts:
            for k, v in sorted(leak_counts.items()):
                f.write(f"  {k}: {v:,}\n")
        else:
            f.write("  none\n")

    print("[DONE] Clean pilot tasks created.")
    print(open(txt, "r", encoding="utf-8").read())

if __name__ == "__main__":
    main()
