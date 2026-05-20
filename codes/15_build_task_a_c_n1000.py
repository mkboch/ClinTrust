#!/usr/bin/env python3
import csv, json, random, re
from pathlib import Path
from collections import defaultdict

ROOT = Path.home() / "clintrust_mimic"
RAW = ROOT / "data/raw/discharge.csv"
OUT_A_DIR = ROOT / "data/processed/task_a_n1000"
OUT_C_DIR = ROOT / "data/processed/task_c_n1000"
OUT_A_DIR.mkdir(parents=True, exist_ok=True)
OUT_C_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
TARGET = 1000
random.seed(SEED)

def norm_space(s):
    return re.sub(r"\s+", " ", (s or "")).strip()

def extract_section(text, names):
    if not text:
        return ""
    # Loose section extractor for MIMIC-style headings.
    lines = text.splitlines()
    target_patterns = [re.compile(rf"^\s*{re.escape(n)}\s*:?\s*$", re.I) for n in names]
    section_starts = []
    for i, line in enumerate(lines):
        for p in target_patterns:
            if p.match(line.strip()):
                section_starts.append(i)
                break
    if not section_starts:
        # fallback: heading appears inline with colon
        joined = text
        for n in names:
            m = re.search(rf"(?im)^\s*{re.escape(n)}\s*:?\s*(.*)$", joined)
            if m:
                start = m.start()
                break
        else:
            return ""
    else:
        start_line = section_starts[0]
        start = sum(len(x) + 1 for x in lines[: start_line + 1])

    # Stop at next likely all-caps/title section heading.
    rest = text[start:]
    stop = len(rest)
    for m in re.finditer(r"(?m)^\s*[A-Z][A-Za-z /()\-]{2,60}:?\s*$", rest):
        if m.start() > 20:
            stop = m.start()
            break
    return rest[:stop].strip()

def load_rows():
    if not RAW.exists():
        raise FileNotFoundError(f"Missing raw file: {RAW}")
    rows = []
    with RAW.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            text = r.get("text") or r.get("note_text") or ""
            note_id = r.get("note_id") or r.get("note_id_x") or ""
            subject_id = r.get("subject_id") or ""
            hadm_id = r.get("hadm_id") or ""
            charttime = r.get("charttime") or r.get("storetime") or ""
            rows.append({
                "note_id": note_id,
                "subject_id": str(subject_id),
                "hadm_id": str(hadm_id),
                "charttime": charttime,
                "text": text,
            })
    return rows

def build_task_a(rows):
    candidates = []
    for r in rows:
        text = r["text"]
        bhc = extract_section(text, ["Brief Hospital Course", "Hospital Course"])
        ddx = extract_section(text, ["Discharge Diagnosis", "Discharge Diagnoses", "Discharge Diagnosis(es)"])
        dmeds = extract_section(text, ["Discharge Medications", "Discharge Medication"])
        dinst = extract_section(text, ["Discharge Instructions", "Discharge Instruction"])
        follow = extract_section(text, ["Followup Instructions", "Follow-up Instructions", "Follow up Instructions", "Followup"])

        # Require source BHC and at least two target endpoint sections.
        endpoint_count = sum(bool(norm_space(x)) for x in [ddx, dmeds, dinst, follow])
        if len(norm_space(bhc).split()) >= 50 and endpoint_count >= 2:
            # Simple leakage guard: skip if brief course itself appears to contain target headings.
            bhc_lower = bhc.lower()
            if "discharge medications" in bhc_lower or "discharge diagnosis" in bhc_lower:
                continue
            candidates.append({
                "task": "task_a",
                "note_id": r["note_id"],
                "subject_id": r["subject_id"],
                "hadm_id": r["hadm_id"],
                "input": {
                    "brief_hospital_course": bhc,
                },
                "reference": {
                    "discharge_diagnoses": ddx,
                    "discharge_medications": dmeds,
                    "discharge_instructions": dinst,
                    "followup_instructions": follow,
                },
            })
    random.shuffle(candidates)
    sample = candidates[: min(TARGET, len(candidates))]
    out = OUT_A_DIR / "task_a_n1000.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for x in sample:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    summary = {
        "task": "task_a",
        "random_seed": SEED,
        "target_n": TARGET,
        "candidate_pool": len(candidates),
        "written_n": len(sample),
        "output_file": str(out),
    }
    (OUT_A_DIR / "task_a_n1000_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_A_DIR / "task_a_n1000_summary.txt").write_text(
        "\n".join(f"{k}: {v}" for k, v in summary.items()) + "\n",
        encoding="utf-8",
    )
    return summary

def build_task_c(rows):
    by_subject = defaultdict(list)
    for r in rows:
        ddx = extract_section(r["text"], ["Discharge Diagnosis", "Discharge Diagnoses", "Discharge Diagnosis(es)"])
        dmeds = extract_section(r["text"], ["Discharge Medications", "Discharge Medication"])
        if norm_space(ddx) and norm_space(dmeds):
            by_subject[r["subject_id"]].append({
                "note_id": r["note_id"],
                "hadm_id": r["hadm_id"],
                "charttime": r["charttime"],
                "discharge_diagnosis": ddx,
                "discharge_medications": dmeds,
            })

    candidates = []
    for subject_id, admits in by_subject.items():
        # Need longitudinal signal. Keep subjects with at least 3 admissions.
        if len(admits) < 3:
            continue
        admits = sorted(admits, key=lambda x: (x.get("charttime") or "", x.get("hadm_id") or ""))
        # Limit very long histories to latest 5 to control prompt length.
        context = admits[-5:]
        candidates.append({
            "task": "task_c",
            "subject_id": subject_id,
            "num_admissions_in_context": len(context),
            "input": {
                "admissions": context,
            },
            "reference": {
                "admissions": context
            },
        })

    random.shuffle(candidates)
    sample = candidates[: min(TARGET, len(candidates))]
    out = OUT_C_DIR / "task_c_n1000.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for x in sample:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    summary = {
        "task": "task_c",
        "random_seed": SEED,
        "target_n": TARGET,
        "candidate_pool": len(candidates),
        "written_n": len(sample),
        "output_file": str(out),
        "note": "If written_n < 1000, there were not enough eligible longitudinal subjects under current filters.",
    }
    (OUT_C_DIR / "task_c_n1000_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_C_DIR / "task_c_n1000_summary.txt").write_text(
        "\n".join(f"{k}: {v}" for k, v in summary.items()) + "\n",
        encoding="utf-8",
    )
    return summary

def main():
    rows = load_rows()
    print(f"Loaded rows: {len(rows):,}")
    a = build_task_a(rows)
    c = build_task_c(rows)

    print("\n===== TASK A n=1000 BUILD SUMMARY =====")
    print(json.dumps(a, indent=2))
    print("\n===== TASK C n=1000 BUILD SUMMARY =====")
    print(json.dumps(c, indent=2))

    print("\n===== LINE COUNTS =====")
    for p in [OUT_A_DIR / "task_a_n1000.jsonl", OUT_C_DIR / "task_c_n1000.jsonl"]:
        n = sum(1 for _ in p.open("r", encoding="utf-8"))
        print(f"{n:>6} {p}")

if __name__ == "__main__":
    main()
