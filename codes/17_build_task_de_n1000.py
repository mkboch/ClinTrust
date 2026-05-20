import csv, gzip, json, random, re, sys
from pathlib import Path

csv.field_size_limit(sys.maxsize)

RAW = Path("/home/manikm/med_struct_audit/Dataset/discharge.csv.gz")
OUT_D = Path("data/processed/task_d_n1000/task_d_n1000.jsonl")
OUT_E = Path("data/processed/task_e_n1000/task_e_n1000.jsonl")
SUM_D = Path("data/processed/task_d_n1000/task_d_n1000_summary.json")
SUM_E = Path("data/processed/task_e_n1000/task_e_n1000_summary.json")

SEED = 42
TARGET_N = 1000

SECTION_HEADERS = [
    "brief hospital course",
    "hospital course",
    "discharge diagnosis",
    "discharge diagnoses",
    "discharge medications",
    "discharge instructions",
    "followup instructions",
    "follow-up instructions",
    "follow up instructions",
    "transitional issues",
    "pending results",
    "discharge condition",
    "condition at discharge",
    "medications on admission",
    "major surgical or invasive procedure",
    "history of present illness",
    "past medical history",
    "allergies",
    "physical exam",
    "pertinent results",
    "social history",
    "family history",
]

HEADER_RE = re.compile(
    r"^\s*(" + "|".join(re.escape(h) for h in SECTION_HEADERS) + r")\s*:?\s*$",
    re.I,
)

def norm_header(line: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", line.lower()).strip()

HEADER_NORMS = {norm_header(h): h for h in SECTION_HEADERS}

def extract_sections(text: str):
    lines = text.splitlines()
    markers = []
    for i, line in enumerate(lines):
        n = norm_header(line)
        if n in HEADER_NORMS:
            markers.append((i, HEADER_NORMS[n]))
    sections = {}
    for idx, (start_i, header) in enumerate(markers):
        end_i = markers[idx + 1][0] if idx + 1 < len(markers) else len(lines)
        body = "\n".join(lines[start_i + 1:end_i]).strip()
        key = norm_header(header).replace(" ", "_")
        if body:
            sections[key] = body
    return sections

def first_nonempty(sections, keys):
    for k in keys:
        if sections.get(k, "").strip():
            return sections[k].strip()
    return ""

def clean_short(s, max_chars=9000):
    s = re.sub(r"\n{3,}", "\n\n", s.strip())
    return s[:max_chars]

def make_task_d(row, sections):
    brief = first_nonempty(sections, ["brief_hospital_course", "hospital_course"])
    followup = first_nonempty(sections, ["followup_instructions", "follow_up_instructions", "follow_up_instructions"])
    transitional = first_nonempty(sections, ["transitional_issues", "pending_results"])
    discharge_instr = first_nonempty(sections, ["discharge_instructions"])
    if not brief:
        return None
    if not (followup or transitional or discharge_instr):
        return None
    return {
        "task": "task_d",
        "note_id": row.get("note_id"),
        "subject_id": row.get("subject_id"),
        "hadm_id": row.get("hadm_id"),
        "input": {
            "brief_hospital_course": clean_short(brief),
        },
        "reference": {
            "followup_instructions": clean_short(followup, 6000),
            "transitional_issues": clean_short(transitional, 6000),
            "discharge_instructions": clean_short(discharge_instr, 6000),
        },
        "target_schema": {
            "followup_instructions": [],
            "transitional_issues": [],
            "discharge_planning_needs": [],
            "uncertain": [],
        },
    }

def make_task_e(row, sections):
    brief = first_nonempty(sections, ["brief_hospital_course", "hospital_course"])
    condition = first_nonempty(sections, ["discharge_condition", "condition_at_discharge"])
    diagnosis = first_nonempty(sections, ["discharge_diagnosis", "discharge_diagnoses"])
    if not brief or not condition:
        return None
    return {
        "task": "task_e",
        "note_id": row.get("note_id"),
        "subject_id": row.get("subject_id"),
        "hadm_id": row.get("hadm_id"),
        "input": {
            "brief_hospital_course": clean_short(brief),
        },
        "reference": {
            "discharge_condition": clean_short(condition, 4000),
            "discharge_diagnosis": clean_short(diagnosis, 4000),
        },
        "target_schema": {
            "discharge_condition": "",
            "clinical_status_at_discharge": [],
            "discharge_readiness_factors": [],
            "uncertain": [],
        },
    }

def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def main():
    if not RAW.exists():
        raise SystemExit(f"[STOP] raw file missing: {RAW}")

    pool_d, pool_e = [], []
    total = 0

    with gzip.open(RAW, "rt", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += 1
            text = row.get("text") or ""
            if not text.strip():
                continue
            sections = extract_sections(text)

            d = make_task_d(row, sections)
            if d is not None:
                pool_d.append(d)

            e = make_task_e(row, sections)
            if e is not None:
                pool_e.append(e)

    random.seed(SEED)
    random.shuffle(pool_d)
    random.shuffle(pool_e)

    rows_d = pool_d[:TARGET_N]
    rows_e = pool_e[:TARGET_N]

    write_jsonl(OUT_D, rows_d)
    write_jsonl(OUT_E, rows_e)

    summary_d = {
        "task": "task_d",
        "random_seed": SEED,
        "target_n": TARGET_N,
        "candidate_pool": len(pool_d),
        "written_n": len(rows_d),
        "output_file": str(OUT_D.resolve()),
    }
    summary_e = {
        "task": "task_e",
        "random_seed": SEED,
        "target_n": TARGET_N,
        "candidate_pool": len(pool_e),
        "written_n": len(rows_e),
        "output_file": str(OUT_E.resolve()),
    }

    SUM_D.write_text(json.dumps(summary_d, indent=2), encoding="utf-8")
    SUM_E.write_text(json.dumps(summary_e, indent=2), encoding="utf-8")

    print("===== TASK D/E BUILD SUMMARY =====")
    print(json.dumps({"total_rows_scanned": total, "task_d": summary_d, "task_e": summary_e}, indent=2))
    print("===== LINE COUNTS =====")
    print(f"{sum(1 for _ in OUT_D.open())} {OUT_D}")
    print(f"{sum(1 for _ in OUT_E.open())} {OUT_E}")

if __name__ == "__main__":
    main()
