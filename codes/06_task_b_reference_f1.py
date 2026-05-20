#!/usr/bin/env python3
import json
import os
import re
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(os.path.expanduser("~/clintrust_mimic"))
PARSED_PATH = ROOT / "results/phase3_inference/task_b_n300_eval/task_b_n300_parsed_outputs.jsonl"
OUT_DIR = ROOT / "results/phase3_inference/task_b_n300_eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STOPWORDS = {
    "tablet", "tablets", "capsule", "capsules", "solution", "suspension", "injection",
    "sig", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "po", "iv", "sc", "subcutaneous", "oral", "daily", "day", "days", "qday", "bid", "tid",
    "qid", "qhs", "qam", "qpm", "q6h", "q8h", "q12h", "q24h", "prn", "refills", "disp",
    "as", "needed", "for", "the", "and", "or", "with", "without", "take", "use", "by",
    "mouth", "mg", "mcg", "ml", "unit", "units", "dose", "doses", "route", "times",
    "delayed", "release", "extended", "e", "c", "ec", "sustained", "hr", "hrs"
}

# Common non-drug lines in discharge medication sections.
NON_DRUG_PATTERNS = [
    r"^discharge disposition",
    r"^facility",
    r"^home$",
    r"^extended care",
    r"^rehab",
    r"^skilled nursing",
    r"^please",
    r"^instructions?",
    r"^insulin instructions?$",
]

def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def normalize_basic(s):
    s = str(s or "").lower()
    s = s.replace("___", " ")
    s = re.sub(r"\[[^\]]+\]", " ", s)
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^a-z0-9/%\-\s]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def canonical_drug_name(line):
    """
    Heuristic medication-name extraction.
    This is intentionally simple and auditable:
    - remove numbering
    - take text before Sig when available
    - remove dose-like tokens
    - keep first 1-4 meaningful tokens
    """
    line = normalize_basic(line)
    line = re.sub(r"^\d+\s*[\.\)]\s*", "", line)
    line = re.split(r"\bsig\b|\btake\b|\bdose\b|\bdisp\b|\brefills\b", line)[0]
    line = re.split(r"\s+-\s+", line)[0]
    line = line.strip()

    for pat in NON_DRUG_PATTERNS:
        if re.search(pat, line):
            return ""

    toks = line.split()
    keep = []
    for t in toks:
        if re.fullmatch(r"\d+(\.\d+)?", t):
            continue
        if re.fullmatch(r"\d+(\.\d+)?(mg|mcg|ml|unit|units|g|%)", t):
            continue
        if t in STOPWORDS:
            continue
        if len(t) <= 1:
            continue
        keep.append(t)
        if len(keep) >= 4:
            break

    # Remove common leading dosage-form words.
    while keep and keep[0] in STOPWORDS:
        keep = keep[1:]

    return " ".join(keep).strip()

def split_med_lines(section_text):
    text = section_text or ""
    text = text.replace("\r\n", "\n")
    text = re.sub(r"\n\s+", "\n", text)

    # Start a new item before numbered medication entries.
    text = re.sub(r"\n(?=\d+\.\s)", "\n@@ITEM@@", text)
    if re.match(r"^\s*\d+\.\s", text):
        text = "@@ITEM@@" + text

    if "@@ITEM@@" in text:
        raw_items = [x.strip() for x in text.split("@@ITEM@@") if x.strip()]
    else:
        raw_items = [x.strip() for x in text.split("\n") if x.strip()]

    # Merge very short continuation lines is hard. For now, extract canonical names from each item/line.
    meds = []
    for item in raw_items:
        # Some admission sections are simple one-med-per-line.
        if len(item.split("\n")) > 1 and not re.match(r"^\d+\.", item.strip()):
            subitems = [x.strip() for x in item.split("\n") if x.strip()]
        else:
            subitems = [item]

        for sub in subitems:
            name = canonical_drug_name(sub)
            if name:
                meds.append(name)

    return set(meds)

def output_category_set(parsed_output, key):
    vals = parsed_output.get(key, [])
    if isinstance(vals, str):
        vals = [vals]
    if not isinstance(vals, list):
        vals = [str(vals)]

    meds = set()
    for v in vals:
        name = canonical_drug_name(v)
        if name:
            meds.add(name)
    return meds

def prf(pred, ref):
    pred = set(pred)
    ref = set(ref)
    tp = len(pred & ref)
    fp = len(pred - ref)
    fn = len(ref - pred)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}

def main():
    rows = read_jsonl(PARSED_PATH)

    per_row = []
    aggregate = defaultdict(list)
    count_stats = Counter()

    for row in rows:
        ref = row["reference"]
        parsed = row["parsed_output"]

        admit = split_med_lines(ref.get("medications_on_admission", ""))
        discharge = split_med_lines(ref.get("discharge_medications", ""))

        ref_continued = admit & discharge
        ref_started = discharge - admit
        ref_stopped = admit - discharge

        pred_continued = output_category_set(parsed, "continued")
        pred_started = output_category_set(parsed, "started")
        pred_stopped = output_category_set(parsed, "stopped")

        scores = {
            "continued": prf(pred_continued, ref_continued),
            "started": prf(pred_started, ref_started),
            "stopped": prf(pred_stopped, ref_stopped),
        }

        for k in ["continued", "started", "stopped"]:
            for metric in ["precision", "recall", "f1"]:
                aggregate[f"{k}_{metric}"].append(scores[k][metric])

        count_stats["rows"] += 1
        count_stats["ref_admission_meds_total"] += len(admit)
        count_stats["ref_discharge_meds_total"] += len(discharge)
        count_stats["ref_continued_total"] += len(ref_continued)
        count_stats["ref_started_total"] += len(ref_started)
        count_stats["ref_stopped_total"] += len(ref_stopped)

        per_row.append({
            "idx": row["idx"],
            "note_id": row["note_id"],
            "reference_sets": {
                "admission": sorted(admit),
                "discharge": sorted(discharge),
                "continued": sorted(ref_continued),
                "started": sorted(ref_started),
                "stopped": sorted(ref_stopped),
            },
            "prediction_sets": {
                "continued": sorted(pred_continued),
                "started": sorted(pred_started),
                "stopped": sorted(pred_stopped),
            },
            "scores": scores
        })

    summary = {
        "input_file": str(PARSED_PATH),
        "rows_evaluated": len(rows),
        "method": "auditable lexical medication-set matching; first-pass heuristic, not RxNorm",
        "aggregate_mean_scores": {
            k: sum(v) / len(v) if v else 0.0
            for k, v in sorted(aggregate.items())
        },
        "count_stats": dict(count_stats),
        "example_rows": per_row[:5],
    }

    out_json = OUT_DIR / "task_b_n300_reference_f1_summary.json"
    out_txt = OUT_DIR / "task_b_n300_reference_f1_summary.txt"
    out_rows = OUT_DIR / "task_b_n300_reference_f1_per_row.jsonl"

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with open(out_rows, "w", encoding="utf-8") as f:
        for r in per_row:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("ClinTrust Task B n=300 Reference F1 Summary\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Rows evaluated: {summary['rows_evaluated']}\n")
        f.write(f"Method: {summary['method']}\n\n")
        f.write("Aggregate mean scores:\n")
        for k, v in summary["aggregate_mean_scores"].items():
            f.write(f"  {k}: {v:.3f}\n")
        f.write("\nCount stats:\n")
        for k, v in summary["count_stats"].items():
            f.write(f"  {k}: {v}\n")
        f.write("\nExample first row:\n")
        if per_row:
            ex = per_row[0]
            f.write(json.dumps(ex, indent=2, ensure_ascii=False)[:4000])
            f.write("\n")

    print(open(out_txt, "r", encoding="utf-8").read())
    print(f"[DONE] JSON summary: {out_json}")
    print(f"[DONE] Per-row scores: {out_rows}")

if __name__ == "__main__":
    main()
