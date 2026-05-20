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

BRAND_GENERIC = {
    "januvia": "sitagliptin",
    "toprol xl": "metoprolol",
    "lopressor": "metoprolol",
    "lasix": "furosemide",
    "plavix": "clopidogrel",
    "coumadin": "warfarin",
    "synthroid": "levothyroxine",
    "levoxyl": "levothyroxine",
    "prilosec": "omeprazole",
    "protonix": "pantoprazole",
    "tylenol": "acetaminophen",
    "motrin": "ibuprofen",
    "advil": "ibuprofen",
    "dilaudid": "hydromorphone",
    "percocet": "oxycodone acetaminophen",
    "zofran": "ondansetron",
    "lipitor": "atorvastatin",
    "zocor": "simvastatin",
    "norvasc": "amlodipine",
    "glucophage": "metformin",
    "lantus": "insulin glargine",
    "humalog": "insulin lispro",
    "novolog": "insulin aspart",
    "neurontin": "gabapentin",
    "keppra": "levetiracetam",
    "flagyl": "metronidazole",
    "bactrim": "sulfamethoxazole trimethoprim",
    "flomax": "tamsulosin",
    "spiriva": "tiotropium",
    "advair": "fluticasone salmeterol",
    "singulair": "montelukast",
    "abilify": "aripiprazole",
    "geodon": "ziprasidone",
    "depakote": "divalproex",
    "lamictal": "lamotrigine",
    "xanax": "alprazolam",
    "ativan": "lorazepam",
    "klonopin": "clonazepam",
    "seroquel": "quetiapine",
    "prozac": "fluoxetine",
    "celexa": "citalopram",
    "lexapro": "escitalopram",
    "effexor": "venlafaxine",
    "paxil": "paroxetine",
    "zoloft": "sertraline",
    "colace": "docusate",
    "senokot": "senna",
    "miralax": "polyethylene glycol",
}

# Map multi-token generic variants to canonical names.
GENERIC_NORMALIZATION = {
    "metoprolol tartrate": "metoprolol",
    "metoprolol succinate": "metoprolol",
    "metoprolol succinate xl": "metoprolol",
    "insulin glargine": "insulin glargine",
    "glargine": "insulin glargine",
    "insulin lispro": "insulin lispro",
    "insulin aspart": "insulin aspart",
    "nitroglycerin sl": "nitroglycerin",
    "nitroglycerin sublingual": "nitroglycerin",
    "ipratropium bromide": "ipratropium",
    "albuterol sulfate": "albuterol",
    "sulfamethoxazole trimethoprim": "sulfamethoxazole trimethoprim",
    "trimethoprim sulfamethoxazole": "sulfamethoxazole trimethoprim",
    "calcium carbonate": "calcium carbonate",
    "magnesium hydroxide": "magnesium hydroxide",
    "docusate sodium": "docusate",
    "sodium chloride": "sodium chloride",
    "potassium chloride": "potassium chloride",
    "ferrous sulfate": "ferrous sulfate",
    "folic acid": "folic acid",
}

STOPWORDS = {
    "tablet", "tablets", "capsule", "capsules", "solution", "suspension", "injection",
    "syringe", "packet", "patch", "cream", "ointment", "lotion", "drops", "drop",
    "sig", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "po", "iv", "sc", "subcutaneous", "oral", "daily", "day", "days", "qday", "bid", "tid",
    "qid", "qhs", "qam", "qpm", "q6h", "q8h", "q12h", "q24h", "q4h", "q2h", "prn",
    "refills", "disp", "as", "needed", "for", "the", "and", "or", "with", "without",
    "take", "use", "by", "mouth", "mg", "mcg", "ml", "unit", "units", "dose", "doses",
    "route", "times", "delayed", "release", "extended", "sustained", "hr", "hrs", "ec",
    "e", "c", "actuation", "nebulization", "inhalation", "topical", "apply", "appl",
    "recon", "soln", "tab", "tabs", "cap", "caps", "inh", "nas", "both", "eyes",
}

BAD_LINE_PATTERNS = [
    r"^discharge disposition",
    r"^facility",
    r"^home$",
    r"^extended care",
    r"^rehab",
    r"^skilled nursing",
    r"^medications upon transfer",
    r"^insulin instructions?$",
    r"^please ",
    r"^thank you",
    r"^attached",
    r"^sliding scale$",
    r"^see attached",
    r"^duration$",
]

def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def normalize_basic(s):
    s = str(s or "").lower()
    s = s.replace("___", " ")
    s = re.sub(r"\[[^\]]+\]", " ", s)
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^a-z0-9/%\-\s]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def strip_dose_and_instruction(line):
    line = normalize_basic(line)
    line = re.sub(r"^\d+\s*[\.\)]\s*", "", line)
    line = re.split(r"\bsig\b|\btake\b|\bdose\b|\bdisp\b|\brefills\b|\bduration\b|\border date\b", line)[0]
    line = line.strip()
    return line

def canonical_drug_name(line):
    line = strip_dose_and_instruction(line)
    if not line:
        return ""

    for pat in BAD_LINE_PATTERNS:
        if re.search(pat, line):
            return ""

    # Brand/generic phrase replacement before token selection.
    for brand, generic in sorted(BRAND_GENERIC.items(), key=lambda x: len(x[0]), reverse=True):
        if re.search(r"\b" + re.escape(brand) + r"\b", line):
            return generic

    for variant, canonical in sorted(GENERIC_NORMALIZATION.items(), key=lambda x: len(x[0]), reverse=True):
        if re.search(r"\b" + re.escape(variant) + r"\b", line):
            return canonical

    toks = []
    for t in line.split():
        if re.fullmatch(r"\d+(\.\d+)?", t):
            continue
        if re.fullmatch(r"\d+(\.\d+)?(mg|mcg|ml|unit|units|g|%)", t):
            continue
        if t in STOPWORDS:
            continue
        if len(t) <= 1:
            continue
        toks.append(t)

    if not toks:
        return ""

    # Keep first token for common single-drug names, first two if likely compound.
    first_two = " ".join(toks[:2])
    if first_two in GENERIC_NORMALIZATION:
        return GENERIC_NORMALIZATION[first_two]
    if first_two in BRAND_GENERIC:
        return BRAND_GENERIC[first_two]

    first_three = " ".join(toks[:3])
    if first_three in GENERIC_NORMALIZATION:
        return GENERIC_NORMALIZATION[first_three]

    # Avoid keeping diagnosis/administration phrase tails.
    return toks[0]

def split_med_lines(section_text):
    text = section_text or ""
    text = text.replace("\r\n", "\n")

    # Itemize numbered medication lists.
    text = re.sub(r"\n(?=\d+\.\s)", "\n@@ITEM@@", text)
    if re.match(r"^\s*\d+\.\s", text):
        text = "@@ITEM@@" + text

    if "@@ITEM@@" in text:
        raw_items = [x.strip() for x in text.split("@@ITEM@@") if x.strip()]
    else:
        raw_items = [x.strip() for x in text.split("\n") if x.strip()]

    meds = set()
    for item in raw_items:
        # In admission sections, one line often equals one med.
        candidates = [item]
        if "\n" in item and not re.match(r"^\s*\d+\.", item):
            candidates = [x.strip() for x in item.split("\n") if x.strip()]

        for c in candidates:
            name = canonical_drug_name(c)
            if name:
                meds.add(name)

    return meds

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
        "method": "improved auditable lexical medication-set matching with small brand/generic dictionary; not RxNorm",
        "aggregate_mean_scores": {
            k: sum(v) / len(v) if v else 0.0
            for k, v in sorted(aggregate.items())
        },
        "count_stats": dict(count_stats),
        "example_rows": per_row[:5],
    }

    out_json = OUT_DIR / "task_b_n300_reference_f1_improved_summary.json"
    out_txt = OUT_DIR / "task_b_n300_reference_f1_improved_summary.txt"
    out_rows = OUT_DIR / "task_b_n300_reference_f1_improved_per_row.jsonl"

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with open(out_rows, "w", encoding="utf-8") as f:
        for r in per_row:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("ClinTrust Task B n=300 Improved Reference F1 Summary\n")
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
            f.write(json.dumps(per_row[0], indent=2, ensure_ascii=False)[:4000])
            f.write("\n")

    print(open(out_txt, "r", encoding="utf-8").read())
    print(f"[DONE] JSON summary: {out_json}")
    print(f"[DONE] Per-row scores: {out_rows}")

if __name__ == "__main__":
    main()
