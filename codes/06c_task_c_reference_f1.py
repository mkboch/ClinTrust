#!/usr/bin/env python3
import json
import os
import re
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(os.path.expanduser("~/clintrust_mimic"))
RESULTS_ROOT = ROOT / "results/phase3_inference"
OUT_DIR = RESULTS_ROOT / "task_c_n100_eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_KEYS = [
    "newly_documented_diagnoses",
    "persistent_diagnoses",
    "reappearing_diagnoses",
    "not_redocumented_diagnoses",
    "newly_documented_medications",
    "persistent_medications",
    "dropped_medications",
    "uncertain",
]

BRAND_GENERIC = {
    "januvia": "sitagliptin", "toprol xl": "metoprolol", "lopressor": "metoprolol",
    "lasix": "furosemide", "plavix": "clopidogrel", "coumadin": "warfarin",
    "synthroid": "levothyroxine", "levoxyl": "levothyroxine", "prilosec": "omeprazole",
    "protonix": "pantoprazole", "tylenol": "acetaminophen", "motrin": "ibuprofen",
    "advil": "ibuprofen", "dilaudid": "hydromorphone", "percocet": "oxycodone acetaminophen",
    "zofran": "ondansetron", "lipitor": "atorvastatin", "zocor": "simvastatin",
    "norvasc": "amlodipine", "glucophage": "metformin", "lantus": "insulin glargine",
    "humalog": "insulin lispro", "novolog": "insulin aspart", "neurontin": "gabapentin",
    "keppra": "levetiracetam", "flagyl": "metronidazole", "bactrim": "sulfamethoxazole trimethoprim",
    "flomax": "tamsulosin", "spiriva": "tiotropium", "advair": "fluticasone salmeterol",
    "singulair": "montelukast", "abilify": "aripiprazole", "geodon": "ziprasidone",
    "depakote": "divalproex", "lamictal": "lamotrigine", "xanax": "alprazolam",
    "ativan": "lorazepam", "klonopin": "clonazepam", "seroquel": "quetiapine",
    "prozac": "fluoxetine", "celexa": "citalopram", "lexapro": "escitalopram",
    "effexor": "venlafaxine", "paxil": "paroxetine", "zoloft": "sertraline",
    "colace": "docusate", "senokot": "senna", "miralax": "polyethylene glycol",
}

GENERIC_NORMALIZATION = {
    "metoprolol tartrate": "metoprolol", "metoprolol succinate": "metoprolol",
    "metoprolol succinate xl": "metoprolol", "glargine": "insulin glargine",
    "insulin glargine": "insulin glargine", "insulin lispro": "insulin lispro",
    "insulin aspart": "insulin aspart", "nitroglycerin sl": "nitroglycerin",
    "nitroglycerin sublingual": "nitroglycerin", "ipratropium bromide": "ipratropium",
    "albuterol sulfate": "albuterol", "trimethoprim sulfamethoxazole": "sulfamethoxazole trimethoprim",
    "sulfamethoxazole trimethoprim": "sulfamethoxazole trimethoprim",
    "docusate sodium": "docusate", "calcium carbonate": "calcium carbonate",
    "magnesium hydroxide": "magnesium hydroxide", "sodium chloride": "sodium chloride",
    "potassium chloride": "potassium chloride", "ferrous sulfate": "ferrous sulfate",
    "folic acid": "folic acid",
}

MED_STOPWORDS = {
    "tablet","tablets","capsule","capsules","solution","suspension","injection","syringe","packet",
    "patch","cream","ointment","lotion","drops","drop","sig","one","two","three","four","five",
    "six","seven","eight","nine","ten","po","iv","sc","subcutaneous","oral","daily","day","days",
    "qday","bid","tid","qid","qhs","qam","qpm","q6h","q8h","q12h","q24h","q4h","q2h","prn",
    "refills","disp","as","needed","for","the","and","or","with","without","take","use","by",
    "mouth","mg","mcg","ml","unit","units","dose","doses","route","times","delayed","release",
    "extended","sustained","hr","hrs","ec","e","c","actuation","nebulization","inhalation",
    "topical","apply","appl","recon","soln","tab","tabs","cap","caps","inh","nas","both","eyes",
}

DX_STOPWORDS = {
    "primary", "secondary", "diagnosis", "diagnoses", "discharge", "condition", "status",
    "history", "past", "medical", "other", "principal", "final", "active", "resolved",
    "none", "unknown", "defer", "axis", "code", "v", "ii", "iii", "iv", "and", "or", "with",
    "without", "the", "of", "for", "to", "in", "on", "s/p", "sp"
}

BAD_MED_PATTERNS = [
    r"^discharge disposition", r"^facility", r"^home$", r"^extended care", r"^rehab",
    r"^skilled nursing", r"^medications upon transfer", r"^insulin instructions?$",
    r"^please ", r"^thank you", r"^attached", r"^sliding scale$", r"^see attached", r"^duration$",
]

def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

def extract_json_object(text):
    text = (text or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    text = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.I).strip()
    text = re.sub(r"```$", "", text.strip()).strip()
    try:
        return json.loads(text), None
    except Exception:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end+1]), None
        except Exception as e:
            return None, str(e)
    return None, "no_json_object_found"

def normalize_basic(s):
    s = str(s or "").lower().replace("___", " ")
    s = re.sub(r"\[[^\]]+\]", " ", s)
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^a-z0-9/%\-\s]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def canonical_med(line):
    line = normalize_basic(line)
    line = re.sub(r"^\d+\s*[\.\)]\s*", "", line)
    line = re.split(r"\bsig\b|\btake\b|\bdose\b|\bdisp\b|\brefills\b|\bduration\b|\border date\b", line)[0].strip()
    if not line:
        return ""
    for pat in BAD_MED_PATTERNS:
        if re.search(pat, line):
            return ""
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
        if t in MED_STOPWORDS or len(t) <= 1:
            continue
        toks.append(t)
    if not toks:
        return ""

    first_three = " ".join(toks[:3])
    first_two = " ".join(toks[:2])
    if first_three in GENERIC_NORMALIZATION:
        return GENERIC_NORMALIZATION[first_three]
    if first_two in GENERIC_NORMALIZATION:
        return GENERIC_NORMALIZATION[first_two]
    if first_two in BRAND_GENERIC:
        return BRAND_GENERIC[first_two]
    return toks[0]

def split_med_lines(section_text):
    text = section_text or ""
    text = text.replace("\r\n", "\n")
    text = re.sub(r"\n(?=\d+\.\s)", "\n@@ITEM@@", text)
    if re.match(r"^\s*\d+\.\s", text):
        text = "@@ITEM@@" + text
    raw_items = [x.strip() for x in text.split("@@ITEM@@") if x.strip()] if "@@ITEM@@" in text else [x.strip() for x in text.split("\n") if x.strip()]
    meds = set()
    for item in raw_items:
        candidates = [item]
        if "\n" in item and not re.match(r"^\s*\d+\.", item):
            candidates = [x.strip() for x in item.split("\n") if x.strip()]
        for c in candidates:
            name = canonical_med(c)
            if name:
                meds.add(name)
    return meds

def canonical_dx(line):
    line = normalize_basic(line)
    line = re.sub(r"^\d+\s*[\.\)]\s*", "", line)
    line = re.sub(r"^(primary|secondary|principal)\s*[:\-]?\s*", "", line)
    line = re.sub(r"\b(type)\s+(i|ii|1|2)\b", r"type \2", line)
    line = line.replace("niddm", "diabetes mellitus")
    line = line.replace("iddm", "diabetes mellitus")
    line = line.replace("dm", "diabetes mellitus")
    line = line.replace("htn", "hypertension")
    line = line.replace("hld", "hyperlipidemia")
    line = line.replace("cad", "coronary artery disease")
    line = line.replace("copd", "chronic obstructive pulmonary disease")
    line = line.replace("afib", "atrial fibrillation")
    line = line.replace("a fib", "atrial fibrillation")
    line = line.replace("etoh", "alcohol")
    line = line.replace("hcv", "hepatitis c")

    toks = []
    for t in line.split():
        if t in DX_STOPWORDS:
            continue
        if len(t) <= 1:
            continue
        if re.fullmatch(r"[ivx]+", t):
            continue
        toks.append(t)

    if not toks:
        return ""

    # Keep compact phrase because diagnosis concepts are multi-word.
    phrase = " ".join(toks[:6]).strip()

    # Collapse common concepts.
    concept_rules = [
        ("diabetes", "diabetes mellitus"),
        ("hypertension", "hypertension"),
        ("hyperlipidemia", "hyperlipidemia"),
        ("atrial fibrillation", "atrial fibrillation"),
        ("heart failure", "heart failure"),
        ("chronic obstructive pulmonary disease", "chronic obstructive pulmonary disease"),
        ("pneumonia", "pneumonia"),
        ("cirrhosis", "cirrhosis"),
        ("ascites", "ascites"),
        ("hepatic encephalopathy", "hepatic encephalopathy"),
        ("seizure", "seizure"),
        ("dementia", "dementia"),
        ("bipolar", "bipolar disorder"),
        ("depression", "depression"),
        ("anxiety", "anxiety"),
        ("delirium", "delirium"),
        ("renal failure", "renal failure"),
        ("kidney disease", "kidney disease"),
        ("chronic kidney disease", "chronic kidney disease"),
        ("anemia", "anemia"),
        ("sepsis", "sepsis"),
    ]
    for needle, canon in concept_rules:
        if needle in phrase:
            return canon

    return phrase

def split_dx_lines(section_text):
    text = section_text or ""
    text = text.replace("\r\n", "\n")
    lines = []
    for raw in text.split("\n"):
        raw = raw.strip()
        if not raw:
            continue
        # Split semicolon/comma-heavy diagnosis lists conservatively.
        parts = re.split(r";|\s{2,}", raw)
        for p in parts:
            p = p.strip(" -:\t")
            if p:
                lines.append(p)

    dx = set()
    for line in lines:
        name = canonical_dx(line)
        if name:
            dx.add(name)
    return dx

def output_set(parsed, key, kind):
    vals = parsed.get(key, [])
    if isinstance(vals, str):
        vals = [vals]
    if not isinstance(vals, list):
        vals = [str(vals)]

    out = set()
    for v in vals:
        name = canonical_dx(v) if kind == "dx" else canonical_med(v)
        if name:
            out.add(name)
    return out

def compute_longitudinal_sets(sets_by_admission):
    """
    Given list of sets [A1, A2, ...], compute flat longitudinal labels.
    Baseline admission is not counted as newly documented.
    """
    newly = set()
    persistent = set()
    reappearing = set()
    not_redocumented = set()
    dropped = set()

    seen_before = set()
    absent_after_seen = set()

    for i, cur in enumerate(sets_by_admission):
        prev = sets_by_admission[i - 1] if i > 0 else set()

        if i > 0:
            newly |= (cur - seen_before)
            persistent |= (cur & prev)
            not_redocumented |= (prev - cur)
            dropped |= (prev - cur)

            for item in cur:
                if item in absent_after_seen:
                    reappearing.add(item)

        if i > 0:
            absent_after_seen |= (seen_before - cur)

        seen_before |= cur

    return {
        "newly": newly,
        "persistent": persistent,
        "reappearing": reappearing,
        "not_redocumented": not_redocumented,
        "dropped": dropped,
    }

def prf(pred, ref):
    pred, ref = set(pred), set(ref)
    tp, fp, fn = len(pred & ref), len(pred - ref), len(ref - pred)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}

def main():
    files = sorted(RESULTS_ROOT.glob("**/task_c_pilot_outputs_n100.jsonl"))
    if not files:
        raise FileNotFoundError("No task_c_pilot_outputs_n100.jsonl found.")
    path = files[-1]
    rows = read_jsonl(path)

    parsed_ok = 0
    schema_ok = 0
    failed = []
    per_row = []
    aggregate = defaultdict(list)
    count_stats = Counter()

    for idx, row in enumerate(rows):
        parsed, err = extract_json_object(row.get("model_output", ""))
        if parsed is None:
            failed.append({"idx": idx, "subject_id": row.get("subject_id"), "error": err})
            continue

        parsed_ok += 1
        if all(k in parsed for k in EXPECTED_KEYS):
            schema_ok += 1

        ref = row.get("reference", {})
        admissions = []
        for key in sorted(ref.keys(), key=lambda x: int(re.findall(r"\d+", x)[0]) if re.findall(r"\d+", x) else 999):
            admissions.append(ref[key])

        dx_by_adm = [split_dx_lines(a.get("discharge_diagnosis", "")) for a in admissions]
        med_by_adm = [split_med_lines(a.get("discharge_medications", "")) for a in admissions]

        dx_ref = compute_longitudinal_sets(dx_by_adm)
        med_ref = compute_longitudinal_sets(med_by_adm)

        pred_sets = {
            "newly_documented_diagnoses": output_set(parsed, "newly_documented_diagnoses", "dx"),
            "persistent_diagnoses": output_set(parsed, "persistent_diagnoses", "dx"),
            "reappearing_diagnoses": output_set(parsed, "reappearing_diagnoses", "dx"),
            "not_redocumented_diagnoses": output_set(parsed, "not_redocumented_diagnoses", "dx"),
            "newly_documented_medications": output_set(parsed, "newly_documented_medications", "med"),
            "persistent_medications": output_set(parsed, "persistent_medications", "med"),
            "dropped_medications": output_set(parsed, "dropped_medications", "med"),
        }

        ref_sets = {
            "newly_documented_diagnoses": dx_ref["newly"],
            "persistent_diagnoses": dx_ref["persistent"],
            "reappearing_diagnoses": dx_ref["reappearing"],
            "not_redocumented_diagnoses": dx_ref["not_redocumented"],
            "newly_documented_medications": med_ref["newly"],
            "persistent_medications": med_ref["persistent"],
            "dropped_medications": med_ref["dropped"],
        }

        scores = {}
        for k in ref_sets:
            scores[k] = prf(pred_sets[k], ref_sets[k])
            for metric in ["precision", "recall", "f1"]:
                aggregate[f"{k}_{metric}"].append(scores[k][metric])
            count_stats[f"ref_{k}_total"] += len(ref_sets[k])
            count_stats[f"pred_{k}_total"] += len(pred_sets[k])

        count_stats["rows"] += 1

        per_row.append({
            "idx": idx,
            "subject_id": row.get("subject_id"),
            "num_admissions_in_context": row.get("num_admissions_in_context"),
            "reference_sets": {k: sorted(v) for k, v in ref_sets.items()},
            "prediction_sets": {k: sorted(v) for k, v in pred_sets.items()},
            "scores": scores,
        })

    summary = {
        "input_file": str(path),
        "rows_total": len(rows),
        "rows_parsed": parsed_ok,
        "parse_rate": parsed_ok / len(rows) if rows else 0,
        "schema_ok": schema_ok,
        "schema_rate": schema_ok / len(rows) if rows else 0,
        "method": "first-pass auditable lexical set matching for longitudinal diagnoses and medications; baseline admission excluded from newly documented labels",
        "aggregate_mean_scores": {k: sum(v)/len(v) if v else 0.0 for k, v in sorted(aggregate.items())},
        "count_stats": dict(count_stats),
        "failed": failed[:10],
        "example_rows": per_row[:3],
    }

    out_json = OUT_DIR / "task_c_n100_reference_f1_summary.json"
    out_txt = OUT_DIR / "task_c_n100_reference_f1_summary.txt"
    out_rows = OUT_DIR / "task_c_n100_reference_f1_per_row.jsonl"

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with open(out_rows, "w", encoding="utf-8") as f:
        for r in per_row:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("ClinTrust Task C n=100 Reference F1 Summary\n")
        f.write("=" * 90 + "\n\n")
        f.write(f"Input file: {summary['input_file']}\n")
        f.write(f"Rows total: {summary['rows_total']}\n")
        f.write(f"Rows parsed: {summary['rows_parsed']} = {summary['parse_rate']:.3f}\n")
        f.write(f"Schema ok: {summary['schema_ok']} = {summary['schema_rate']:.3f}\n")
        f.write(f"Method: {summary['method']}\n\n")

        f.write("Aggregate mean scores:\n")
        for k, v in summary["aggregate_mean_scores"].items():
            f.write(f"  {k}: {v:.3f}\n")

        f.write("\nCount stats:\n")
        for k, v in sorted(summary["count_stats"].items()):
            f.write(f"  {k}: {v}\n")

        f.write("\nExample first row:\n")
        if per_row:
            f.write(json.dumps(per_row[0], indent=2, ensure_ascii=False)[:5000])
            f.write("\n")

    print(open(out_txt, "r", encoding="utf-8").read())
    print(f"[DONE] JSON summary: {out_json}")
    print(f"[DONE] Per-row scores: {out_rows}")

if __name__ == "__main__":
    main()
