#!/usr/bin/env python3
import argparse, json, os, re
from pathlib import Path
from collections import Counter, defaultdict

EXPECTED_KEYS = ["continued", "started", "stopped", "dose_changed", "uncertain"]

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

STOPWORDS = {
    "tablet","tablets","capsule","capsules","solution","suspension","injection","syringe","packet",
    "patch","cream","ointment","lotion","drops","drop","sig","one","two","three","four","five",
    "six","seven","eight","nine","ten","po","iv","sc","subcutaneous","oral","daily","day","days",
    "qday","bid","tid","qid","qhs","qam","qpm","q6h","q8h","q12h","q24h","q4h","q2h","prn",
    "refills","disp","as","needed","for","the","and","or","with","without","take","use","by",
    "mouth","mg","mcg","ml","unit","units","dose","doses","route","times","delayed","release",
    "extended","sustained","hr","hrs","ec","e","c","actuation","nebulization","inhalation",
    "topical","apply","appl","recon","soln","tab","tabs","cap","caps","inh","nas","both","eyes",
}

BAD_LINE_PATTERNS = [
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

def strip_dose_and_instruction(line):
    line = normalize_basic(line)
    line = re.sub(r"^\d+\s*[\.\)]\s*", "", line)
    line = re.split(r"\bsig\b|\btake\b|\bdose\b|\bdisp\b|\brefills\b|\bduration\b|\border date\b", line)[0]
    return line.strip()

def canonical_drug_name(line):
    line = strip_dose_and_instruction(line)
    if not line: return ""
    for pat in BAD_LINE_PATTERNS:
        if re.search(pat, line): return ""
    for brand, generic in sorted(BRAND_GENERIC.items(), key=lambda x: len(x[0]), reverse=True):
        if re.search(r"\b" + re.escape(brand) + r"\b", line): return generic
    for variant, canonical in sorted(GENERIC_NORMALIZATION.items(), key=lambda x: len(x[0]), reverse=True):
        if re.search(r"\b" + re.escape(variant) + r"\b", line): return canonical
    toks = []
    for t in line.split():
        if re.fullmatch(r"\d+(\.\d+)?", t): continue
        if re.fullmatch(r"\d+(\.\d+)?(mg|mcg|ml|unit|units|g|%)", t): continue
        if t in STOPWORDS or len(t) <= 1: continue
        toks.append(t)
    if not toks: return ""
    first_two = " ".join(toks[:2])
    first_three = " ".join(toks[:3])
    if first_three in GENERIC_NORMALIZATION: return GENERIC_NORMALIZATION[first_three]
    if first_two in GENERIC_NORMALIZATION: return GENERIC_NORMALIZATION[first_two]
    if first_two in BRAND_GENERIC: return BRAND_GENERIC[first_two]
    return toks[0]

def split_med_lines(section_text):
    text = section_text or ""
    text = text.replace("\r\n", "\n")
    text = re.sub(r"\n(?=\d+\.\s)", "\n@@ITEM@@", text)
    if re.match(r"^\s*\d+\.\s", text): text = "@@ITEM@@" + text
    raw_items = [x.strip() for x in text.split("@@ITEM@@") if x.strip()] if "@@ITEM@@" in text else [x.strip() for x in text.split("\n") if x.strip()]
    meds = set()
    for item in raw_items:
        candidates = [item]
        if "\n" in item and not re.match(r"^\s*\d+\.", item):
            candidates = [x.strip() for x in item.split("\n") if x.strip()]
        for c in candidates:
            name = canonical_drug_name(c)
            if name: meds.add(name)
    return meds

def output_category_set(parsed_output, key):
    vals = parsed_output.get(key, [])
    if isinstance(vals, str): vals = [vals]
    if not isinstance(vals, list): vals = [str(vals)]
    meds = set()
    for v in vals:
        name = canonical_drug_name(v)
        if name: meds.add(name)
    return meds

def prf(pred, ref):
    pred, ref = set(pred), set(ref)
    tp, fp, fn = len(pred & ref), len(pred - ref), len(ref - pred)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2*p*r/(p+r) if p+r else 0.0
    return p, r, f1, tp, fp, fn

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    rows = read_jsonl(args.file)
    parsed_rows = []
    failed = []
    parse_errors = Counter()
    schema_ok = 0
    aggregate = defaultdict(list)

    for idx, row in enumerate(rows):
        parsed, err = extract_json_object(row.get("model_output", ""))
        if parsed is None:
            parse_errors[err or "parse_error"] += 1
            failed.append({"idx": idx, "note_id": row.get("note_id"), "error": err, "preview": row.get("model_output", "")[:900]})
            continue

        missing = [k for k in EXPECTED_KEYS if k not in parsed]
        if not missing: schema_ok += 1

        ref = row["reference"]
        admit = split_med_lines(ref.get("medications_on_admission", ""))
        discharge = split_med_lines(ref.get("discharge_medications", ""))

        ref_sets = {
            "continued": admit & discharge,
            "started": discharge - admit,
            "stopped": admit - discharge,
        }
        pred_sets = {
            "continued": output_category_set(parsed, "continued"),
            "started": output_category_set(parsed, "started"),
            "stopped": output_category_set(parsed, "stopped"),
        }

        scores = {}
        for k in ["continued", "started", "stopped"]:
            p, r, f1, tp, fp, fn = prf(pred_sets[k], ref_sets[k])
            scores[k] = {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
            aggregate[f"{k}_precision"].append(p)
            aggregate[f"{k}_recall"].append(r)
            aggregate[f"{k}_f1"].append(f1)

        parsed_rows.append({
            "idx": idx,
            "note_id": row.get("note_id"),
            "subject_id": row.get("subject_id"),
            "hadm_id": row.get("hadm_id"),
            "parsed_output": parsed,
            "reference": row.get("reference"),
            "prediction_sets": {k: sorted(v) for k, v in pred_sets.items()},
            "reference_sets": {k: sorted(v) for k, v in ref_sets.items()},
            "scores": scores,
        })

    out_dir = Path(os.path.expanduser("~/clintrust_mimic/results/phase3_inference")) / f"{args.tag}_task_b_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    parsed_path = out_dir / "task_b_parsed_outputs.jsonl"
    with open(parsed_path, "w", encoding="utf-8") as f:
        for r in parsed_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    avg = {k: (sum(v)/len(v) if v else 0.0) for k, v in sorted(aggregate.items())}
    summary = {
        "input_file": args.file,
        "tag": args.tag,
        "total_rows": len(rows),
        "json_parse_ok": len(parsed_rows),
        "json_parse_rate": len(parsed_rows)/len(rows) if rows else 0,
        "schema_ok": schema_ok,
        "schema_ok_rate": schema_ok/len(rows) if rows else 0,
        "parse_errors": dict(parse_errors),
        "aggregate_mean_scores": avg,
        "failed_count": len(failed),
        "failed_examples": failed[:5],
        "parsed_output_file": str(parsed_path),
    }

    with open(out_dir / "task_b_eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    txt = out_dir / "task_b_eval_summary.txt"
    with open(txt, "w", encoding="utf-8") as f:
        f.write(f"ClinTrust Task B Evaluation Summary: {args.tag}\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Input file: {args.file}\n")
        f.write(f"Total rows: {summary['total_rows']}\n")
        f.write(f"JSON parse ok: {summary['json_parse_ok']} / {summary['total_rows']} = {summary['json_parse_rate']:.3f}\n")
        f.write(f"Schema ok: {summary['schema_ok']} / {summary['total_rows']} = {summary['schema_ok_rate']:.3f}\n")
        f.write(f"Parse errors: {summary['parse_errors']}\n")
        f.write("\nAggregate mean scores:\n")
        for k, v in avg.items():
            f.write(f"  {k}: {v:.3f}\n")
        f.write(f"\nParsed output file: {parsed_path}\n")
        if failed:
            f.write("\nFailed examples:\n")
            for ex in failed[:5]:
                f.write(f"  idx={ex['idx']} note_id={ex['note_id']} error={ex['error']}\n")
                f.write(f"  preview={ex['preview'][:600]}\n\n")

    print(open(txt, "r", encoding="utf-8").read())

if __name__ == "__main__":
    main()
