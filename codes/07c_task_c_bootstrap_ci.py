#!/usr/bin/env python3
import json
import os
import random
from pathlib import Path
from collections import defaultdict

ROOT = Path(os.path.expanduser("~/clintrust_mimic"))
IN_PATH = ROOT / "results/phase3_inference/task_c_n100_eval/task_c_n100_reference_f1_cleaned_per_row.jsonl"
SUMMARY_PATH = ROOT / "results/phase3_inference/task_c_n100_eval/task_c_n100_reference_f1_cleaned_summary.json"
OUT_DIR = ROOT / "results/phase3_inference/final_clean_tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FIELDS = [
    "newly_documented_diagnoses",
    "persistent_diagnoses",
    "reappearing_diagnoses",
    "not_redocumented_diagnoses",
    "newly_documented_medications",
    "persistent_medications",
    "dropped_medications",
]

METRICS = ["precision", "recall", "f1"]

def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def percentile(xs, q):
    xs = sorted(xs)
    idx = (len(xs) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(xs) - 1)
    frac = idx - lo
    return xs[lo] * (1 - frac) + xs[hi] * frac

def bootstrap_mean_ci(values, n_boot=2000, seed=42):
    values = [v for v in values if isinstance(v, (int, float))]
    if not values:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    return {
        "mean": sum(values) / n,
        "ci_low": percentile(means, 0.025),
        "ci_high": percentile(means, 0.975),
        "n": n,
    }

def main():
    rows = read_jsonl(IN_PATH)
    summary = json.loads(SUMMARY_PATH.read_text())

    all_scores = defaultdict(list)
    nonempty_scores = defaultdict(list)

    for r in rows:
        scores = r.get("scores", {})
        for field in FIELDS:
            if field not in scores:
                continue
            empty_ref = scores[field].get("empty_ref", False)
            for metric in METRICS:
                val = scores[field].get(metric)
                if isinstance(val, (int, float)):
                    all_scores[f"{field}_{metric}"].append(float(val))
                    if not empty_ref:
                        nonempty_scores[f"{field}_{metric}"].append(float(val))

    result = {
        "source_per_row": str(IN_PATH),
        "source_summary": str(SUMMARY_PATH),
        "rows": len(rows),
        "parse_rate": summary.get("parse_rate"),
        "schema_rate": summary.get("schema_rate"),
        "all_rows": {},
        "nonempty_reference_only": {},
    }

    for key, vals in sorted(all_scores.items()):
        result["all_rows"][key] = bootstrap_mean_ci(vals)

    for key, vals in sorted(nonempty_scores.items()):
        result["nonempty_reference_only"][key] = bootstrap_mean_ci(vals)

    out_json = OUT_DIR / "task_c_bootstrap_ci_summary.json"
    out_txt = OUT_DIR / "task_c_bootstrap_ci_summary.txt"

    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("ClinTrust Task C Bootstrap Confidence Intervals\n")
        f.write("=" * 100 + "\n\n")
        f.write("Note: use non-empty reference rows for sparse categories such as reappearing diagnoses.\n\n")
        f.write(f"Rows: {result['rows']}\n")
        f.write(f"JSON parse rate: {result['parse_rate']}\n")
        f.write(f"Schema rate: {result['schema_rate']}\n\n")

        f.write("All rows:\n")
        f.write("-" * 100 + "\n")
        for field in FIELDS:
            f.write(f"{field.upper()}:\n")
            for metric in METRICS:
                key = f"{field}_{metric}"
                ci = result["all_rows"].get(key)
                if not ci or ci["mean"] is None:
                    f.write(f"  {metric}: missing\n")
                else:
                    f.write(f"  {metric}: {ci['mean']:.3f} [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}], n={ci['n']}\n")
            f.write("\n")

        f.write("\nNon-empty reference rows only:\n")
        f.write("-" * 100 + "\n")
        for field in FIELDS:
            f.write(f"{field.upper()}:\n")
            for metric in METRICS:
                key = f"{field}_{metric}"
                ci = result["nonempty_reference_only"].get(key)
                if not ci or ci["mean"] is None:
                    f.write(f"  {metric}: missing\n")
                else:
                    f.write(f"  {metric}: {ci['mean']:.3f} [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}], n={ci['n']}\n")
            f.write("\n")

    print(out_txt.read_text(encoding="utf-8"))
    print(f"[DONE] JSON: {out_json}")
    print(f"[DONE] TXT:  {out_txt}")

if __name__ == "__main__":
    main()
