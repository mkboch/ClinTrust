#!/usr/bin/env python3
import json
import os
import random
from pathlib import Path
from collections import defaultdict

ROOT = Path(os.path.expanduser("~/clintrust_mimic"))
OUT_DIR = ROOT / "results/phase3_inference/final_clean_tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

INPUTS = {
    "qwen2.5_32b_standard": ROOT / "results/phase3_inference/task_b_n300_eval/task_b_n300_reference_f1_improved_per_row.jsonl",
    "qwen3_32b_default": ROOT / "results/phase3_inference/qwen3_32b_transformers_task_b_eval/task_b_parsed_outputs.jsonl",
    "qwen3_32b_no_think": ROOT / "results/phase3_inference/qwen3_32b_no_think_task_b_eval/task_b_parsed_outputs.jsonl",
}

SUMMARY_JSON = {
    "qwen2.5_32b_standard": ROOT / "results/phase3_inference/task_b_n300_eval/task_b_n300_eval_summary.json",
    "qwen3_32b_default": ROOT / "results/phase3_inference/qwen3_32b_transformers_task_b_eval/task_b_eval_summary.json",
    "qwen3_32b_no_think": ROOT / "results/phase3_inference/qwen3_32b_no_think_task_b_eval/task_b_eval_summary.json",
}

# For Qwen2.5, per-row file already has scores.
# For Qwen3 files, scores are inside task_b_parsed_outputs.jsonl from our general evaluator.
# If scores are missing, this script warns and skips.

TASKS = ["continued", "started", "stopped"]
METRICS = ["precision", "recall", "f1"]

def read_jsonl(path):
    if not path.exists():
        print(f"[WARN] Missing file: {path}")
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def load_summary(path):
    if not path.exists():
        return {}
    return json.loads(path.read_text())

def percentile(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    idx = (len(xs) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(xs) - 1)
    frac = idx - lo
    return xs[lo] * (1 - frac) + xs[hi] * frac

def bootstrap_mean_ci(values, n_boot=2000, seed=42):
    values = [v for v in values if v is not None]
    if not values:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    rng = random.Random(seed)
    means = []
    n = len(values)
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    return {
        "mean": sum(values) / n,
        "ci_low": percentile(means, 0.025),
        "ci_high": percentile(means, 0.975),
        "n": n,
    }

def extract_scores(rows):
    out = defaultdict(list)
    missing_score_rows = 0

    for r in rows:
        scores = r.get("scores")
        if not isinstance(scores, dict):
            missing_score_rows += 1
            continue
        for task in TASKS:
            if task not in scores:
                continue
            for metric in METRICS:
                val = scores[task].get(metric)
                if isinstance(val, (int, float)):
                    out[f"{task}_{metric}"].append(float(val))

    return out, missing_score_rows

def main():
    clean_rows = []

    for tag, path in INPUTS.items():
        rows = read_jsonl(path)
        summary = load_summary(SUMMARY_JSON.get(tag, Path("missing")))

        score_dict, missing_score_rows = extract_scores(rows)

        model_row = {
            "tag": tag,
            "parsed_rows_with_scores": len(rows) - missing_score_rows,
            "missing_score_rows": missing_score_rows,
            "total_rows": summary.get("total_rows"),
            "json_parse_rate": summary.get("json_parse_rate"),
            "schema_rate": summary.get("schema_ok_rate"),
        }

        for key, vals in score_dict.items():
            ci = bootstrap_mean_ci(vals)
            model_row[f"{key}_mean"] = ci["mean"]
            model_row[f"{key}_ci_low"] = ci["ci_low"]
            model_row[f"{key}_ci_high"] = ci["ci_high"]
            model_row[f"{key}_n"] = ci["n"]

        clean_rows.append(model_row)

    out_json = OUT_DIR / "task_b_bootstrap_ci_summary.json"
    out_txt = OUT_DIR / "task_b_bootstrap_ci_summary.txt"
    out_csv = OUT_DIR / "task_b_bootstrap_ci_summary.csv"

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(clean_rows, f, indent=2, ensure_ascii=False)

    # CSV
    all_keys = []
    for r in clean_rows:
        for k in r:
            if k not in all_keys:
                all_keys.append(k)

    with open(out_csv, "w", encoding="utf-8") as f:
        f.write(",".join(all_keys) + "\n")
        for r in clean_rows:
            vals = []
            for k in all_keys:
                v = r.get(k, "")
                if isinstance(v, float):
                    vals.append(f"{v:.6f}")
                else:
                    vals.append(str(v))
            f.write(",".join(vals) + "\n")

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("ClinTrust Task B Bootstrap Confidence Intervals\n")
        f.write("=" * 100 + "\n\n")
        f.write("Note: bootstrap CIs are over per-note scores. These are still pilot results.\n\n")

        for r in clean_rows:
            f.write(f"Model/prompt: {r['tag']}\n")
            f.write("-" * 100 + "\n")
            f.write(f"Total rows: {r.get('total_rows')}\n")
            f.write(f"JSON parse rate: {r.get('json_parse_rate')}\n")
            f.write(f"Schema rate: {r.get('schema_rate')}\n")
            f.write(f"Parsed rows with scores: {r.get('parsed_rows_with_scores')}\n\n")

            for task in TASKS:
                f.write(f"{task.upper()}:\n")
                for metric in METRICS:
                    mean = r.get(f"{task}_{metric}_mean")
                    lo = r.get(f"{task}_{metric}_ci_low")
                    hi = r.get(f"{task}_{metric}_ci_high")
                    n = r.get(f"{task}_{metric}_n")
                    if mean is None:
                        f.write(f"  {metric}: missing\n")
                    else:
                        f.write(f"  {metric}: {mean:.3f} [{lo:.3f}, {hi:.3f}], n={n}\n")
                f.write("\n")
            f.write("\n")

    print(out_txt.read_text(encoding="utf-8"))
    print(f"[DONE] JSON: {out_json}")
    print(f"[DONE] CSV:  {out_csv}")
    print(f"[DONE] TXT:  {out_txt}")

if __name__ == "__main__":
    main()
