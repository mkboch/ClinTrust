#!/usr/bin/env python3
import json
from pathlib import Path
import os

ROOT = Path(os.path.expanduser("~/clintrust_mimic"))
OUT = ROOT / "results/phase3_inference/pilot_comparison_summary"
OUT.mkdir(parents=True, exist_ok=True)

rows = []

def load_json(path):
    path = Path(path)
    if not path.exists():
        print(f"[WARN] missing: {path}")
        return None
    return json.loads(path.read_text())

# Qwen2.5-32B Task B
q25_struct = load_json(ROOT / "results/phase3_inference/task_b_n300_eval/task_b_n300_eval_summary.json")
q25_f1 = load_json(ROOT / "results/phase3_inference/task_b_n300_eval/task_b_n300_reference_f1_improved_summary.json")
if q25_struct and q25_f1:
    rows.append({
        "model": "Qwen2.5-32B-Instruct",
        "prompt": "standard JSON",
        "task": "Task B medication reconciliation",
        "n": q25_struct["total_rows"],
        "json_parse_rate": q25_struct["json_parse_rate"],
        "schema_rate": q25_struct["schema_ok_rate"],
        "continued_f1": q25_f1["aggregate_mean_scores"]["continued_f1"],
        "started_f1": q25_f1["aggregate_mean_scores"]["started_f1"],
        "stopped_f1": q25_f1["aggregate_mean_scores"]["stopped_f1"],
    })

# Qwen3-32B default Task B
q3_default = load_json(ROOT / "results/phase3_inference/qwen3_32b_transformers_task_b_eval/task_b_eval_summary.json")
if q3_default:
    rows.append({
        "model": "Qwen3-32B",
        "prompt": "default",
        "task": "Task B medication reconciliation",
        "n": q3_default["total_rows"],
        "json_parse_rate": q3_default["json_parse_rate"],
        "schema_rate": q3_default["schema_ok_rate"],
        "continued_f1": q3_default["aggregate_mean_scores"]["continued_f1"],
        "started_f1": q3_default["aggregate_mean_scores"]["started_f1"],
        "stopped_f1": q3_default["aggregate_mean_scores"]["stopped_f1"],
    })

# Qwen3-32B no-think Task B
q3_nothink = load_json(ROOT / "results/phase3_inference/qwen3_32b_no_think_task_b_eval/task_b_eval_summary.json")
if q3_nothink:
    rows.append({
        "model": "Qwen3-32B",
        "prompt": "no-think JSON-only",
        "task": "Task B medication reconciliation",
        "n": q3_nothink["total_rows"],
        "json_parse_rate": q3_nothink["json_parse_rate"],
        "schema_rate": q3_nothink["schema_ok_rate"],
        "continued_f1": q3_nothink["aggregate_mean_scores"]["continued_f1"],
        "started_f1": q3_nothink["aggregate_mean_scores"]["started_f1"],
        "stopped_f1": q3_nothink["aggregate_mean_scores"]["stopped_f1"],
    })

# Qwen2.5-32B Task C structure
q25_taskc = load_json(ROOT / "results/phase3_inference/task_c_n100_eval/task_c_n100_eval_summary.json")
task_c_row = None
if q25_taskc:
    task_c_row = {
        "model": "Qwen2.5-32B-Instruct",
        "task": "Task C longitudinal tracking",
        "n": q25_taskc["total_rows"],
        "json_parse_rate": q25_taskc["json_parse_rate"],
        "schema_rate": q25_taskc["schema_ok_rate"],
    }

# Save JSON
summary = {
    "task_b_rows": rows,
    "task_c_structure_row": task_c_row,
    "interpretation": [
        "Task B is technically stable with strong JSON/schema validity when prompting is controlled.",
        "Qwen3-32B default emits hidden reasoning/thinking in many cases, reducing machine-verifiable JSON compliance.",
        "No-think prompting restores Qwen3-32B JSON/schema validity from 80.3% to 99.7%.",
        "Across models, stopped medication detection remains weaker than continued or started medication detection.",
        "Task C is structurally stable for Qwen2.5-32B, but still needs content-level automatic scoring."
    ]
}

(OUT / "pilot_comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

# Save text table
txt = OUT / "pilot_comparison_summary.txt"
with open(txt, "w", encoding="utf-8") as f:
    f.write("ClinTrust Pilot Comparison Summary\n")
    f.write("=" * 90 + "\n\n")

    f.write("Task B: Medication Reconciliation\n")
    f.write("-" * 90 + "\n")
    f.write(f"{'Model':<26} {'Prompt':<20} {'N':>5} {'JSON':>8} {'Schema':>8} {'Cont F1':>8} {'Start F1':>8} {'Stop F1':>8}\n")
    f.write("-" * 90 + "\n")
    for r in rows:
        f.write(
            f"{r['model']:<26} {r['prompt']:<20} {r['n']:>5} "
            f"{r['json_parse_rate']:>8.3f} {r['schema_rate']:>8.3f} "
            f"{r['continued_f1']:>8.3f} {r['started_f1']:>8.3f} {r['stopped_f1']:>8.3f}\n"
        )

    f.write("\nTask C: Longitudinal Tracking, Structure Only\n")
    f.write("-" * 90 + "\n")
    if task_c_row:
        f.write(f"Model: {task_c_row['model']}\n")
        f.write(f"N: {task_c_row['n']}\n")
        f.write(f"JSON parse rate: {task_c_row['json_parse_rate']:.3f}\n")
        f.write(f"Schema rate: {task_c_row['schema_rate']:.3f}\n")
    else:
        f.write("Task C summary missing.\n")

    f.write("\nEarly Pilot Interpretation\n")
    f.write("-" * 90 + "\n")
    for item in summary["interpretation"]:
        f.write(f"- {item}\n")

print(txt.read_text(encoding="utf-8"))
print(f"\n[DONE] Wrote: {txt}")
print(f"[DONE] Wrote: {OUT / 'pilot_comparison_summary.json'}")
