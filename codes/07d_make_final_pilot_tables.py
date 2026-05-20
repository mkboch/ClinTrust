#!/usr/bin/env python3
import json
import os
from pathlib import Path

ROOT = Path(os.path.expanduser("~/clintrust_mimic"))
OUT_DIR = ROOT / "results/phase3_inference/final_clean_tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

task_b_path = OUT_DIR / "task_b_bootstrap_ci_summary.json"
task_c_path = OUT_DIR / "task_c_bootstrap_ci_summary.json"

task_b = json.loads(task_b_path.read_text())
task_c = json.loads(task_c_path.read_text())

def fmt_ci(mean, lo, hi):
    return f"{mean:.3f} [{lo:.3f}, {hi:.3f}]"

def get_ci(row, key):
    return fmt_ci(row[f"{key}_mean"], row[f"{key}_ci_low"], row[f"{key}_ci_high"])

def c_ci(section, key):
    ci = section[key]
    return fmt_ci(ci["mean"], ci["ci_low"], ci["ci_high"])

# Build markdown
md = []
md.append("# ClinTrust Clean Pilot Results\n")
md.append("These are internal pilot results with bootstrap 95% confidence intervals over per-note/per-patient scores.\n")

md.append("## Task B: Medication Reconciliation\n")
md.append("| Model / Prompt | N | JSON valid | Continued F1 | Started F1 | Stopped F1 |")
md.append("|---|---:|---:|---:|---:|---:|")
name_map = {
    "qwen2.5_32b_standard": "Qwen2.5-32B, standard JSON",
    "qwen3_32b_default": "Qwen3-32B, default",
    "qwen3_32b_no_think": "Qwen3-32B, no-think JSON-only",
}
for r in task_b:
    tag = r["tag"]
    md.append(
        f"| {name_map.get(tag, tag)} | {r['total_rows']} | {r['json_parse_rate']:.3f} | "
        f"{get_ci(r, 'continued_f1')} | {get_ci(r, 'started_f1')} | {get_ci(r, 'stopped_f1')} |"
    )

md.append("\n## Task C: Longitudinal Tracking, Qwen2.5-32B\n")
md.append("For sparse categories, the non-empty-reference confidence intervals are used.\n")
md.append("| Category | F1 with 95% CI | Precision with 95% CI | Recall with 95% CI | N |")
md.append("|---|---:|---:|---:|---:|")

c_nonempty = task_c["nonempty_reference_only"]
fields = [
    ("newly_documented_medications", "Newly documented medications"),
    ("newly_documented_diagnoses", "Newly documented diagnoses"),
    ("persistent_medications", "Persistent medications"),
    ("dropped_medications", "Dropped medications"),
    ("not_redocumented_diagnoses", "Not-redocumented diagnoses"),
    ("persistent_diagnoses", "Persistent diagnoses"),
    ("reappearing_diagnoses", "Reappearing diagnoses"),
]
for key, label in fields:
    f1 = c_ci(c_nonempty, f"{key}_f1")
    p = c_ci(c_nonempty, f"{key}_precision")
    r = c_ci(c_nonempty, f"{key}_recall")
    n = c_nonempty[f"{key}_f1"]["n"]
    md.append(f"| {label} | {f1} | {p} | {r} | {n} |")

md.append("\n## Conservative Internal Interpretation\n")
md.append("- Task B is the strongest main task. Stopped-medication detection remains consistently weaker than continued or started medication detection.")
md.append("- Output verifiability is prompt-sensitive. Qwen3-32B default produced only 80.3% parseable JSON, while no-think JSON-only prompting restored parseability to 99.7%.")
md.append("- Task C is viable as a secondary longitudinal task, especially for newly documented medications/diagnoses and persistent medications.")
md.append("- Task C diagnosis persistence and reappearance remain weak and should be reported carefully or refined further.")

out_md = OUT_DIR / "final_clean_pilot_tables.md"
out_txt = OUT_DIR / "final_clean_pilot_tables.txt"
out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
out_txt.write_text("\n".join(md) + "\n", encoding="utf-8")

print(out_txt.read_text(encoding="utf-8"))
print(f"[DONE] Wrote: {out_md}")
print(f"[DONE] Wrote: {out_txt}")
