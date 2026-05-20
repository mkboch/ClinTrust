#!/usr/bin/env python3
import json
from pathlib import Path
from datetime import datetime

ROOT = Path.home() / "clintrust_mimic"
OUT_DIR = ROOT / "results/final_status_report"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def read_text(path):
    path = Path(path)
    return path.read_text(encoding="utf-8") if path.exists() else ""

def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

files = {
    "phase1_summary": ROOT / "results/phase1_discharge_inspection/phase1_summary.txt",
    "task_b_n1000_dataset": ROOT / "data/processed/task_b_n1000/task_b_n1000_summary.txt",
    "task_b_n1000_table": ROOT / "results/phase4_n1000/final_tables/task_b_n1000_clean_final_table.txt",
    "task_c_ci": ROOT / "results/phase3_inference/final_clean_tables/task_c_bootstrap_ci_summary.txt",
}

qwen25_eval = read_json(ROOT / "results/phase4_n1000/qwen25_32b_vllm_chat_n1000_eval/task_b_eval_summary.json")
qwen3_eval = read_json(ROOT / "results/phase4_n1000/qwen3_32b_no_think_n1000_eval/task_b_eval_summary.json")
task_c_eval = read_json(ROOT / "results/phase3_inference/final_clean_tables/task_c_bootstrap_ci_summary.json")

manifest = {
    "project": "ClinTrust / ClinReason",
    "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "data_source": {
        "main_file": str(ROOT / "data/raw/discharge.csv"),
        "used_files": ["discharge.csv"],
        "not_used": ["discharge_detail.csv", "radiology.csv", "radiology_detail.csv"],
    },
    "tasks": {
        "task_a": {
            "name": "Brief Hospital Course to discharge endpoints",
            "status": "pilot built, not paper-ready",
            "reason": "Evaluation weaker and less reliable than Task B."
        },
        "task_b": {
            "name": "Medication reconciliation",
            "status": "main paper-ready task",
            "candidate_pool_clean": 306076,
            "n1000_completed": True,
            "models_completed_n1000": [
                "Qwen2.5-32B-Instruct, chat JSON-only",
                "Qwen3-32B, no-think JSON-only"
            ],
        },
        "task_c": {
            "name": "Longitudinal diagnosis and medication tracking",
            "status": "secondary task, n=100 completed for Qwen2.5-32B",
            "caution": "Diagnosis persistence and reappearing diagnoses are weak and should be reported carefully."
        },
    },
    "models_completed": {
        "task_b_n300": [
            "Qwen2.5-32B-Instruct, standard JSON",
            "Qwen3-32B, default",
            "Qwen3-32B, no-think JSON-only"
        ],
        "task_b_n1000": [
            "Qwen2.5-32B-Instruct, chat JSON-only",
            "Qwen3-32B, no-think JSON-only"
        ],
        "task_c_n100": [
            "Qwen2.5-32B-Instruct"
        ],
    },
    "important_outputs": {
        "task_b_n1000_table": str(files["task_b_n1000_table"]),
        "qwen25_task_b_n1000_eval": str(ROOT / "results/phase4_n1000/qwen25_32b_vllm_chat_n1000_eval/task_b_eval_summary.json"),
        "qwen3_task_b_n1000_eval": str(ROOT / "results/phase4_n1000/qwen3_32b_no_think_n1000_eval/task_b_eval_summary.json"),
        "task_c_bootstrap_ci": str(files["task_c_ci"]),
    },
    "limitations": [
        "Medication scoring uses an auditable lexical normalizer, not RxNorm.",
        "Task A is not ready for final claims.",
        "Task C is promising but should remain secondary unless further cleaned and scaled.",
        "Only two models are completed at n=1000 for Task B.",
        "MIMIC-IV is single-institution and de-identified."
    ],
    "next_recommended_steps": [
        "Add a third model for Task B if GPU/storage allows.",
        "Add stronger medication normalization, ideally RxNorm or a transparent synonym dictionary.",
        "Generate final figures for Task B: grouped bar chart with CIs and failure-mode plot.",
        "Write paper around Task B as the main result and Task C as secondary analysis."
    ],
}

# Add compact metrics if available.
def extract_task_b_metrics(summary):
    if not summary:
        return None
    ci = summary.get("aggregate_bootstrap_ci", {})
    return {
        "total_rows": summary.get("total_rows"),
        "json_parse_rate": summary.get("json_parse_rate"),
        "schema_ok_rate": summary.get("schema_ok_rate"),
        "continued_f1": ci.get("continued_f1"),
        "started_f1": ci.get("started_f1"),
        "stopped_f1": ci.get("stopped_f1"),
    }

manifest["clean_metrics"] = {
    "qwen2.5_32b_task_b_n1000": extract_task_b_metrics(qwen25_eval),
    "qwen3_32b_task_b_n1000": extract_task_b_metrics(qwen3_eval),
}

manifest_path = OUT_DIR / "clintrust_reproducibility_manifest.json"
manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

report = []
report.append("# ClinTrust Final Current Status Report\n")
report.append(f"Generated: {manifest['created_at']}\n")
report.append("## Where We Are\n")
report.append("- Main data file: `discharge.csv` from MIMIC-IV-Note.")
report.append("- Main paper-ready task: Task B, medication reconciliation.")
report.append("- Secondary task: Task C, longitudinal tracking.")
report.append("- Task A exists as a pilot but should not be used for strong claims yet.\n")

report.append("## Completed Tasks and Models\n")
report.append("| Task | Status | Models completed | Scale |")
report.append("|---|---|---|---|")
report.append("| Task A | Pilot only, not paper-ready | none finalized | pilot |")
report.append("| Task B | Main task, clean n=1000 completed | Qwen2.5-32B, Qwen3-32B | n=1000 |")
report.append("| Task C | Secondary, partially ready | Qwen2.5-32B | n=100 |\n")

report.append("## Clean Task B n=1000 Result\n")
report.append(read_text(files["task_b_n1000_table"]))
report.append("\n## Clean Task C n=100 Result\n")
report.append(read_text(files["task_c_ci"]))

report.append("\n## Main Claim Supported Now\n")
report.append("Strong local LLMs can produce highly verifiable structured medication reconciliation outputs, but stopped/discontinued medication detection remains substantially weaker than continued or newly started medication detection.\n")

report.append("## What Is Still Incomplete\n")
report.append("1. Add a third model if possible.")
report.append("2. Improve medication normalization beyond lexical matching.")
report.append("3. Keep Task C as secondary unless cleaned and scaled.")
report.append("4. Pause Task A for now.")
report.append("5. Generate final paper figures and tables.\n")

report.append("## Important Files\n")
for k, v in manifest["important_outputs"].items():
    report.append(f"- {k}: `{v}`")
report.append(f"- reproducibility manifest: `{manifest_path}`")

report_path = OUT_DIR / "clintrust_current_status_report.md"
report_path.write_text("\n".join(report) + "\n", encoding="utf-8")

txt_path = OUT_DIR / "clintrust_current_status_report.txt"
txt_path.write_text("\n".join(report) + "\n", encoding="utf-8")

print(report_path.read_text(encoding="utf-8"))
print(f"[DONE] Status report: {report_path}")
print(f"[DONE] Text report:   {txt_path}")
print(f"[DONE] Manifest:      {manifest_path}")
