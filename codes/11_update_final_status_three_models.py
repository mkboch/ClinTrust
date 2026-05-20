#!/usr/bin/env python3
import json
from pathlib import Path
from datetime import datetime

ROOT = Path.home() / "clintrust_mimic"
OUT_DIR = ROOT / "results/final_status_report"
OUT_DIR.mkdir(parents=True, exist_ok=True)

three_table = ROOT / "results/phase4_n1000/final_tables/task_b_n1000_final_three_model_table.txt"
three_json = ROOT / "results/phase4_n1000/final_tables/task_b_n1000_final_three_model_table.json"
task_c_ci = ROOT / "results/phase3_inference/final_clean_tables/task_c_bootstrap_ci_summary.txt"

table_text = three_table.read_text(encoding="utf-8") if three_table.exists() else "Three-model table missing."
task_c_text = task_c_ci.read_text(encoding="utf-8") if task_c_ci.exists() else "Task C CI summary missing."
rows = json.loads(three_json.read_text(encoding="utf-8")) if three_json.exists() else []

manifest = {
    "project": "ClinTrust / ClinReason",
    "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "main_data_file": "/home/manikm/clintrust_mimic/data/raw/discharge.csv",
    "main_task": "Task B: medication reconciliation",
    "main_task_scale": "n=1000",
    "main_task_models": [
        "Qwen2.5-32B-Instruct",
        "Qwen3-32B",
        "Mistral-7B-Instruct-v0.3"
    ],
    "secondary_task": "Task C: longitudinal tracking, n=100, Qwen2.5-32B only",
    "paused_task": "Task A: endpoint prediction, pilot only",
    "core_supported_claim": (
        "Across three local open-weight LLMs, stopped/discontinued medication detection "
        "is consistently weaker than continued or newly started medication detection, "
        "even under structured JSON prompting."
    ),
    "verifiability_claim": (
        "Machine-verifiable output compliance is model- and prompt-sensitive. "
        "Qwen2.5-32B achieved 100% JSON/schema validity under chat JSON-only prompting; "
        "Qwen3-32B achieved 99.4%; Mistral-7B achieved 99.4% JSON validity but only 81.1% schema validity."
    ),
    "task_b_results": rows,
    "limitations": [
        "Medication normalization is an auditable lexical normalizer, not RxNorm.",
        "Mistral is 7B, so it is a smaller non-Qwen family baseline rather than size-matched to Qwen 32B models.",
        "Task C is secondary and only run on Qwen2.5-32B at n=100.",
        "Task A should not be used for final claims yet.",
        "MIMIC-IV is single-institution and de-identified."
    ],
    "important_files": {
        "three_model_task_b_table": str(three_table),
        "three_model_task_b_json": str(three_json),
        "task_c_ci": str(task_c_ci),
        "qwen25_eval": str(ROOT / "results/phase4_n1000/qwen25_32b_vllm_chat_n1000_eval/task_b_eval_summary.json"),
        "qwen3_eval": str(ROOT / "results/phase4_n1000/qwen3_32b_no_think_n1000_eval/task_b_eval_summary.json"),
        "mistral_eval": str(ROOT / "results/phase4_n1000/mistral_7b_instruct_v03_chat_n1000_eval/task_b_eval_summary.json"),
    }
}

manifest_path = OUT_DIR / "clintrust_three_model_manifest.json"
manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

report = []
report.append("# ClinTrust Updated Final Status Report: Three-Model Task B Complete\n")
report.append(f"Generated: {manifest['updated_at']}\n")

report.append("## Completed Main Experiment\n")
report.append("- Task B: medication reconciliation from MIMIC-IV discharge summaries.")
report.append("- Scale: n=1000 clean examples.")
report.append("- Models: Qwen2.5-32B, Qwen3-32B, and Mistral-7B-Instruct-v0.3.")
report.append("- Evaluation: cleaned auditable medication-set matching with bootstrap 95% confidence intervals.\n")

report.append("## Final Three-Model Result\n")
report.append(table_text)

report.append("\n## Main Supported Claim\n")
report.append(manifest["core_supported_claim"] + "\n")

report.append("## Verifiability Supported Claim\n")
report.append(manifest["verifiability_claim"] + "\n")

report.append("## Secondary Task C Status\n")
report.append("- Task C is viable as a secondary longitudinal tracking result.")
report.append("- It is strongest for newly documented medications, newly documented diagnoses, and persistent medications.")
report.append("- Diagnosis persistence and reappearing diagnoses should be framed cautiously.\n")
report.append(task_c_text)

report.append("\n## What Is Complete Now\n")
report.append("1. Task B n=1000 dataset built.")
report.append("2. Three model families evaluated on Task B.")
report.append("3. Bootstrap confidence intervals computed.")
report.append("4. Machine-verifiable JSON/schema compliance measured.")
report.append("5. Task C secondary pilot evaluated.")
report.append("6. Final tables and reproducibility manifests generated.\n")

report.append("## Remaining Limitations to State in the Paper\n")
for item in manifest["limitations"]:
    report.append(f"- {item}")

report.append("\n## Important Files\n")
for k, v in manifest["important_files"].items():
    report.append(f"- {k}: `{v}`")
report.append(f"- updated manifest: `{manifest_path}`")

report_path = OUT_DIR / "clintrust_updated_three_model_status_report.md"
txt_path = OUT_DIR / "clintrust_updated_three_model_status_report.txt"
report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
txt_path.write_text("\n".join(report) + "\n", encoding="utf-8")

print(report_path.read_text(encoding="utf-8"))
print(f"[DONE] Markdown report: {report_path}")
print(f"[DONE] Text report:     {txt_path}")
print(f"[DONE] Manifest:        {manifest_path}")
