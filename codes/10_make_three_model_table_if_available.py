#!/usr/bin/env python3
import json
from pathlib import Path

ROOT = Path.home() / "clintrust_mimic"
OUT_DIR = ROOT / "results/phase4_n1000/final_tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_FILES = {
    "Qwen2.5-32B, chat JSON-only": ROOT / "results/phase4_n1000/qwen25_32b_vllm_chat_n1000_eval/task_b_eval_summary.json",
    "Qwen3-32B, no-think JSON-only": ROOT / "results/phase4_n1000/qwen3_32b_no_think_n1000_eval/task_b_eval_summary.json",
}

search_info = ROOT / "results/phase4_n1000/non_qwen_model_search/selected_non_qwen_model_run.json"
if search_info.exists():
    info = json.loads(search_info.read_text())
    tag = info["tag"]
    model_name = info["selected_model"]["name"].replace("models--", "").replace("--", "/")
    BASE_FILES[f"{model_name}, chat JSON-only"] = ROOT / "results/phase4_n1000" / f"{tag}_eval" / "task_b_eval_summary.json"

def fmt_ci(ci):
    return f"{ci['mean']:.3f} [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]"

rows = []
md = []
md.append("# ClinTrust Task B n=1000 Three-Model Comparison\n")
md.append("Medication reconciliation from MIMIC-IV discharge summaries. Scores use the cleaned auditable medication-set evaluator with bootstrap 95% confidence intervals.\n")
md.append("| Model / Prompt | N | JSON valid | Schema valid | Continued F1 | Started F1 | Stopped F1 |")
md.append("|---|---:|---:|---:|---:|---:|---:|")

for name, path in BASE_FILES.items():
    if not path.exists():
        continue
    s = json.loads(path.read_text())
    ci = s["aggregate_bootstrap_ci"]
    rows.append({
        "model_prompt": name,
        "n": s["total_rows"],
        "json_valid": s["json_parse_rate"],
        "schema_valid": s["schema_ok_rate"],
        "continued_f1": ci["continued_f1"],
        "started_f1": ci["started_f1"],
        "stopped_f1": ci["stopped_f1"],
    })
    md.append(
        f"| {name} | {s['total_rows']} | {s['json_parse_rate']:.3f} | {s['schema_ok_rate']:.3f} | "
        f"{fmt_ci(ci['continued_f1'])} | {fmt_ci(ci['started_f1'])} | {fmt_ci(ci['stopped_f1'])} |"
    )

md.append("\n## Interpretation\n")
md.append("- This table includes all completed Task B n=1000 model-family runs available locally.")
md.append("- The central failure mode remains stopped/discontinued medication detection.")
md.append("- Results still use an auditable lexical medication normalizer, not RxNorm.")

out_md = OUT_DIR / "task_b_n1000_three_model_table.md"
out_txt = OUT_DIR / "task_b_n1000_three_model_table.txt"
out_json = OUT_DIR / "task_b_n1000_three_model_table.json"
out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
out_txt.write_text("\n".join(md) + "\n", encoding="utf-8")
out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

print(out_txt.read_text(encoding="utf-8"))
print(f"[DONE] Markdown: {out_md}")
print(f"[DONE] Text:     {out_txt}")
print(f"[DONE] JSON:     {out_json}")
