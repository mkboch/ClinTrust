#!/usr/bin/env python3
import json
from pathlib import Path

ROOT = Path.home() / "clintrust_mimic"
OUT_DIR = ROOT / "results/phase4_n1000/final_tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "Qwen2.5-32B, chat JSON-only": ROOT / "results/phase4_n1000/qwen25_32b_vllm_chat_n1000_eval/task_b_eval_summary.json",
    "Qwen3-32B, no-think JSON-only": ROOT / "results/phase4_n1000/qwen3_32b_no_think_n1000_eval/task_b_eval_summary.json",
}

def fmt_ci(ci):
    return f"{ci['mean']:.3f} [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]"

rows = []
md = []
md.append("# ClinTrust Task B n=1000 Clean Final Comparison\n")
md.append("Medication reconciliation from MIMIC-IV discharge summaries. Scores use the cleaned auditable medication-set evaluator with bootstrap 95% confidence intervals.\n")
md.append("| Model / Prompt | N | JSON valid | Schema valid | Continued F1 | Started F1 | Stopped F1 |")
md.append("|---|---:|---:|---:|---:|---:|---:|")

for name, path in FILES.items():
    s = json.loads(path.read_text())
    ci = s["aggregate_bootstrap_ci"]
    row = {
        "model_prompt": name,
        "n": s["total_rows"],
        "json_valid": s["json_parse_rate"],
        "schema_valid": s["schema_ok_rate"],
        "continued_f1": ci["continued_f1"],
        "started_f1": ci["started_f1"],
        "stopped_f1": ci["stopped_f1"],
    }
    rows.append(row)
    md.append(
        f"| {name} | {s['total_rows']} | {s['json_parse_rate']:.3f} | {s['schema_ok_rate']:.3f} | "
        f"{fmt_ci(ci['continued_f1'])} | {fmt_ci(ci['started_f1'])} | {fmt_ci(ci['stopped_f1'])} |"
    )

md.append("\n## Conservative Interpretation\n")
md.append("- Both local 32B models show high machine-verifiable JSON compliance under controlled prompting.")
md.append("- Continued and started medication reconciliation are substantially stronger than stopped-medication reconciliation.")
md.append("- Stopped/discontinued medication detection remains the clearest failure mode.")
md.append("- Qwen3-32B still produced `<think>`-style non-JSON outputs in 6/1000 cases despite no-think prompting, showing that output verifiability is model- and prompt-sensitive.")
md.append("- These results are based on an auditable lexical medication normalizer, not RxNorm. A future stronger version should add RxNorm or another clinical medication ontology.")

out_md = OUT_DIR / "task_b_n1000_clean_final_table.md"
out_txt = OUT_DIR / "task_b_n1000_clean_final_table.txt"
out_json = OUT_DIR / "task_b_n1000_clean_final_table.json"

out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
out_txt.write_text("\n".join(md) + "\n", encoding="utf-8")
out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

print(out_txt.read_text(encoding="utf-8"))
print(f"[DONE] Markdown: {out_md}")
print(f"[DONE] Text:     {out_txt}")
print(f"[DONE] JSON:     {out_json}")
