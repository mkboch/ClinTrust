#!/usr/bin/env python3
import json
import os
from pathlib import Path

ROOT = Path(os.path.expanduser("~/clintrust_mimic"))
OUT_DIR = ROOT / "results/phase4_n1000/final_tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "Qwen2.5-32B, standard JSON": ROOT / "results/phase4_n1000/qwen25_32b_vllm_n1000_eval/task_b_eval_summary.json",
    "Qwen3-32B, no-think JSON-only": ROOT / "results/phase4_n1000/qwen3_32b_no_think_n1000_eval/task_b_eval_summary.json",
}

def fmt(ci):
    return f"{ci['mean']:.3f} [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]"

lines = []
lines.append("# ClinTrust Task B n=1000 Final Table\n")
lines.append("| Model / Prompt | N | JSON valid | Continued F1 | Started F1 | Stopped F1 |")
lines.append("|---|---:|---:|---:|---:|---:|")

rows = []
for name, path in FILES.items():
    if not path.exists():
        print(f"[WARN] missing {path}")
        continue
    s = json.loads(path.read_text())
    ci = s["aggregate_bootstrap_ci"]
    row = {
        "model_prompt": name,
        "n": s["total_rows"],
        "json_valid": s["json_parse_rate"],
        "continued_f1": ci["continued_f1"],
        "started_f1": ci["started_f1"],
        "stopped_f1": ci["stopped_f1"],
    }
    rows.append(row)
    lines.append(
        f"| {name} | {s['total_rows']} | {s['json_parse_rate']:.3f} | "
        f"{fmt(ci['continued_f1'])} | {fmt(ci['started_f1'])} | {fmt(ci['stopped_f1'])} |"
    )

lines.append("\n## Conservative Interpretation\n")
lines.append("- These are n=1000 Task B results using the cleaned medication-set evaluator.")
lines.append("- Stopped-medication detection remains the weakest medication reconciliation category.")
lines.append("- JSON validity remains high under controlled JSON-only prompting.")
lines.append("- These results are stronger than the n=300 pilot but still depend on the lexical medication normalizer, not RxNorm.")

out_md = OUT_DIR / "task_b_n1000_final_table.md"
out_json = OUT_DIR / "task_b_n1000_final_table.json"
out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

print(out_md.read_text(encoding="utf-8"))
print(f"[DONE] {out_md}")
print(f"[DONE] {out_json}")
