import re
import json
import csv
from pathlib import Path

ROOT = Path("results")
OUT = ROOT / "final_tables"
OUT.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Helpers
# -----------------------------
def read_text(p):
    try:
        return Path(p).read_text(errors="ignore")
    except Exception:
        return ""

def clean_model_name(name):
    name = str(name)
    name = name.replace("_chat_dynamic_n1000", "")
    name = name.replace("_task_b_n1000", "")
    name = name.replace("_vllm_chat_n1000", "")
    name = name.replace("_no_think_n1000", "")
    name = name.replace("_transformers_n1000", "")
    return name

# -----------------------------
# Task B evaluation summaries
# -----------------------------
task_b_rows = []

for p in sorted((ROOT / "phase4_n1000").glob("*_eval/task_b_eval_summary.txt")):
    txt = read_text(p)
    if not txt.strip():
        continue

    m_model = re.search(r"Evaluation Summary:\s*(.+)", txt)
    model = m_model.group(1).strip() if m_model else p.parent.name.replace("_eval", "")

    m_total = re.search(r"Total rows:\s*(\d+)", txt)
    total_rows = int(m_total.group(1)) if m_total else None

    m_json = re.search(r"JSON parse ok:\s*(\d+)\s*/\s*(\d+)\s*=\s*([0-9.]+)", txt)
    json_ok = int(m_json.group(1)) if m_json else None
    json_rate = float(m_json.group(3)) if m_json else None

    m_schema = re.search(r"Schema ok:\s*(\d+)\s*/\s*(\d+)\s*=\s*([0-9.]+)", txt)
    schema_ok = int(m_schema.group(1)) if m_schema else None
    schema_rate = float(m_schema.group(3)) if m_schema else None

    scores = {}
    for section in ["CONTINUED", "STARTED", "STOPPED"]:
        block = re.search(section + r":\s*(.*?)(?=\n\n[A-Z]+:|\n\nParsed output file:|\Z)", txt, flags=re.S)
        if block:
            b = block.group(1)
            for metric in ["precision", "recall", "f1"]:
                mm = re.search(metric + r":\s*([0-9.]+)\s*\[([0-9.]+),\s*([0-9.]+)\]", b)
                if mm:
                    scores[f"{section.lower()}_{metric}"] = float(mm.group(1))
                    scores[f"{section.lower()}_{metric}_ci_low"] = float(mm.group(2))
                    scores[f"{section.lower()}_{metric}_ci_high"] = float(mm.group(3))

    row = {
        "model_tag": model,
        "model_short": clean_model_name(model),
        "total_rows": total_rows,
        "json_ok": json_ok,
        "json_rate": json_rate,
        "schema_ok": schema_ok,
        "schema_rate": schema_rate,
    }
    row.update(scores)
    row["summary_file"] = str(p)
    task_b_rows.append(row)

task_b_cols = [
    "model_tag", "model_short", "total_rows", "json_ok", "json_rate", "schema_ok", "schema_rate",
    "continued_precision", "continued_recall", "continued_f1", "continued_f1_ci_low", "continued_f1_ci_high",
    "started_precision", "started_recall", "started_f1", "started_f1_ci_low", "started_f1_ci_high",
    "stopped_precision", "stopped_recall", "stopped_f1", "stopped_f1_ci_low", "stopped_f1_ci_high",
    "summary_file",
]

with (OUT / "task_b_main_scores_all_models.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=task_b_cols)
    w.writeheader()
    for r in task_b_rows:
        w.writerow({c: r.get(c, "") for c in task_b_cols})

with (OUT / "task_b_main_scores_all_models.md").open("w") as f:
    f.write("# Task B Main Scores Across Models\n\n")
    f.write("| model | JSON/schema rate | continued F1 | started F1 | stopped F1 |\n")
    f.write("|---|---:|---:|---:|---:|\n")
    for r in task_b_rows:
        f.write(
            f"| {r.get('model_short','')} | "
            f"{r.get('schema_rate','')} | "
            f"{r.get('continued_f1','')} | "
            f"{r.get('started_f1','')} | "
            f"{r.get('stopped_f1','')} |\n"
        )

# -----------------------------
# A/C strict audit
# -----------------------------
structure_rows = []

def load_tsv(path, source):
    p = Path(path)
    if not p.exists():
        return
    with p.open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            row["source"] = source
            structure_rows.append(row)

load_tsv("results/all_tasks_n1000_strict/final_audit/task_a_c_n1000_strict_audit.tsv", "task_a_c")
load_tsv("results/task_de_n1000_strict/final_audit/task_de_n1000_strict_audit.tsv", "task_d_e")
load_tsv("results/gemma4_all_tasks_n1000/final_audit/gemma4_a_c_d_e_structure_audit.tsv", "gemma4")

# Normalize columns
norm_rows = []
for r in structure_rows:
    task = r.get("task", "")
    model = r.get("model_tag", "")
    rows = r.get("rows", "")
    schema_ok = r.get("schema_ok", "")
    schema_rate = r.get("schema_rate", "")
    json_ok = r.get("nested_json_ok", r.get("json_ok", ""))
    json_rate = r.get("nested_json_rate", r.get("json_rate", ""))
    empty = r.get("empty_prediction_rows", r.get("empty", ""))
    model_match = r.get("model_path_match", r.get("model_match", ""))
    norm_rows.append({
        "task": task,
        "model_tag": model,
        "model_short": clean_model_name(model),
        "rows": rows,
        "json_ok": json_ok,
        "json_rate": json_rate,
        "schema_ok": schema_ok,
        "schema_rate": schema_rate,
        "empty_prediction_rows": empty,
        "model_path_match": model_match,
        "source": r.get("source", ""),
        "file": r.get("file", ""),
    })

structure_cols = [
    "task", "model_tag", "model_short", "rows", "json_ok", "json_rate",
    "schema_ok", "schema_rate", "empty_prediction_rows", "model_path_match", "source", "file"
]

with (OUT / "structure_reliability_all_tasks_all_models.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=structure_cols)
    w.writeheader()
    for r in norm_rows:
        w.writerow(r)

with (OUT / "structure_reliability_all_tasks_all_models.md").open("w") as f:
    f.write("# Structure Reliability Across Tasks and Models\n\n")
    f.write("| task | model | rows | JSON rate | schema rate | empty rows | model path match |\n")
    f.write("|---|---|---:|---:|---:|---:|---|\n")
    for r in norm_rows:
        f.write(
            f"| {r['task']} | {r['model_short']} | {r['rows']} | "
            f"{r['json_rate']} | {r['schema_rate']} | {r['empty_prediction_rows']} | {r['model_path_match']} |\n"
        )

# -----------------------------
# Compact paper-ready model summary
# -----------------------------
summary = {
    "task_b_models": task_b_rows,
    "structure_rows": norm_rows,
}

(OUT / "final_combined_results.json").write_text(json.dumps(summary, indent=2))

print("WROTE:")
for p in [
    OUT / "task_b_main_scores_all_models.csv",
    OUT / "task_b_main_scores_all_models.md",
    OUT / "structure_reliability_all_tasks_all_models.csv",
    OUT / "structure_reliability_all_tasks_all_models.md",
    OUT / "final_combined_results.json",
]:
    print(p)
