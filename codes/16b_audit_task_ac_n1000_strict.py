#!/usr/bin/env python3
import json, re
from pathlib import Path

ROOT = Path("results/all_tasks_n1000_strict")
OUT = ROOT / "final_audit"
OUT.mkdir(parents=True, exist_ok=True)

SCHEMAS = {
    "task_a": ["discharge_diagnoses", "discharge_medications", "discharge_instructions", "followup_instructions"],
    "task_c": ["newly_documented_diagnoses", "persistent_diagnoses", "reappearing_diagnoses", "not_redocumented_diagnoses", "newly_documented_medications", "persistent_medications", "dropped_medications", "uncertain"],
}

EXPECTED_MODEL_HINTS = {
    "qwen25_7b": "Qwen2.5-7B-Instruct",
    "qwen3_14b": "Qwen3-14B",
    "deepseek_r1_distill_qwen32b": "DeepSeek-R1-Distill-Qwen-32B",
    "phi4_mini_instruct": "Phi-4-mini-instruct",
    "phi4_reasoning": "Phi-4-reasoning",
    "biomistral_7b": "BioMistral-7B",
}

def extract_json_obj(text):
    if not isinstance(text, str):
        return None
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.I).strip()
    text = re.sub(r"```$", "", text.strip()).strip()
    first = text.find("{")
    last = text.rfind("}")
    if first < 0 or last <= first:
        return None
    candidate = text[first:last+1]
    try:
        return json.loads(candidate)
    except Exception:
        return None

def is_empty_prediction(task, obj):
    if not isinstance(obj, dict):
        return False
    keys = SCHEMAS[task]
    vals = [obj.get(k) for k in keys]
    return all(v == [] or v == "" or v is None for v in vals)

def model_match(tag, model_path):
    low = (model_path or "").lower()
    for prefix, hint in EXPECTED_MODEL_HINTS.items():
        if tag.startswith(prefix):
            return "yes" if hint.lower() in low else "NO"
    return "NO_CHECK"

rows_out = []
for f in sorted(ROOT.glob("*_task_a/task_a_outputs_n1000.jsonl")) + sorted(ROOT.glob("*_task_c/task_c_outputs_n1000.jsonl")):
    task = "task_a" if "/task_a_" in str(f) or f.name.startswith("task_a") else "task_c"
    folder = f.parent.name
    tag = folder.replace("_task_a", "").replace("_task_c", "")
    total = nested = schema_ok = exact_keys = empty = 0
    model_paths = {}
    with open(f, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            total += 1
            rec = json.loads(line)
            model_paths[rec.get("model", "")] = model_paths.get(rec.get("model", ""), 0) + 1
            obj = extract_json_obj(rec.get("model_output", ""))
            if obj is not None:
                nested += 1
                keys = SCHEMAS[task]
                if all(k in obj for k in keys):
                    schema_ok += 1
                if set(obj.keys()) == set(keys):
                    exact_keys += 1
                if is_empty_prediction(task, obj):
                    empty += 1
    main_model_path = max(model_paths.items(), key=lambda x: x[1])[0] if model_paths else ""
    rows_out.append({
        "task": task,
        "model_tag": tag,
        "rows": total,
        "nested_json_ok": nested,
        "nested_json_rate": round(nested / total, 4) if total else 0,
        "schema_ok": schema_ok,
        "schema_rate": round(schema_ok / total, 4) if total else 0,
        "exact_schema_keys_ok": exact_keys,
        "exact_schema_keys_rate": round(exact_keys / total, 4) if total else 0,
        "empty_prediction_rows": empty,
        "model_path_match": model_match(tag, main_model_path),
        "file": str(f),
    })

headers = ["task", "model_tag", "rows", "nested_json_ok", "nested_json_rate", "schema_ok", "schema_rate", "exact_schema_keys_ok", "exact_schema_keys_rate", "empty_prediction_rows", "model_path_match", "file"]
tsv = "\t".join(headers) + "\n"
for r in rows_out:
    tsv += "\t".join(str(r[h]) for h in headers) + "\n"

(OUT / "task_a_c_n1000_strict_audit.tsv").write_text(tsv, encoding="utf-8")
(OUT / "task_a_c_n1000_strict_audit.json").write_text(json.dumps(rows_out, indent=2), encoding="utf-8")

md = "# Task A/C n=1000 Strict Audit\n\n"
md += "| " + " | ".join(headers[:-1]) + " |\n"
md += "| " + " | ".join(["---"] * (len(headers)-1)) + " |\n"
for r in rows_out:
    md += "| " + " | ".join(str(r[h]) for h in headers[:-1]) + " |\n"
(OUT / "task_a_c_n1000_strict_audit.md").write_text(md, encoding="utf-8")

print("===== TASK A/C n=1000 STRICT AUDIT =====")
for r in rows_out:
    print(f"{r['task']:6s} {r['model_tag'][:55]:55s} rows={r['rows']:4d} schema={r['schema_ok']:4d}/{r['rows']:<4d} empty={r['empty_prediction_rows']:4d} model_match={r['model_path_match']}")
print("===== WRITTEN =====")
print(OUT / "task_a_c_n1000_strict_audit.tsv")
print(OUT / "task_a_c_n1000_strict_audit.md")
print(OUT / "task_a_c_n1000_strict_audit.json")
