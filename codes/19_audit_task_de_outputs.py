import json, re
from pathlib import Path

ROOT = Path("results/task_de_n1000_strict")
OUTDIR = ROOT / "final_audit"
OUTDIR.mkdir(parents=True, exist_ok=True)

SCHEMAS = {
    "task_d": ["followup_instructions", "transitional_issues", "discharge_planning_needs", "uncertain"],
    "task_e": ["discharge_condition", "clinical_status_at_discharge", "discharge_readiness_factors", "uncertain"],
}

def extract_json_object(text):
    if not text:
        return None
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.I).strip()
    text = re.sub(r"```$", "", text.strip()).strip()
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:i+1]
                    try:
                        return json.loads(candidate)
                    except Exception:
                        return None
    return None

def is_empty(obj, task):
    if not isinstance(obj, dict):
        return False
    vals = []
    for k in SCHEMAS[task]:
        vals.append(obj.get(k))
    def empty_val(v):
        return v == "" or v == [] or v is None
    return all(empty_val(v) for v in vals)

rows = []
for path in sorted(ROOT.glob("*_task_*/task_*_outputs_n1000.jsonl")):
    task = "task_d" if "_task_d/" in str(path) else "task_e" if "_task_e/" in str(path) else None
    if not task:
        continue
    model_tag = path.parent.name.replace("_task_d", "").replace("_task_e", "")
    total = nested = schema = exact = empty = 0
    model_match = "yes"
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            total += 1
            rec = json.loads(line)
            obj = extract_json_object(rec.get("model_output", ""))
            if isinstance(obj, dict):
                nested += 1
                keys = list(obj.keys())
                required = SCHEMAS[task]
                if all(k in obj for k in required):
                    schema += 1
                if set(keys) == set(required):
                    exact += 1
                if is_empty(obj, task):
                    empty += 1
            mp = rec.get("model", "")
            if "qwen25_7b" in model_tag and "Qwen2.5-7B-Instruct" not in mp:
                model_match = "NO"
            if "qwen3_14b" in model_tag and "Qwen3-14B" not in mp:
                model_match = "NO"
            if "deepseek" in model_tag and "DeepSeek-R1-Distill-Qwen-32B" not in mp:
                model_match = "NO"
            if "phi4_mini" in model_tag and "Phi-4-mini-instruct" not in mp:
                model_match = "NO"
            if "phi4_reasoning" in model_tag and "Phi-4-reasoning" not in mp:
                model_match = "NO"
            if "biomistral" in model_tag and "BioMistral-7B" not in mp:
                model_match = "NO"
    rows.append({
        "task": task,
        "model_tag": model_tag,
        "rows": total,
        "nested_json_ok": nested,
        "nested_json_rate": round(nested / total, 4) if total else 0,
        "schema_ok": schema,
        "schema_rate": round(schema / total, 4) if total else 0,
        "exact_schema_keys_ok": exact,
        "exact_schema_keys_rate": round(exact / total, 4) if total else 0,
        "empty_prediction_rows": empty,
        "model_path_match": model_match,
        "file": str(path),
    })

tsv = OUTDIR / "task_de_n1000_strict_audit.tsv"
md = OUTDIR / "task_de_n1000_strict_audit.md"
js = OUTDIR / "task_de_n1000_strict_audit.json"

fields = ["task","model_tag","rows","nested_json_ok","nested_json_rate","schema_ok","schema_rate","exact_schema_keys_ok","exact_schema_keys_rate","empty_prediction_rows","model_path_match","file"]
with tsv.open("w", encoding="utf-8") as f:
    f.write("\t".join(fields) + "\n")
    for r in rows:
        f.write("\t".join(str(r.get(k, "")) for k in fields) + "\n")

with md.open("w", encoding="utf-8") as f:
    f.write("# Task D/E n=1000 Strict Audit\n\n")
    f.write("| " + " | ".join(fields[:-1]) + " |\n")
    f.write("| " + " | ".join(["---"] * (len(fields)-1)) + " |\n")
    for r in rows:
        f.write("| " + " | ".join(str(r.get(k, "")) for k in fields[:-1]) + " |\n")

js.write_text(json.dumps(rows, indent=2), encoding="utf-8")

print("===== TASK D/E n=1000 STRICT AUDIT =====")
for r in rows:
    print(f"{r['task']} {r['model_tag']:<60} rows={r['rows']:4d} schema={r['schema_ok']:4d}/{r['rows']:<4d} empty={r['empty_prediction_rows']:4d} model_match={r['model_path_match']}")
print("===== WRITTEN =====")
print(tsv)
print(md)
print(js)
