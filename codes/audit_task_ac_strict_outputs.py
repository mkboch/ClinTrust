import json, re, glob, os
from collections import Counter

BASE = "results/all_tasks_dynamic_strict"
OUTDIR = f"{BASE}/final_audit"
os.makedirs(OUTDIR, exist_ok=True)

SCHEMAS = {
    "task_a": ["discharge_diagnoses", "discharge_medications", "discharge_instructions", "followup_instructions"],
    "task_c": ["newly_documented_diagnoses", "persistent_diagnoses", "reappearing_diagnoses", "not_redocumented_diagnoses", "newly_documented_medications", "persistent_medications", "dropped_medications", "uncertain"],
}

EXPECTED = {
    "qwen25_7b": "Qwen2.5-7B-Instruct",
    "qwen3_14b": "Qwen3-14B",
    "deepseek_r1_distill_qwen32b": "DeepSeek-R1-Distill-Qwen-32B",
    "phi4_mini_instruct": "Phi-4-mini-instruct",
    "phi4_reasoning": "Phi-4-reasoning",
    "biomistral_7b": "BioMistral-7B",
}

def json_objects(text):
    starts = [m.start() for m in re.finditer(r"\{", text)]
    objs = []
    for s in starts:
        depth, instr, esc = 0, False, False
        for i in range(s, len(text)):
            ch = text[i]
            if instr:
                if esc: esc = False
                elif ch == "\\": esc = True
                elif ch == '"': instr = False
            else:
                if ch == '"': instr = True
                elif ch == "{": depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            objs.append(json.loads(text[s:i+1]))
                        except Exception:
                            pass
                        break
    return objs

def extract(text, keys):
    if isinstance(text, dict):
        return text
    if not isinstance(text, str):
        return None
    expected = set(keys)
    parts = []
    if "</think>" in text:
        parts.append(text.split("</think>")[-1])
    parts += re.findall(r"```json\s*(.*?)```", text, flags=re.I|re.S)
    parts.append(text)
    cands = []
    for p in parts:
        p = re.sub(r"^```(?:json)?", "", p.strip(), flags=re.I).strip()
        p = re.sub(r"```$", "", p).strip()
        try:
            obj = json.loads(p)
            if isinstance(obj, dict):
                cands.append(obj)
        except Exception:
            pass
        cands.extend([o for o in json_objects(p) if isinstance(o, dict)])
    for o in reversed(cands):
        if set(o.keys()) == expected:
            return o
    for o in reversed(cands):
        if expected.issubset(o.keys()):
            return o
    return None

rows = []
for path in sorted(glob.glob(f"{BASE}/**/*outputs*.jsonl", recursive=True)):
    task = "task_a" if "task_a_outputs" in path else "task_c" if "task_c_outputs" in path else None
    if not task:
        continue
    tag = os.path.basename(os.path.dirname(path)).replace(f"_{task}", "")
    keys = SCHEMAS[task]
    total = parsed = schema = exact = empty = 0
    models = Counter()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            total += 1
            r = json.loads(line)
            models[str(r.get("model", ""))] += 1
            obj = extract(r.get("model_output"), keys)
            if isinstance(obj, dict):
                parsed += 1
                if all(k in obj for k in keys):
                    schema += 1
                if set(obj.keys()) == set(keys):
                    exact += 1
                vals = list(obj.values())
                nonempty = any((isinstance(v, list) and v) or (isinstance(v, str) and v.strip()) for v in vals)
                if not nonempty:
                    empty += 1
    exp = next((v for k, v in EXPECTED.items() if tag.startswith(k)), "")
    match = "yes" if exp and all(exp in m for m in models) else "NO" if exp else "NO_EXPECTED"
    rows.append({
        "task": task, "model_tag": tag, "rows": total,
        "nested_json_ok": parsed, "nested_json_rate": round(parsed/total,4) if total else 0,
        "schema_ok": schema, "schema_rate": round(schema/total,4) if total else 0,
        "exact_schema_keys_ok": exact, "exact_schema_keys_rate": round(exact/total,4) if total else 0,
        "empty_prediction_rows": empty, "model_path_match": match, "file": path
    })

tsv = f"{OUTDIR}/strict_task_a_c_audit.tsv"
md = f"{OUTDIR}/strict_task_a_c_audit.md"
js = f"{OUTDIR}/strict_task_a_c_audit.json"

with open(tsv, "w") as f:
    h = list(rows[0].keys()) if rows else []
    f.write("\t".join(h) + "\n")
    for r in rows:
        f.write("\t".join(str(r[x]) for x in h) + "\n")

with open(md, "w") as f:
    f.write("# Strict Task A/C Audit\n\n")
    f.write("| Task | Model | Rows | Nested JSON | Schema | Exact keys | Empty rows | Model path |\n")
    f.write("|---|---|---:|---:|---:|---:|---:|---|\n")
    for r in rows:
        f.write(f"| {r['task']} | {r['model_tag']} | {r['rows']} | {r['nested_json_ok']} ({r['nested_json_rate']}) | {r['schema_ok']} ({r['schema_rate']}) | {r['exact_schema_keys_ok']} ({r['exact_schema_keys_rate']}) | {r['empty_prediction_rows']} | {r['model_path_match']} |\n")

with open(js, "w") as f:
    json.dump(rows, f, indent=2)

print("===== STRICT TASK A/C AUDIT =====")
for r in rows:
    print(f"{r['task']:6s} {r['model_tag'][:52]:52s} rows={r['rows']:3d} schema={r['schema_ok']:3d}/{r['rows']:3d} empty={r['empty_prediction_rows']:3d} model_match={r['model_path_match']}")
print("===== WRITTEN =====")
print(tsv)
print(md)
print(js)
