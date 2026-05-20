#!/usr/bin/env python3
import json
from pathlib import Path

SEARCH_ROOTS = [
    Path("/home/manikm/lab_chatbot_h100/cache/hf/hub"),
    Path("/home/manikm/.cache/huggingface/hub"),
    Path("/tmp/manikm_hf_mistral/hub"),
    Path("/tmp/manikm_hf_llama/hub"),
]

def resolve(p: Path):
    try:
        return p.resolve(strict=True)
    except Exception:
        return None

def snapshot_status(snapshot: Path):
    config = snapshot / "config.json"
    tokenizer = snapshot / "tokenizer_config.json"
    index = snapshot / "model.safetensors.index.json"

    expected = []
    present = []
    missing = []
    total_size = 0

    if index.exists():
        try:
            data = json.loads(index.read_text(encoding="utf-8"))
            expected = sorted(set(data.get("weight_map", {}).values()))
            for fname in expected:
                p = snapshot / fname
                r = resolve(p)
                if r is not None and r.exists():
                    present.append(fname)
                    total_size += r.stat().st_size
                else:
                    missing.append(fname)
        except Exception as e:
            return {
                "complete": False,
                "reason": f"bad model.safetensors.index.json: {e}",
                "config": config.exists(),
                "tokenizer_config": tokenizer.exists(),
                "expected_weights": 0,
                "present_weights": 0,
                "missing_weights": 0,
                "size_gb": 0,
            }
    else:
        for pattern in ["*.safetensors", "*.bin", "*.gguf"]:
            for p in snapshot.glob(pattern):
                r = resolve(p)
                if r is not None and r.exists():
                    present.append(p.name)
                    total_size += r.stat().st_size

    complete = config.exists() and len(present) > 0 and len(missing) == 0
    reason = "complete" if complete else "incomplete"
    if not config.exists():
        reason += "; missing config.json"
    if len(present) == 0:
        reason += "; no weights found"
    if len(missing) > 0:
        reason += f"; missing {len(missing)} weight shard(s)"

    return {
        "complete": complete,
        "reason": reason,
        "config": config.exists(),
        "tokenizer_config": tokenizer.exists(),
        "expected_weights": len(expected) if expected else len(present),
        "present_weights": len(present),
        "missing_weights": len(missing),
        "size_gb": round(total_size / 1e9, 2),
    }

rows = []

for root in SEARCH_ROOTS:
    if not root.exists():
        continue
    for model_dir in sorted(root.glob("models--*")):
        snap_root = model_dir / "snapshots"
        if not snap_root.exists():
            rows.append({
                "cache_root": str(root),
                "model_folder": model_dir.name,
                "snapshot": "NO_SNAPSHOTS_DIR",
                "complete": False,
                "reason": "no snapshots directory",
                "size_gb": 0,
                "present_weights": 0,
                "expected_weights": 0,
                "missing_weights": 0,
            })
            continue

        snapshots = sorted([p for p in snap_root.iterdir() if p.is_dir()])
        if not snapshots:
            rows.append({
                "cache_root": str(root),
                "model_folder": model_dir.name,
                "snapshot": "NO_SNAPSHOTS",
                "complete": False,
                "reason": "no snapshot folders",
                "size_gb": 0,
                "present_weights": 0,
                "expected_weights": 0,
                "missing_weights": 0,
            })
            continue

        for snap in snapshots:
            st = snapshot_status(snap)
            rows.append({
                "cache_root": str(root),
                "model_folder": model_dir.name,
                "snapshot": str(snap),
                **st,
            })

rows = sorted(rows, key=lambda x: (not x["complete"], x["model_folder"].lower(), -x["size_gb"]))

out_dir = Path.home() / "clintrust_mimic/results/model_inventory"
out_dir.mkdir(parents=True, exist_ok=True)
json_path = out_dir / "cached_model_inventory.json"
txt_path = out_dir / "cached_model_inventory.txt"
json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

lines = []
lines.append("Cached Hugging Face Model Inventory")
lines.append("=" * 100)
lines.append("")
lines.append(f"Total snapshot entries: {len(rows)}")
lines.append(f"Complete snapshots: {sum(1 for r in rows if r['complete'])}")
lines.append(f"Incomplete snapshots: {sum(1 for r in rows if not r['complete'])}")
lines.append("")

for r in rows:
    lines.append("-" * 100)
    lines.append(f"Model folder:     {r['model_folder']}")
    lines.append(f"Cache root:       {r['cache_root']}")
    lines.append(f"Snapshot:         {r['snapshot']}")
    lines.append(f"Complete:         {r['complete']}")
    lines.append(f"Reason:           {r['reason']}")
    lines.append(f"Size GB:          {r['size_gb']}")
    lines.append(f"Weights present:  {r['present_weights']} / {r['expected_weights']}")
    lines.append(f"Missing weights:  {r['missing_weights']}")

txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

print("\n".join(lines))
print(f"\n[DONE] JSON inventory: {json_path}")
print(f"[DONE] Text inventory: {txt_path}")
