#!/usr/bin/env python3
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path.home() / "clintrust_mimic"
BASE = ROOT / "codes/08_eval_task_b_any_file.py"

spec = importlib.util.spec_from_file_location("base_eval", BASE)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

def balanced_json_object(text):
    text = (text or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    text = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.I).strip()
    text = re.sub(r"```", "", text).strip()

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
                    return text[start:i+1]
    return None

def robust_extract_json_object(text):
    obj = balanced_json_object(text)
    if obj is None:
        return None, "no_json_object_found"
    try:
        return json.loads(obj), None
    except Exception as e:
        # repair common invalid form: "a" to "b" inside arrays
        repaired = re.sub(r'"([^"]+)"\s+to\s+"([^"]+)"', r'"\1 -> \2"', obj)
        try:
            return json.loads(repaired), None
        except Exception as e2:
            return None, str(e2)

base.extract_json_object = robust_extract_json_object

if __name__ == "__main__":
    base.main()
