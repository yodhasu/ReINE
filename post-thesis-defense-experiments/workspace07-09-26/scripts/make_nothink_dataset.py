#!/usr/bin/env python3
"""Create a no-think copy of the persona dataset for non-reasoning SLMs.

Strips the single <think>...</think> span from each assistant message in
tunedataset_600v2.jsonl -> tunedataset_600v2_nothink.jsonl.

Verified invariants (asserted at runtime):
  - same row count as source
  - zero <think>/</think> markers remain
  - no empty assistant content
"""
import json
import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "data" / "tunedataset_600v2.jsonl"
DST = Path(__file__).resolve().parent / "data" / "tunedataset_600v2_nothink.jsonl"

THINK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.S | re.I)

def strip_think(text: str) -> str:
    return THINK_RE.sub("", text).strip()

def main() -> int:
    rows_in, rows_out = 0, 0
    with open(SRC, encoding="utf-8") as f, open(DST, "w", encoding="utf-8") as out:
        for line in f:
            if not line.strip():
                continue
            rows_in += 1
            row = json.loads(line)
            msgs = row.get("messages", [])
            for m in msgs:
                if m.get("role") == "assistant":
                    m["content"] = strip_think(m["content"])
            # invariants
            blob = json.dumps(row, ensure_ascii=False)
            assert "<think>" not in blob and "</think>" not in blob, f"row {rows_in}: marker survived"
            assert msgs[-1]["content"], f"row {rows_in}: empty assistant content"
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows_out += 1
    assert rows_in == rows_out, f"row count mismatch {rows_in} -> {rows_out}"
    print(f"[nothink] {rows_in} rows -> {DST.name} ({DST})")
    # sample check
    with open(DST, encoding="utf-8") as f:
        first = json.loads(f.readline())["messages"][-1]["content"]
    print(f"[nothink] sample assistant head: {first[:120]!r}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
