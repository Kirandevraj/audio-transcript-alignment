#!/usr/bin/env python3
"""03 · Capped end-padding for the raw Whisper alignments.

Whisper cross-attention timestamps cut the last word slightly early. Extend each unit's
end by config.PAD, capped at the next unit's start so it can never cross into the following
sentence. Kept separate from alignment so PAD can be re-tuned without re-aligning.

Input : config.WH_DIR/<id>.json     Output: config.WH_PAD_DIR/<id>.json
Run   : python 03_whisper_alignment/pad_whisper.py
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WH_DIR, WH_PAD_DIR, PAD

WH_PAD_DIR.mkdir(parents=True, exist_ok=True)
tot = capped = 0
for f in sorted(WH_DIR.glob("*.json")):
    data = json.loads(f.read_text()); units = data["units"]
    order = sorted(range(len(units)), key=lambda i: units[i]["start"])
    nxt = {}
    for j, i in enumerate(order):
        nxt[i] = units[order[j + 1]]["start"] if j + 1 < len(order) else float("inf")
    for i, u in enumerate(units):
        padded = min(u["end"] + PAD, nxt[i])
        if padded < u["end"] + PAD - 1e-6:
            capped += 1
        u["end"] = round(padded, 2)
        if u.get("words"):
            u["words"][-1][2] = u["end"]
        tot += 1
    data["pad"] = PAD
    (WH_PAD_DIR / f.name).write_text(json.dumps(data, indent=2, ensure_ascii=False))
print(f"padded {tot:,} units (PAD={PAD}s) | {capped:,} capped by next sentence -> {WH_PAD_DIR}")
