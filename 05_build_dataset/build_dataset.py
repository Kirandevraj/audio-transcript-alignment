#!/usr/bin/env python3
"""05 · Build the final hybrid dataset from the best-of-both alignment.

Drop min_cer>config.CER_THRESHOLD (both-failed) -> empty-audio (RMS) clean -> chunk the
WINNER's boundary to <=28 s at pauses -> extract 16 kHz clips -> by-case split + HF metadata.

Input : config.BOB_DIR + config.MMS_DIR + config.WH_PAD_DIR + audio
Output: config.DATASET_DIR/{train,val,test}.json + config.CLIPS_DIR/{*.wav, metadata.csv}
Run   : python 05_build_dataset/build_dataset.py
"""
import csv, json, sys, collections
from pathlib import Path
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import BOB_DIR, MMS_DIR, WH_PAD_DIR, DATASET_DIR, CLIPS_DIR, SR, CER_THRESHOLD
from common import (load_audio, chunk_unit, silence_stats, speech_bounds, case_of,
                    DROP_SIL_FRAC, FLAG_SIL_FRAC, FLAG_GAP_S, MIN_DUR)

SPLIT_MAP = json.loads((Path(__file__).resolve().parent / "splits.json").read_text())
CLIPS_DIR.mkdir(parents=True, exist_ok=True)

manifest, n_cer, n_sil, n_split = [], 0, 0, 0
for f in sorted(BOB_DIR.glob("*.json")):
    hid = f.stem
    chosen = json.loads(f.read_text())["chosen"]
    mms = {u["idx"]: u for u in json.loads((MMS_DIR / f"{hid}.json").read_text())}
    wh = {u["idx"]: u for u in json.loads((WH_PAD_DIR / f"{hid}.json").read_text())["units"]}
    audio = load_audio(hid); n = len(audio); kept = 0
    for c in chosen:
        if c["cer"] is not None and c["cer"] > CER_THRESHOLD:
            n_cer += 1; continue
        u = mms.get(c["idx"]) if c["winner"] in ("mms", "mms_only") else wh.get(c["idx"])
        if not u:
            continue
        a, b = int(u["start"] * SR), int(u["end"] * SR)
        sil_frac, gap = silence_stats(audio[a:b])
        if sil_frac > DROP_SIL_FRAC:
            n_sil += 1; continue
        if sil_frac > FLAG_SIL_FRAC or gap > FLAG_GAP_S:
            bnd = speech_bounds(audio[a:b])
            if bnd:
                u = {**u, "start": round(u["start"] + bnd[0] / SR, 2),
                     "end": round(u["start"] + bnd[1] / SR, 2)}
        pieces = chunk_unit(u)
        if len(pieces) > 1:
            n_split += 1
        for s, e, txt in pieces:
            if not txt.strip() or (e - s) < MIN_DUR:
                continue
            ca, cb = max(0, int(s * SR)), min(n, int(e * SR))
            if cb - ca < int(0.2 * SR):
                continue
            clip = f"{hid}_{int(round(s * 100)):09d}.wav"
            sf.write(str(CLIPS_DIR / clip), audio[ca:cb], SR, subtype="PCM_16")
            manifest.append({"clip": clip, "hearing_id": hid, "text": txt.strip(),
                             "start": round(s, 2), "end": round(e, 2), "duration": round(e - s, 2),
                             "speaker": u.get("speaker") or "", "winner": c["winner"]})
            kept += 1
    print(f"  {hid}: {kept} clips", flush=True)

# by-case split + manifests + HF audiofolder metadata.csv
out = collections.defaultdict(list)
stat = {s: {"clips": 0, "dur": 0.0} for s in ("train", "val", "test")}
for c in manifest:
    sp = SPLIT_MAP.get(c["hearing_id"], "train")
    out[sp].append(c); stat[sp]["clips"] += 1; stat[sp]["dur"] += c["duration"]
DATASET_DIR.mkdir(parents=True, exist_ok=True)
for sp in ("train", "val", "test"):
    (DATASET_DIR / f"{sp}.json").write_text(json.dumps(out[sp], indent=2, ensure_ascii=False))
with open(CLIPS_DIR / "metadata.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["file_name", "text", "split", "hearing_id", "speaker",
                                       "start", "end", "duration", "winner"])
    w.writeheader()
    for sp in ("train", "val", "test"):
        for c in out[sp]:
            w.writerow({"file_name": c["clip"], "text": c["text"], "split": sp, "hearing_id": c["hearing_id"],
                        "speaker": c["speaker"], "start": c["start"], "end": c["end"],
                        "duration": c["duration"], "winner": c["winner"]})

toth = sum(s["dur"] for s in stat.values()) / 3600
print(f"\nHYBRID dataset: {len(manifest):,} clips · {toth:.2f} h")
print(f"  dropped: min_cer>{CER_THRESHOLD} {n_cer:,} | mostly-silent {n_sil:,} | long split {n_split:,}")
for sp in ("train", "val", "test"):
    print(f"  {sp:<6}{stat[sp]['clips']:>8,} clips  {stat[sp]['dur']/3600:>7.2f} h")
print(f"  -> {DATASET_DIR}")
