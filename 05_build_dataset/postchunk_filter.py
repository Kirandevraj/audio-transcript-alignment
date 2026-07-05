#!/usr/bin/env python3
"""05b · Post-chunk CER filter + `chunked` flag.

The stage-04 CER filter runs at the SENTENCE level, before chunking. A long sentence can
pass as a whole yet still produce a mis-cut short chunk when its internal word timings drift
(e.g. a tail chunk "Your Lordships." whose audio actually says something else). This step
re-scores EACH chunk with the same independent judge (config.JUDGE_MODEL, whisper-medium),
drops chunks whose CER exceeds config.CER_THRESHOLD, and marks every clip with a `chunked`
flag (True if it was carved from a split >28 s sentence).

By default only the `test` split is cleaned (so training data is untouched); pass --splits to
change that. Reads/writes config.CLIPS_DIR/metadata.csv in place.

Usage:
  python 05_build_dataset/postchunk_filter.py                 # clean test, flag all
  python 05_build_dataset/postchunk_filter.py --splits test val
"""
import argparse, csv, json, re, sys
from collections import Counter
from pathlib import Path
import soundfile as sf
import torch, jiwer
from transformers import WhisperForConditionalGeneration, WhisperProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CLIPS_DIR, BOB_DIR, JUDGE_MODEL, CER_THRESHOLD, SR

def norm(s):                                   # keep digits + punctuation; lowercase + collapse ws
    return re.sub(r"\s+", " ", s.lower()).strip()

def parent_index(spans, s, e):                 # sentence containing this chunk (for `chunked`)
    for i, (ss, ee) in enumerate(spans):
        if ss - 0.6 <= s and e <= ee + 0.6:
            return i
    return None


@torch.no_grad()
def judge_cers(clips, texts):
    proc = WhisperProcessor.from_pretrained(JUDGE_MODEL, language="English", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(JUDGE_MODEL, torch_dtype=torch.float16).to("cuda").eval()
    out = []
    for i in range(0, len(clips), 16):
        arr = [sf.read(str(CLIPS_DIR / c))[0].astype("float32") for c in clips[i:i+16]]
        feats = proc(arr, sampling_rate=SR, return_tensors="pt").input_features.to("cuda", torch.float16)
        ids = model.generate(feats, language="en", task="transcribe", max_new_tokens=225)
        hyps = proc.batch_decode(ids, skip_special_tokens=True)
        for h, t in zip(hyps, texts[i:i+16]):
            rn = norm(t)
            out.append(round(100 * jiwer.cer(rn, norm(h)), 1) if rn else 0.0)
        print(f"  judged {min(i+16, len(clips))}/{len(clips)}", end="\r", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["test"], help="splits to CER-filter (chunked flag is set on all)")
    args = ap.parse_args()

    meta = list(csv.DictReader(open(CLIPS_DIR / "metadata.csv")))
    # sentence spans per hearing -> `chunked` (a sentence that produced >1 clip)
    spans = {j.stem: [(c["start"], c["end"]) for c in json.loads(j.read_text())["chosen"]]
             for j in BOB_DIR.glob("*.json")}
    key = []
    for r in meta:
        hid = r["hearing_id"]; s, e = float(r["start"]), float(r["end"])
        key.append((hid, parent_index(spans.get(hid, []), s, e)))
    cnt = Counter(k for k in key if k[1] is not None)
    for r, k in zip(meta, key):
        r["chunked"] = str(k[1] is not None and cnt[k] > 1)

    # re-judge each chunk in the target splits, drop CER > threshold
    tgt = [r for r in meta if r.get("split") in args.splits]
    print(f"re-judging {len(tgt)} clips in splits={args.splits} with {JUDGE_MODEL}")
    cers = judge_cers([r["file_name"] for r in tgt], [r["text"] for r in tgt])
    drop = set()
    for r, c in zip(tgt, cers):
        r["postchunk_cer"] = c
        if c > CER_THRESHOLD:
            drop.add(r["file_name"])
    for r in meta:
        r.setdefault("postchunk_cer", "")

    kept = [r for r in meta if r["file_name"] not in drop]
    cols = list(meta[0].keys())
    with open(CLIPS_DIR / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(kept)
    for c in drop:
        (CLIPS_DIR / c).unlink(missing_ok=True)
    print(f"\ndropped {len(drop)} chunks (CER>{CER_THRESHOLD}); "
          f"{len(meta)} -> {len(kept)} clips; chunked={sum(r['chunked']=='True' for r in kept)}")


if __name__ == "__main__":
    main()
