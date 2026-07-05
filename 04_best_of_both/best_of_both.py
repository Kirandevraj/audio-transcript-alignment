#!/usr/bin/env python3
"""04 · Best-of-both via an independent judge (config.JUDGE_MODEL = whisper-medium).

Per sentence aligned by BOTH MMS and Whisper: cut the audio each way, transcribe both
with the judge, compute CER vs reference (digits + punctuation kept), keep the lower-CER
boundary. min_cer doubles as a quality score (both high -> misaligned).

Input : config.MMS_DIR + config.WH_PAD_DIR + audio
Output: config.BOB_DIR/<id>.json (chosen boundary + winner + cer) + <id>_cer.csv
Run   : python 04_best_of_both/best_of_both.py
"""
import csv, json, re, sys, time
from pathlib import Path
import torch, jiwer
from transformers import WhisperForConditionalGeneration, WhisperProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MMS_DIR, WH_PAD_DIR, BOB_DIR, JUDGE_MODEL, SR
from common import load_audio, word_count

DEV = "cuda" if torch.cuda.is_available() else "cpu"
def norm(s):                                   # keep digits + punctuation; lowercase + collapse ws
    return re.sub(r"\s+", " ", s.lower()).strip()

proc = WhisperProcessor.from_pretrained(JUDGE_MODEL)
model = WhisperForConditionalGeneration.from_pretrained(
    JUDGE_MODEL, torch_dtype=torch.float16).to(DEV).eval()
DEC = proc.get_decoder_prompt_ids(language="en", task="transcribe")


def transcribe(segs, bs=24):
    out = []
    for i in range(0, len(segs), bs):
        feats = proc(segs[i:i + bs], sampling_rate=SR, return_tensors="pt").input_features
        with torch.no_grad():
            g = model.generate(feats.to(DEV, torch.float16), forced_decoder_ids=DEC, max_new_tokens=150)
        out.extend(proc.batch_decode(g, skip_special_tokens=True))
    return out


def main():
    BOB_DIR.mkdir(parents=True, exist_ok=True)
    hearings = sorted(p.stem for p in WH_PAD_DIR.glob("*.json") if (MMS_DIR / p.name).exists())
    t0, tot_m, tot_w = time.time(), 0, 0
    for hi, hid in enumerate(hearings, 1):
        if (BOB_DIR / f"{hid}.json").exists():
            print(f"[{hi}/{len(hearings)}] {hid} done, skip", flush=True); continue
        mms = {u["idx"]: u for u in json.loads((MMS_DIR / f"{hid}.json").read_text())}
        wh = {u["idx"]: u for u in json.loads((WH_PAD_DIR / f"{hid}.json").read_text())["units"]}
        audio = load_audio(hid); n = len(audio)
        both = sorted(set(mms) & set(wh))

        segs, meta = [], []
        for i in both:
            for tag, u in (("mms", mms[i]), ("whisper", wh[i])):
                a, b = max(0, int(u["start"] * SR)), min(n, int(u["end"] * SR))
                segs.append(audio[a:b][:SR * 30]); meta.append((i, tag))
        hyps = transcribe(segs)

        cer = {}
        for (i, tag), h in zip(meta, hyps):
            rn = norm(mms[i]["ref_text"])
            cer.setdefault(i, {})[tag] = round(100 * jiwer.cer(rn, norm(h)), 1) if rn else 0.0

        rows, chosen = [], []
        for i in both:
            cm, cw = cer[i].get("mms", 999.0), cer[i].get("whisper", 999.0)
            win = "mms" if cm <= cw else "whisper"; u = mms[i] if win == "mms" else wh[i]
            rows.append({"idx": i, "mms_cer": cm, "whisper_cer": cw, "winner": win,
                         "min_cer": min(cm, cw), "text": mms[i]["ref_text"]})
            chosen.append({"idx": i, "start": u["start"], "end": u["end"], "ref_text": u["ref_text"],
                           "speaker": u.get("speaker"), "winner": win, "cer": min(cm, cw)})
        for i in sorted(set(mms) - set(wh)):
            u = mms[i]; chosen.append({"idx": i, "start": u["start"], "end": u["end"],
                                       "ref_text": u["ref_text"], "speaker": u.get("speaker"),
                                       "winner": "mms_only", "cer": None})
        for i in sorted(set(wh) - set(mms)):
            u = wh[i]; chosen.append({"idx": i, "start": u["start"], "end": u["end"],
                                      "ref_text": u["ref_text"], "speaker": u.get("speaker"),
                                      "winner": "whisper_only", "cer": None})

        (BOB_DIR / f"{hid}.json").write_text(json.dumps({"hearing_id": hid, "chosen": chosen}, indent=2, ensure_ascii=False))
        with open(BOB_DIR / f"{hid}_cer.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["idx", "mms_cer", "whisper_cer", "winner", "min_cer", "text"])
            w.writeheader(); w.writerows(rows)
        mw = sum(1 for r in rows if r["winner"] == "mms"); ww = len(rows) - mw
        tot_m += mw; tot_w += ww
        print(f"[{hi}/{len(hearings)}] {hid}: MMS {mw} / Whisper {ww} | {(time.time()-t0)/60:.1f}m", flush=True)
    print(f"\nDONE. MMS wins {tot_m:,} | Whisper wins {tot_w:,}", flush=True)


if __name__ == "__main__":
    main()
