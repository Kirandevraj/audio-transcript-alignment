#!/usr/bin/env python3
"""03 · Whisper (large-v3) forced-alignment of the reference transcript, all hearings.

stable-ts forces the reference text through Whisper's cross-attention -> word timestamps
(digits + punctuation aware). Files in config.START_PHRASE are trimmed like the MMS stage
so the two alignments' unit idxs match. Per-word `probability` saved as a confidence signal.

Input : config.CLEAN_DIR/<id>.json + audio     Output: config.WH_DIR/<id>.json (raw)
Run   : python 03_whisper_alignment/align_whisper.py
"""
import json, sys, time
from pathlib import Path
import torch, torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CLEAN_DIR, WH_DIR, WHISPER_ALIGN_MODEL, SR
from common import build_units_for, find_audio, patch_whisper_median_filter

patch_whisper_median_filter()
import stable_whisper


def main():
    WH_DIR.mkdir(parents=True, exist_ok=True)
    model = stable_whisper.load_model(WHISPER_ALIGN_MODEL)
    print(f"loaded {WHISPER_ALIGN_MODEL}", flush=True)
    hearings = sorted(p.stem for p in CLEAN_DIR.glob("*.json"))
    t0 = time.time()
    for hi, hid in enumerate(hearings, 1):
        if (WH_DIR / f"{hid}.json").exists():
            print(f"[{hi}/{len(hearings)}] {hid} done, skip", flush=True); continue
        doc = json.loads((CLEAN_DIR / f"{hid}.json").read_text())
        units = build_units_for(hid, doc)
        wav, sr = torchaudio.load(str(find_audio(hid)))
        wav = wav.mean(0, keepdim=True) if wav.size(0) > 1 else wav
        if sr != SR:
            wav = torchaudio.functional.resample(wav, sr, SR)
        audio = wav.squeeze(0).numpy().astype("float32")
        ref = " ".join(u["ref_text"] for u in units)
        ww = model.align(audio, ref, language="en").all_words()

        out_units, cum = [], 0
        for u in units:
            n = len(u["ref_text"].split()); seg = ww[cum:cum + n]; cum += n
            if not seg:
                continue
            words = [[w.word.strip(), round(w.start, 2), round(w.end, 2),
                      round(getattr(w, "probability", 0.0) or 0.0, 3)] for w in seg]
            out_units.append({"idx": u["idx"], "sent_idxs": u["sent_idxs"], "speaker": u.get("speaker"),
                              "start": round(seg[0].start, 2), "end": round(seg[-1].end, 2),
                              "conf": round(sum(x[3] for x in words) / len(words), 3),
                              "ref_text": u["ref_text"], "words": words})
        (WH_DIR / f"{hid}.json").write_text(json.dumps(
            {"hearing_id": hid, "model": WHISPER_ALIGN_MODEL, "units": out_units}, indent=2, ensure_ascii=False))
        print(f"[{hi}/{len(hearings)}] {hid} -> {len(out_units)} units | {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
