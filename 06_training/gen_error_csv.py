#!/usr/bin/env python3
"""Per-clip error analysis on the hybrid test split: zero-shot vs fine-tuned.

Decodes audio via soundfile on raw bytes (avoids the broken torchcodec on this box),
runs both whisper-medium (zero-shot) and our fine-tune, computes per-clip WER/CER, and
writes a CSV sorted by fine-tuned WER (worst first) for the analysis app.
"""
import csv, io, time
from pathlib import Path
import numpy as np
import torch, jiwer, soundfile as sf
from datasets import load_dataset, Audio
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.models.whisper.english_normalizer import BasicTextNormalizer

HERE = Path(__file__).resolve().parent
CACHE = str(HERE / "hf_cache")
RID = "kirandevraj/supreme-court-hearings-asr"
NORM = BasicTextNormalizer()
FT = str(HERE / "outputs" / "whisper-medium-hybrid-full")
ZS = "openai/whisper-medium"
OUT = HERE / "analysis" / "test_error_analysis.csv"


def err(ref, hyp):
    r, h = NORM(ref), NORM(hyp)
    if not r.strip():
        return None, None
    return round(100 * jiwer.wer(r, h), 1), round(100 * jiwer.cer(r, h), 1)


@torch.no_grad()
def transcribe_all(model, proc, arrays, bs=16):
    hyps = []
    for i in range(0, len(arrays), bs):
        feats = proc(arrays[i:i + bs], sampling_rate=16000, return_tensors="pt").input_features
        feats = feats.to(model.device, model.dtype)
        ids = model.generate(feats, language="en", task="transcribe", max_new_tokens=225)
        hyps += proc.batch_decode(ids, skip_special_tokens=True)
        print(f"    {min(i+bs, len(arrays))}/{len(arrays)}", end="\r", flush=True)
    return hyps


def main():
    OUT.parent.mkdir(exist_ok=True)
    ds = load_dataset(RID, split="test", cache_dir=CACHE).cast_column("audio", Audio(decode=False))
    n = ds.num_rows
    print(f"decoding {n} clips via soundfile…", flush=True)
    arrays, meta = [], []
    for i in range(n):
        r = ds[i]
        a, _ = sf.read(io.BytesIO(r["audio"]["bytes"]))
        arrays.append(np.asarray(a, dtype="float32"))
        meta.append({"row": i, "clip": r["clip"], "hearing_id": r["hearing_id"],
                     "duration": r["duration"], "winner": r["winner"], "ref": r["text"]})

    rows = []
    for tag, path in [("ft", FT), ("zs", ZS)]:
        print(f"\n{tag}: {path}", flush=True)
        proc = WhisperProcessor.from_pretrained(path, language="English", task="transcribe")
        model = WhisperForConditionalGeneration.from_pretrained(path, torch_dtype=torch.float16).to("cuda").eval()
        t0 = time.time()
        hyps = transcribe_all(model, proc, arrays)
        print(f"  done in {time.time()-t0:.0f}s", flush=True)
        for m, h in zip(meta, hyps):
            w, c = err(m["ref"], h)
            m[f"hyp_{tag}"], m[f"wer_{tag}"], m[f"cer_{tag}"] = h.strip(), w, c
        del model
        torch.cuda.empty_cache()

    meta.sort(key=lambda m: (m.get("wer_ft") is None, -(m.get("wer_ft") or 0)))
    cols = ["row", "clip", "hearing_id", "winner", "duration", "wer_ft", "cer_ft",
            "wer_zs", "cer_zs", "ref", "hyp_ft", "hyp_zs"]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(meta)
    print(f"\nwrote {len(meta)} rows -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
