#!/usr/bin/env python3
"""Evaluate a Whisper model on the hybrid test split and the gold set (from HF cache).

WER/CER via jiwer with Whisper's BasicTextNormalizer on both sides; decoding forced to
English. Prints one line per (model, split) and appends to a results JSON.

Usage:
  python3 eval_hybrid.py --model openai/whisper-medium --tag zeroshot
  python3 eval_hybrid.py --model outputs/whisper-medium-hybrid-full --tag finetuned
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch, jiwer
from datasets import load_dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.models.whisper.english_normalizer import BasicTextNormalizer

HERE = Path(__file__).resolve().parent
CACHE = str(HERE / "hf_cache")
RID = "kirandevraj/supreme-court-hearings-asr"
NORM = BasicTextNormalizer()


def load_split(name):
    if name == "test":
        return load_dataset(RID, cache_dir=CACHE)["test"]
    if name == "gold":
        return load_dataset(RID, "gold", cache_dir=CACHE)["test"]
    raise ValueError(name)


@torch.no_grad()
def evaluate(model, proc, ds, bs=16):
    refs, hyps = [], []
    for i in range(0, ds.num_rows, bs):
        rows = ds[i:i + bs]
        audios = [np.asarray(a["array"], dtype="float32") for a in rows["audio"]]
        feats = proc(audios, sampling_rate=16000, return_tensors="pt").input_features
        feats = feats.to(model.device, model.dtype)
        ids = model.generate(feats, language="en", task="transcribe", max_new_tokens=225)
        hyps += proc.batch_decode(ids, skip_special_tokens=True)
        refs += rows["text"]
        print(f"    {min(i+bs, ds.num_rows)}/{ds.num_rows}", end="\r", flush=True)
    pairs = [(NORM(h), NORM(r)) for h, r in zip(hyps, refs) if NORM(r).strip()]
    wer = 100 * jiwer.wer([r for _, r in pairs], [h for h, _ in pairs])
    cer = 100 * jiwer.cer([r for _, r in pairs], [h for h, _ in pairs])
    return round(wer, 2), round(cer, 2), len(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="label for the results file (e.g. zeroshot / finetuned)")
    ap.add_argument("--splits", nargs="+", default=["test", "gold"])
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--out", default=str(HERE / "logs" / "eval_results.json"))
    args = ap.parse_args()

    proc = WhisperProcessor.from_pretrained(args.model, language="English", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.float16).to("cuda").eval()

    out = Path(args.out)
    results = json.loads(out.read_text()) if out.exists() else {}
    for split in args.splits:
        ds = load_split(split)
        t0 = time.time()
        wer, cer, n = evaluate(model, proc, ds, args.bs)
        print(f"  {args.tag:10} {split:5} (n={n})  WER {wer:5.2f}  CER {cer:5.2f}   [{time.time()-t0:.0f}s]")
        results.setdefault(args.tag, {})[split] = {"model": args.model, "n": n, "wer": wer, "cer": cer}
        out.write_text(json.dumps(results, indent=2))
    print("saved ->", out)


if __name__ == "__main__":
    main()
