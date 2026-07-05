#!/usr/bin/env python3
"""Fine-tune Whisper on the *hybrid* Supreme-Court ASR dataset, loaded from the HF Hub.

Data comes straight from `kirandevraj/supreme-court-hearings-asr` (train / validation),
cached under hf_cache. Audio is already 16 kHz mono in the dataset.

LoRA (default) trains ~1% of params and fits a 24 GB 4090; --full does a full fine-tune.
The result is push-ready: pass --push_to <repo_id> to publish the adapter + processor.

Examples:
  python3 train_hybrid.py --base openai/whisper-medium
  python3 train_hybrid.py --limit 100 --steps 12          # smoke test
  python3 train_hybrid.py --base openai/whisper-medium --push_to kirandevraj/whisper-medium-scotus-hybrid
"""
import argparse, time
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import torch, jiwer
from datasets import load_dataset
from transformers import (WhisperForConditionalGeneration, WhisperProcessor,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback)
from transformers.models.whisper.english_normalizer import BasicTextNormalizer
from peft import LoraConfig, get_peft_model

HERE = Path(__file__).resolve().parent
CACHE = str(HERE / "hf_cache")
RID = "kirandevraj/supreme-court-hearings-asr"
NORM = BasicTextNormalizer()


class ProgressFile(TrainerCallback):
    """Human-watchable progress file (watch -n5 cat logs/progress.txt)."""
    def __init__(self, path, total, baseline, tag=""):
        self.path, self.total, self.baseline, self.t0 = Path(path), total, baseline, time.time()
        self.tag, self.last, self.hist = tag, "starting…", []

    def _write(self, step):
        el = time.time() - self.t0
        eta = (el / step * (self.total - step)) if step else 0
        lines = [f"=== {self.tag} hybrid fine-tune ===",
                 f"step {step}/{self.total}  ({100*step/max(1,self.total):.0f}%)   "
                 f"elapsed {el/60:.1f}m  eta {eta/60:.1f}m",
                 f"latest: {self.last}", "",
                 f"baseline WER/CER : {self.baseline}",
                 "validation (lower is better):"]
        lines += [f"  step {s:>4}:  WER {w:5.2f}%   CER {c:5.2f}%" for s, w, c in self.hist] or ["  (first eval pending…)"]
        self.path.write_text("\n".join(lines) + "\n")

    def on_log(self, args, state, control, logs=None, **kw):
        if logs and "loss" in logs:
            self.last = f"loss {logs['loss']:.3f}  lr {logs.get('learning_rate',0):.2e}"
            self._write(state.global_step)

    def on_evaluate(self, args, state, control, metrics=None, **kw):
        if metrics and "eval_wer" in metrics:
            self.hist.append((state.global_step, metrics["eval_wer"], metrics["eval_cer"]))
            self._write(state.global_step)


class ASRDataset(torch.utils.data.Dataset):
    """Wrap an HF split: decode audio (already 16 kHz) -> log-mel; tokenize text."""
    def __init__(self, hfds, processor):
        self.ds, self.p = hfds, processor

    def __len__(self):
        return self.ds.num_rows

    def __getitem__(self, i):
        r = self.ds[i]
        a = np.asarray(r["audio"]["array"], dtype="float32")
        feat = self.p.feature_extractor(a, sampling_rate=16000).input_features[0]
        labels = self.p.tokenizer(r["text"]).input_ids
        return {"input_features": feat, "labels": labels}


@dataclass
class Collator:
    processor: object

    def __call__(self, feats):
        batch = self.processor.feature_extractor.pad(
            [{"input_features": f["input_features"]} for f in feats], return_tensors="pt")
        lb = self.processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in feats], return_tensors="pt")
        labels = lb["input_ids"].masked_fill(lb.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="openai/whisper-medium")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--full", action="store_true", help="full fine-tune (no LoRA)")
    ap.add_argument("--eval_steps", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0, help="cap train rows (smoke test)")
    ap.add_argument("--val_limit", type=int, default=600, help="val rows used for checkpoint selection")
    ap.add_argument("--baseline", default="12.8 / 7.4  (zero-shot whisper-medium, held-out test)")
    ap.add_argument("--out", default=str(HERE / "outputs" / "whisper-medium-hybrid-lora"))
    ap.add_argument("--push_to", default="", help="HF repo id to push the trained model to")
    ap.add_argument("--private", action="store_true", help="push as a private repo")
    args = ap.parse_args()

    # full fine-tune needs a much lower LR than LoRA; auto-lower if left at the LoRA default
    if args.full and args.lr == 1e-3:
        args.lr = 1e-5
        print(f"[full fine-tune] lowering lr to {args.lr} (LoRA default is too high for full FT)", flush=True)

    proc = WhisperProcessor.from_pretrained(args.base, language="English", task="transcribe")
    tok = proc.tokenizer

    print(f"loading {RID} (train/validation) from cache…", flush=True)
    dd = load_dataset(RID, cache_dir=CACHE)
    tr = dd["train"]
    va = dd["validation"]
    if args.limit:
        tr = tr.select(range(min(args.limit, tr.num_rows)))
    if args.val_limit:
        va = va.select(range(min(args.val_limit, va.num_rows)))
    train_ds, val_ds = ASRDataset(tr, proc), ASRDataset(va, proc)
    print(f"train {tr.num_rows} | val {va.num_rows}", flush=True)

    model = WhisperForConditionalGeneration.from_pretrained(args.base)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.generation_config.language = "en"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    if args.full:
        n = sum(p.numel() for p in model.parameters())
        print(f"FULL fine-tune: all {n:,} params trainable", flush=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=32, lora_alpha=64, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, bias="none"))
        model.print_trainable_parameters()

    def compute_metrics(p):
        lab = np.where(p.label_ids == -100, tok.pad_token_id, p.label_ids)
        ps = [NORM(x) for x in tok.batch_decode(p.predictions, skip_special_tokens=True)]
        ls = [NORM(x) for x in tok.batch_decode(lab, skip_special_tokens=True)]
        pairs = [(a, b) for a, b in zip(ps, ls) if b.strip()]
        wer = 100 * jiwer.wer([b for _, b in pairs], [a for a, _ in pairs])
        cer = 100 * jiwer.cer([b for _, b in pairs], [a for a, _ in pairs])
        return {"wer": round(wer, 2), "cer": round(cer, 2)}

    targs = Seq2SeqTrainingArguments(
        output_dir=args.out, per_device_train_batch_size=args.bs, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, warmup_steps=50, max_steps=args.steps, bf16=True,
        eval_strategy="steps", eval_steps=args.eval_steps, save_steps=args.eval_steps,
        save_total_limit=2, per_device_eval_batch_size=16, predict_with_generate=True,
        generation_max_length=225, logging_steps=50, report_to="none",
        remove_unused_columns=False, label_names=["labels"], load_best_model_at_end=True,
        metric_for_best_model="wer", greater_is_better=False, dataloader_num_workers=4,
        gradient_checkpointing=args.full,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.full else None)

    trainer = Seq2SeqTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                             data_collator=Collator(proc), compute_metrics=compute_metrics,
                             processing_class=proc.feature_extractor,
                             callbacks=[ProgressFile(HERE / "logs" / "progress.txt", args.steps,
                                                     args.baseline, tag=args.base.split("/")[-1])])
    model.config.use_cache = False
    trainer.train()
    trainer.save_model(args.out)
    proc.save_pretrained(args.out)
    print("FINAL val:", trainer.evaluate(), flush=True)
    print(f"saved -> {args.out}", flush=True)

    if args.push_to:
        print(f"pushing to hub -> {args.push_to} (private={args.private})", flush=True)
        model.push_to_hub(args.push_to, private=args.private)
        proc.push_to_hub(args.push_to, private=args.private)
        print("pushed.", flush=True)


if __name__ == "__main__":
    main()
