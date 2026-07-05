# 06 · Training & evaluation

Fine-tunes Whisper on the hybrid dataset (from stage 05, published to the Hub) and evaluates it.
All scripts load the dataset straight from `kirandevraj/supreme-court-hearings-asr` and use
`__file__`-relative paths, so they run from this folder as-is (they create `hf_cache/`,
`outputs/`, `logs/`, `analysis/` here on first run).

## Scripts

| Script | What it does |
|--------|--------------|
| `download_data.py` | Pull the dataset (train/validation/test + gold) from the Hub into `hf_cache/`. |
| `train_hybrid.py` | **Full fine-tune** of `whisper-medium` on the train split (lr 1e-5, eff. batch 16, 3000 steps, bf16 + grad-checkpointing; best checkpoint by val WER). `--full` for full FT, `--push_to <repo>` to publish. |
| `eval_hybrid.py` | WER/CER on the held-out **test** and **gold** sets (`jiwer` + `BasicTextNormalizer`, English decode). |
| `gen_error_csv.py` | Per-clip error analysis on the test split (zero-shot vs fine-tuned), sorted worst-first. |

## Run

Everything, fail-fast and logged:

```bash
./run_train.sh                 # download -> train -> eval (zero-shot + fine-tuned) -> error CSV
BASE=openai/whisper-small ./run_train.sh   # smaller base
```

Or step by step:

```bash
python3 download_data.py
python3 train_hybrid.py --base openai/whisper-medium --full            # ~1 h on a 4090
python3 eval_hybrid.py  --model outputs/whisper-medium-hybrid-full --tag finetuned
python3 eval_hybrid.py  --model openai/whisper-medium                  --tag zeroshot
python3 gen_error_csv.py
```

The model is **not** pushed by default; add `--push_to <repo>` to `train_hybrid.py` to publish it.

## Results (whisper-medium, full fine-tune)

| Eval set | zero-shot | fine-tuned |
|----------|:---------:|:----------:|
| Held-out test (3,799) | 12.6 / 7.2 | **9.2 / 5.2** |
| Human-verified gold (109) | 25.0 / 18.1 | **14.6 / 10.3** |

*(WER / CER.)* Model: <https://huggingface.co/kirandevraj/whisper-medium-supreme-court-hybrid>

## Outputs in this folder

- `analysis/test_error_analysis.csv` — per-clip test predictions + WER/CER (zero-shot vs fine-tuned).
- `logs/eval_results.json` — aggregate test/gold WER/CER.
- `logs/train.log`, `logs/progress.txt` — training run + validation curve.
- `logs/eval.log`, `logs/error_csv.log`, `logs/download.log` — run logs.
