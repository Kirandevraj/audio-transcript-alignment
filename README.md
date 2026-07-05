# Audio-transcript forced-alignment pipeline

Turns long recordings + their (untimed) transcripts into a **training-ready ASR dataset** by
recovering sentence-level timing with **best-of-both forced alignment**: every sentence is aligned
**twice** (MMS/CTC and Whisper), and an independent judge (whisper-medium) keeps whichever
boundary's audio best matches the reference - then it filters, chunks, and splits. A final stage
fine-tunes and evaluates Whisper on the result.

The method is domain-agnostic; the concrete run here produced:

- **Dataset:** [`kirandevraj/supreme-court-hearings-asr`](https://huggingface.co/datasets/kirandevraj/supreme-court-hearings-asr) - 46.9 h, 30,187 clips
- **Fine-tuned model:** [`kirandevraj/whisper-medium-supreme-court-hybrid`](https://huggingface.co/kirandevraj/whisper-medium-supreme-court-hybrid)
- **Report / write-up:** [kirandevraj.github.io/audio-transcript-alignment](https://kirandevraj.github.io/audio-transcript-alignment/)

## Quick start
Edit the two input paths in [`config.py`](config.py), then build the dataset and train:
```bash
bash run_all.sh                 # 01→05: PDF/audio  ->  aligned, chunked, split dataset
bash 06_training/run_train.sh   # 06:    download from Hub -> full fine-tune -> eval (test + gold)
```
Dataset lands under `outputs/dataset/{train,val,test}.json` + `outputs/clips/metadata.csv`
(HF `audiofolder`). A self-contained write-up is in [`docs/index.html`](docs/index.html).

## Stages
```
config.py          # ← set PDF_DIR / AUDIO_DIR + model/threshold knobs
common.py          # shared helpers (unit-building, audio, chunking, silence)
run_all.sh         # orchestrates 01→05 (fail-fast, timed, logged to logs/)

01_text_extraction/   clean_transcripts.py   PDF -> cleaned, sentence-segmented JSON
02_mms_alignment/     align_mms.py           MMS_FA CTC forced align (+ long-file anchoring)
03_whisper_alignment/ align_whisper.py       Whisper large-v3 forced align (stable-ts)
                      pad_whisper.py          capped end-padding (fixes early word-cut)
04_best_of_both/      best_of_both.py         whisper-medium CER judge -> keep lower-CER boundary
05_build_dataset/     build_dataset.py        drop min_cer>50 + silence clean + chunk <=28s + split
                      postchunk_filter.py     re-judge each chunk, drop test CER>50, flag `chunked`
                      splits.json             hearing_id -> train/val/test (by case)
06_training/          run_train.sh            download -> full fine-tune whisper-medium -> eval
                      train_hybrid.py         full FT on the train split (lr 1e-5, ~2 epochs)
                      eval_hybrid.py          WER/CER on held-out test + human-verified gold
                      gen_error_csv.py        per-clip error analysis (zero-shot vs fine-tuned)

docs/                 index.html              self-contained write-up (browser / GitHub Pages)
notebooks/            generate_error_analysis.ipynb
                                              reproduces the per-clip error CSV, loading the
                                              dataset AND model straight from the Hub
```

## How the alignment works
1. **Two alignments** per sentence: MMS (CTC + `<star>`, tight acoustic offsets) and Whisper
   (cross-attention, digit/punctuation-aware). Both consume the **same units** (idx-matched).
2. **Judge**: each sentence is cut both ways, transcribed by **whisper-medium** (independent of
   both aligners, keeps numbers+punctuation), and the **lower-CER boundary wins** (~88% MMS / 12% Whisper).
3. **Filter**: sentences where *both* alignments fail (`min_cer > 50`) are dropped as misaligned.
4. **Silence clean** (RMS) → **chunk to ≤28 s** at pauses → **by-case split** (no leakage).
5. **Post-chunk re-filter**: the stage-04 CER filter is per *sentence*; chunking can still mis-cut a
   short tail of a long sentence, so each *chunk* is re-judged and those over CER 50 are dropped
   (test set), and every clip is flagged `chunked`.

## Training results (stage 06)
Full fine-tune of `whisper-medium` on the train split, evaluated zero-shot vs fine-tuned:

| Model | Held-out test (3,799) | Human-verified gold (109) |
|-------|:---------------------:|:-------------------------:|
| zero-shot | 12.6 / 7.2 | 25.0 / 18.1 |
| **fine-tuned** | **9.2 / 5.2** | **14.6 / 10.3** |

*(WER / CER; Whisper `BasicTextNormalizer` + `jiwer`.)* See `06_training/logs/eval_results.json`
and `06_training/analysis/test_error_analysis.csv`.

### The "starts partway through the PDF" case
Some recordings open with un-spoken preamble (e.g. `[NO LIVE FEED]`, recording started late). List
them in `config.START_PHRASE` (`id -> phrase`); **both** aligners then drop everything before that
phrase, so their unit indices stay matched. Example already set:
```python
START_PHRASE = {"90121999_2024-03-14": "carry away minerals other than the said minerals"}
```

## Knobs (`config.py`)
- `WHISPER_ALIGN_MODEL` (`large-v3`), `JUDGE_MODEL` (`openai/whisper-medium`)
- `PAD` (0.15 s end-padding), `CER_THRESHOLD` (50 - drop both-failed above this)

## Requirements
`torch` (cu-matched to your driver), `torchaudio`, `transformers`, `peft`, `datasets`,
`stable-ts`, `openai-whisper`, `faster-whisper`, `jiwer`, `soundfile`, `pysbd`,
`pdftotext` (poppler). GPU recommended.
