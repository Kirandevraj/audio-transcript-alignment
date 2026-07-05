#!/usr/bin/env python3
"""Central config for the hybrid (best-of-both) dataset pipeline.
Edit PDF_DIR and AUDIO_DIR to point at your data; everything else derives from OUTPUT.
"""
from pathlib import Path

# ===================== EDIT THESE TWO =====================
PDF_DIR   = Path("/mnt/ssd_scratch/githubs/assignment/transcripts")   # <hearing_id>.pdf
AUDIO_DIR = Path("/mnt/ssd_scratch/githubs/assignment/audio")         # <hearing_id>.mp3 / .wav
# =========================================================

ROOT   = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"

CLEAN_DIR   = OUTPUT / "clean_transcripts"     # 01 · text extraction
ANCHOR_DIR  = OUTPUT / "anchors"               # 02 · cached faster-whisper anchors (long files)
MMS_DIR     = OUTPUT / "mms_align"             # 02 · MMS/CTC alignment
WH_DIR      = OUTPUT / "whisper_align"         # 03 · raw Whisper alignment
WH_PAD_DIR  = OUTPUT / "whisper_align_padded"  # 03 · + capped end-padding
BOB_DIR     = OUTPUT / "best_of_both"          # 04 · chosen boundary + CER
DATASET_DIR = OUTPUT / "dataset"               # 05 · final dataset (train/val/test.json)
CLIPS_DIR   = DATASET_DIR / "clips"            # 05 · extracted 16 kHz clips + metadata.csv

SR = 16000

# ---- model + threshold knobs ----
WHISPER_ALIGN_MODEL = "large-v3"               # 03 · stable-ts forced-alignment model
JUDGE_MODEL = "openai/whisper-medium"          # 04 · independent CER judge (numbers+punctuation)
PAD = 0.15                                     # 03 · end-padding seconds (capped at next sentence)
CER_THRESHOLD = 50                             # 04/05 · drop sentences where BOTH alignments CER > this

# ---- per-file: hearings whose audio starts partway through the transcript ----
# (un-spoken [NO LIVE FEED] preamble) -> align only from the given phrase onward.
START_PHRASE = {
    "90121999_2024-03-14": "carry away minerals other than the said minerals",
}
