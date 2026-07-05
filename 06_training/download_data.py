#!/usr/bin/env python3
"""Download the hybrid ASR dataset from the HuggingFace Hub into this folder's cache.

Caches parquet (audio stays encoded) under hf_cache so training can
decode on the fly. Run once; subsequent load_dataset calls hit the cache.
"""
from pathlib import Path
from datasets import load_dataset

HERE = Path(__file__).resolve().parent
CACHE = str(HERE / "hf_cache")
RID = "kirandevraj/supreme-court-hearings-asr"

if __name__ == "__main__":
    print(f"downloading {RID} -> {CACHE}", flush=True)
    ds = load_dataset(RID, cache_dir=CACHE)          # default config: train/validation/test
    for split, d in ds.items():
        print(f"  {split:12} {d.num_rows:>7} clips  cols={d.column_names}", flush=True)
    gold = load_dataset(RID, "gold", cache_dir=CACHE)
    for split, d in gold.items():
        print(f"  gold/{split:7} {d.num_rows:>7} clips", flush=True)
    print("DONE", flush=True)
