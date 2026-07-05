#!/usr/bin/env python3
"""Shared helpers used across the numbered stages (numbered dirs can't be imported,
so all cross-stage logic lives here)."""
import re
import numpy as np

from config import AUDIO_DIR, SR, START_PHRASE

AUDIO_EXTS = (".mp3", ".wav", ".m4a", ".flac", ".ogg")


# ---------------- transcript units ----------------
def _wc_align(s):
    return len(re.findall(r"[a-z]+", (s.get("align_text") or "").lower()))


def build_units(sentences, min_words=2, same_speaker_only=True):
    """Group cleaned sentences into alignment units (merge very short ones into a
    same-speaker neighbour so the aligner has enough acoustic context)."""
    units = []
    for si, s in enumerate(sentences):
        sp = s.get("speaker"); nw = _wc_align(s)
        prev = units[-1] if units else None
        same = prev is not None and (not same_speaker_only or prev["speaker"] == sp)
        if nw <= min_words and same:
            prev["sent_idxs"].append(si); prev["words"] += nw
        elif same and prev["words"] <= min_words:
            prev["sent_idxs"].append(si); prev["words"] += nw
        else:
            units.append({"speaker": sp, "sent_idxs": [si], "words": nw})
    out = []
    for ui, u in enumerate(units):
        ss = [sentences[i] for i in u["sent_idxs"]]
        out.append({"idx": ui, "sent_idxs": u["sent_idxs"], "speaker": u["speaker"],
                    "ref_text": " ".join(x["ref_text"] for x in ss).strip(),
                    "align_text": " ".join(x["align_text"] for x in ss).strip(),
                    "n_sents": len(ss), "merged": len(ss) > 1})
    return out


def build_units_for(hid, doc, min_words=2):
    """build_units, but for files in START_PHRASE drop the un-spoken preamble so BOTH
    aligners align the same (idx-matched) units."""
    units = build_units(doc["sentences"], min_words=min_words)
    ph = START_PHRASE.get(hid)
    if ph:
        ph = ph.lower()
        u0 = next((i for i, u in enumerate(units) if ph in u["ref_text"].lower()), None)
        if u0 is not None:
            units = units[u0:]
    return units


def word_count(t):
    return len(re.findall(r"[A-Za-z0-9']+", t))


def case_of(hid):
    return re.match(r"([0-9]+)", hid).group(1)


# ---------------- audio ----------------
def find_audio(hid):
    for ext in AUDIO_EXTS:
        p = AUDIO_DIR / f"{hid}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"no audio for {hid} in {AUDIO_DIR}")


def load_audio(hid):
    import torchaudio
    wav, sr = torchaudio.load(str(find_audio(hid)))
    if wav.size(0) > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    return wav.squeeze(0).numpy().astype("float32")


# ---------------- chunking to <=28 s at pauses ----------------
MAX, PAUSE, GAP_CUT, MIN_DUR = 28.0, 0.3, 2.0, 0.35


def split_at_pauses(words):
    def dur(ix): return words[ix[-1]][2] - words[ix[0]][1]
    phrases, cur = [], [0]
    for k in range(1, len(words)):
        if words[k][1] - words[k - 1][2] > PAUSE:
            phrases.append(cur); cur = []
        cur.append(k)
    phrases.append(cur)
    chunks, cur = [], []
    for ph in phrases:
        gap = words[ph[0]][1] - words[cur[-1]][2] if cur else 0
        if cur and (gap > GAP_CUT or dur(cur + ph) > MAX):
            chunks.append(cur); cur = []
        cur = cur + ph
        while dur(cur) > MAX:
            cut = words[cur[0]][1] + MAX
            i = next((n for n, k in enumerate(cur) if words[k][2] > cut), len(cur))
            i = max(1, i); chunks.append(cur[:i]); cur = cur[i:]
    if cur:
        chunks.append(cur)
    return chunks


def chunk_unit(u):
    """[(start, end, text), ...] all <=MAX for one aligned unit (word-times required for long ones)."""
    import math
    d = u["end"] - u["start"]
    if d <= MAX:
        return [(u["start"], u["end"], u["ref_text"])]
    ref = u["ref_text"].split(); words = u.get("words")
    if not words or len(words) < 4:
        n = math.ceil(d / MAX); out = []
        for k in range(n):
            s = u["start"] + k * d / n; e = u["start"] + (k + 1) * d / n
            i0, i1 = round(k / n * len(ref)), round((k + 1) / n * len(ref))
            out.append((round(s, 2), round(e, 2), " ".join(ref[i0:i1])))
        return out
    N = len(words); out = []
    for ix in split_at_pauses(words):
        s, e = words[ix[0]][1], words[ix[-1]][2]
        i0, i1 = round(ix[0] / N * len(ref)), round((ix[-1] + 1) / N * len(ref))
        txt = " ".join(ref[i0:i1]) or " ".join(words[k][0] for k in ix)
        out.append((round(s, 2), round(e, 2), txt))
    return out


# ---------------- RMS silence (empty-audio cleaning) ----------------
FRAME, HOP = int(0.025 * SR), int(0.010 * SR)
SIL_RMS, FLAG_SIL_FRAC, FLAG_GAP_S, DROP_SIL_FRAC = 0.006, 0.5, 3.0, 0.85


def _frame_rms(x):
    if len(x) < FRAME:
        return np.array([np.sqrt(np.mean(x ** 2) + 1e-12)])
    n = 1 + (len(x) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    return np.sqrt(np.mean(x[idx] ** 2, axis=1) + 1e-12)


def silence_stats(x):
    r = _frame_rms(x); sil = r < SIL_RMS
    longest = cur = 0
    for s in sil:
        cur = cur + 1 if s else 0; longest = max(longest, cur)
    return float(sil.mean()), longest * HOP / SR


def speech_bounds(x):
    r = _frame_rms(x); v = np.where(r >= SIL_RMS)[0]
    return None if len(v) == 0 else (v[0] * HOP, min(len(x), v[-1] * HOP + FRAME))


# ---------------- whisper timing / triton-3.4 workaround ----------------
def patch_whisper_median_filter():
    """whisper's CUDA median_filter uses the old triton API (breaks on triton>=3.4); force CPU."""
    import whisper.timing
    _orig = whisper.timing.median_filter
    def _cpu(x, w): return _orig(x.detach().cpu(), w).to(x.device)
    whisper.timing.median_filter = _cpu
    try:
        import stable_whisper.timing as st
        st.median_filter = _cpu
    except Exception:
        pass
