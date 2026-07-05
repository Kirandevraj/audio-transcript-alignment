#!/usr/bin/env python3
"""02 · MMS/CTC forced alignment of the reference transcript to audio.

torchaudio MMS_FA CTC forced-align with the <star> token. Long files use faster-whisper
anchors + ~40 s windowing (bounded memory). Files in config.START_PHRASE are trimmed to
their real audio start (un-spoken [NO LIVE FEED] preamble dropped) so idxs match Whisper.

Input : config.CLEAN_DIR/<id>.json + audio     Output: config.MMS_DIR/<id>.json
Run   : python 02_mms_alignment/align_mms.py <hearing_id>   (or no args = all)
"""
import bisect, difflib, json, re, sys
from pathlib import Path
import torch, torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CLEAN_DIR, MMS_DIR, ANCHOR_DIR
from common import build_units_for, find_audio

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WHOLE_LIMIT_S, WIN_S = 900, 40
bundle = torchaudio.pipelines.MMS_FA
SR = bundle.sample_rate


def load_audio(hid):
    wav, sr = torchaudio.load(str(find_audio(hid)))
    if wav.size(0) > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    return wav


def emissions(model, wav, chunk_s=20):
    step = chunk_s * SR; embs = []
    with torch.inference_mode():
        for i in range(0, wav.size(1), step):
            emb, _ = model(wav[:, i:i + step].to(DEVICE)); embs.append(emb.cpu())
    return torch.cat(embs, dim=1)


def build_words(units):
    words, owner = [], []
    for ui, u in enumerate(units):
        for w in re.findall(r"[a-z]+", u["align_text"].lower()):
            words.append(w); owner.append(ui)
    return words, owner


def align_span(seg_wav, words, model, aligner, tokenizer, use_star):
    if not words:
        return []
    emb = emissions(model, seg_wav); spf = seg_wav.size(1) / emb.size(1) / SR
    if use_star:
        seq, real = ["*"], [False]
        for w in words:
            seq += [w, "*"]; real += [True, False]
    else:
        seq, real = list(words), [True] * len(words)
    with torch.inference_mode():
        token_spans = aligner(emb[0], tokenizer(seq))
    out = []
    for sp, is_real in zip(token_spans, real):
        if not is_real:
            continue
        score = sum(s.score * len(s) for s in sp) / sum(len(s) for s in sp)
        out.append((sp[0].start * spf, sp[-1].end * spf, score))
    return out


def whisper_hypothesis(wav, hid):
    cache = ANCHOR_DIR / f"{hid}.json"
    if cache.exists():
        return json.loads(cache.read_text())["hyp"]
    from faster_whisper import WhisperModel
    wm = WhisperModel("large-v3", device=DEVICE, compute_type="float16")
    segs, _ = wm.transcribe(wav.squeeze(0).numpy(), language="en", beam_size=1,
                            word_timestamps=True, vad_filter=True)
    hyp = [[re.sub(r"[^a-z]", "", w.word.lower()), round(w.start, 3)]
           for s in segs for w in (s.words or []) if re.sub(r"[^a-z]", "", w.word.lower())]
    ANCHOR_DIR.mkdir(parents=True, exist_ok=True); cache.write_text(json.dumps({"hyp": hyp}))
    return hyp


def whisper_anchor_times(wav, words, hid):
    hyp = whisper_hypothesis(wav, hid)
    sm = difflib.SequenceMatcher(a=words, b=[h[0] for h in hyp], autojunk=False)
    known = {}
    for a0, b0, n in sm.get_matching_blocks():
        for k in range(n):
            known[a0 + k] = hyp[b0 + k][1]
    if not known:
        raise RuntimeError("no anchor matches")
    idxs = sorted(known); tims = [known[i] for i in idxs]

    def t_of(i):
        if i in known:
            return known[i]
        p = bisect.bisect_left(idxs, i)
        if p == 0: return tims[0]
        if p >= len(idxs): return tims[-1]
        i0, i1, t0, t1 = idxs[p - 1], idxs[p], tims[p - 1], tims[p]
        return t0 + (t1 - t0) * (i - i0) / (i1 - i0)
    return [t_of(i) for i in range(len(words))], len(known)


def _align_window(wav, words, lo, hi, rt, dur, model, aligner, tokenizer, out, depth=0):
    a = max(0.0, rt[lo] - 0.3); b = min(dur, (rt[hi] if hi < len(words) else dur) + 0.8)
    try:
        spans = align_span(wav[:, int(a * SR):int(b * SR)], words[lo:hi], model, aligner, tokenizer, True)
        for k, (t0, t1, sc) in enumerate(spans):
            out[lo + k] = (t0 + a, t1 + a, sc)
    except RuntimeError as e:
        if "too long" in str(e).lower() and hi - lo > 1 and depth < 16:
            mid = (lo + hi) // 2
            _align_window(wav, words, lo, mid, rt, dur, model, aligner, tokenizer, out, depth + 1)
            _align_window(wav, words, mid, hi, rt, dur, model, aligner, tokenizer, out, depth + 1)


def align_long(wav, words, model, aligner, tokenizer, hid):
    dur = wav.size(1) / SR; rt, na = whisper_anchor_times(wav, words, hid)
    print(f"   anchored {na}/{len(words)} words", flush=True)
    out = [None] * len(words); i = 0
    while i < len(words):
        j = i + 1
        while j < len(words) and rt[j] - rt[i] < WIN_S and (j - i) < 150:
            j += 1
        _align_window(wav, words, i, j, rt, dur, model, aligner, tokenizer, out); i = j
    return out


def align_hearing(hid, model, aligner, tokenizer):
    doc = json.loads((CLEAN_DIR / f"{hid}.json").read_text())
    units = build_units_for(hid, doc)
    wav = load_audio(hid); dur = wav.size(1) / SR
    words, owner = build_words(units)
    if dur > WHOLE_LIMIT_S:
        wt = align_long(wav, words, model, aligner, tokenizer, hid)
    else:
        wt = align_span(wav, words, model, aligner, tokenizer, True)
    by_unit = {}
    for k in range(len(words)):
        if wt[k]:
            by_unit.setdefault(owner[k], []).append(k)
    aligned = []
    for ui, u in enumerate(units):
        ks = by_unit.get(ui)
        if not ks:
            continue
        w = [wt[k] for k in ks]
        aligned.append({"idx": u["idx"], "sent_idxs": u["sent_idxs"], "start": round(w[0][0], 2),
                        "end": round(w[-1][1], 2), "score": round(sum(x[2] for x in w) / len(w), 3),
                        "ref_text": u["ref_text"], "speaker": u.get("speaker"), "merged": u["merged"],
                        "words": [[words[k], round(wt[k][0], 2), round(wt[k][1], 2)] for k in ks]})
    MMS_DIR.mkdir(parents=True, exist_ok=True)
    (MMS_DIR / f"{hid}.json").write_text(json.dumps(aligned, indent=2, ensure_ascii=False))
    print(f"[{hid}] {dur/60:.0f}min -> {len(aligned)} units aligned", flush=True)


def main():
    ids = sys.argv[1:] or [p.stem for p in sorted(CLEAN_DIR.glob("*.json"))]
    model = bundle.get_model(with_star=True).to(DEVICE)
    aligner, tokenizer = bundle.get_aligner(), bundle.get_tokenizer()
    for hid in ids:
        align_hearing(hid, model, aligner, tokenizer)


if __name__ == "__main__":
    main()
