#!/usr/bin/env python3
"""01 · Extract + clean the hearing transcript PDFs into per-hearing JSON.

pdftotext -layout (no OCR) -> drop cover/preamble -> strip furniture/line-numbers ->
detect ALLCAPS SPEAKER labels -> re-flow + sentence-segment (pysbd) -> split read-outs ->
strip non-spoken markers -> emit align_text (CTC vocab) + ref_text (stored label).

Input : config.PDF_DIR/<id>.pdf     Output: config.CLEAN_DIR/<id>.json
Run   : python 01_text_extraction/clean_transcripts.py [hearing_id ...]
"""
import json, re, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import PDF_DIR as TDIR, CLEAN_DIR as OUT

import pysbd
_SEG = pysbd.Segmenter(language="en", clean=False)


def resplit_quoted(sent):
    s = sent.strip()
    if len(s) < 150:
        return [sent]
    inner = re.sub(r'["“”‘’\']', ' ', s)
    inner = re.sub(r'\s+', ' ', inner).strip()
    parts = [p.strip() for p in _SEG.segment(inner) if p.strip()]
    return parts if len(parts) > 1 else [sent]


WALLCLOCK_RE = re.compile(r'\b(\d{1,2}:\d{2})\s*(AM|PM)\s*IST\b', re.I)
FOOTER_RE    = re.compile(r'^\s*Transcribed by TERES\b.*$', re.I)
FOOTER_INLINE = re.compile(r'\s*Transcribed by TERES(?:\s*transcription@teres\.ai)?\s*', re.I)
LINENO_RE    = re.compile(r'^\s*\d{1,3}\s+')
BARE_INT_RE  = re.compile(r'^\s*\d{1,3}\s*$')
SPEAKER_RE   = re.compile(r"^((?:(?:Mrs|Mr|Ms|Dr|Smt|Shri)\.?\s+)?[A-Z][A-Z .,'’\-s]{2,}?):\s*(.*)$")
BRACKET_MARKER_RE = re.compile(r'<<[^>]*>>|\[NO AUDIO\]|\[NO LIVE FEED[^\]]*\]', re.I)
FOOTER_PHRASE_RE = re.compile(r'\s*end of day.?s proceedings\.?', re.I)
NONSPOKEN_RE = re.compile(r'^(end of day.?s proceedings|proceedings? (ended|concluded)|'
                          r'court (rose|rises|adjourned)|hearing (concluded|ended|adjourned))[.\s]*$', re.I)
ENUM_RE      = re.compile(r'^\(?\s*(?:[ivxlcdm]{1,4}|[a-z]|\d{1,3})\s*\)', re.I)
ENUM_ONLY_RE = re.compile(r'^\(?\s*(?:[ivxlcdm]{1,4}|[a-z]|\d{1,3})\s*[.)]\s*$', re.I)
TERMINAL_RE  = re.compile(r'[.?!][”"\')\]]*$')


def raw_text(pdf):
    return subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True).stdout


def clean(text):
    m = WALLCLOCK_RE.search(text)
    start_wallclock = f"{m.group(1)} {m.group(2).upper()}" if m else None
    body = text[m.end():] if m else text
    kept = []
    for line in body.splitlines():
        line = line.replace("\x0c", "")
        if FOOTER_RE.match(line):
            continue
        if BARE_INT_RE.match(line):
            kept.append(""); continue
        kept.append(LINENO_RE.sub("", line).rstrip())
    return start_wallclock, "\n".join(kept)


def split_embedded_speakers(body):
    speakers = set()
    for line in body.splitlines():
        m = SPEAKER_RE.match(line.strip())
        if m:
            speakers.add(re.sub(r'\s+', ' ', m.group(1).strip()))
    if not speakers:
        return body
    alt = '|'.join(re.escape(s) for s in sorted(speakers, key=len, reverse=True))
    embedded = re.compile(r'(?<=\S)\s*(' + alt + r')\s*:\s*')
    return "\n".join(embedded.sub(lambda m: "\n" + m.group(1) + ": ", line) for line in body.splitlines())


def normalize_punct(p):
    p = BRACKET_MARKER_RE.sub(' ', p)
    p = FOOTER_PHRASE_RE.sub(' ', p)
    p = re.sub(r'\s+([,.;:?!])', r'\1', p)
    p = re.sub(r'([.?!])[.?!]+', r'\1', p)
    p = re.sub(r'([,;:])[,;:]+', r'\1', p)
    return re.sub(r'\s+', ' ', p).strip()


def postprocess_sentences(sents):
    cleaned = []
    for s in sents:
        s = re.sub(r'\s+', ' ', s).strip()
        if not s or not re.search(r'[A-Za-z0-9]', s) or NONSPOKEN_RE.match(s):
            continue
        cleaned.append(s)
    fwd, pending = [], ""
    for s in cleaned:
        if ENUM_ONLY_RE.match(s):
            pending = f"{pending} {s}".strip() if pending else s; continue
        if pending:
            s, pending = f"{pending} {s}", ""
        fwd.append(s)
    if pending:
        (fwd.append(pending) if not fwd else fwd.__setitem__(-1, f"{fwd[-1]} {pending}"))
    out = []
    for s in fwd:
        if out and (re.match(r"^[a-z]", s) or ENUM_RE.match(s) or not TERMINAL_RE.search(out[-1])):
            out[-1] = re.sub(r'\s+', ' ', f"{out[-1]} {s}").strip()
        else:
            out.append(s)
    return out


def to_turns(body):
    body = split_embedded_speakers(body)
    turns, cur = [], None
    for line in body.splitlines():
        if not line.strip():
            continue
        m = SPEAKER_RE.match(line.strip())
        if m:
            if cur:
                turns.append(cur)
            cur = {"speaker": re.sub(r'\s+', ' ', m.group(1).strip()),
                   "lines": [m.group(2).strip()] if m.group(2).strip() else []}
        elif cur is not None:
            cur["lines"].append(line.strip())
        else:
            cur = {"speaker": None, "lines": [line.strip()]}
    if cur:
        turns.append(cur)
    for t in turns:
        para = normalize_punct(FOOTER_INLINE.sub(" ", " ".join(t["lines"])))
        t["text"] = para
        t["speaker_canon"] = re.sub(r'\s+', ' ', t["speaker"].replace(".", " ")).strip() if t["speaker"] else None
        sents = []
        for s in (_SEG.segment(para) if para else []):
            sents.extend(resplit_quoted(s))
        t["sentences"] = postprocess_sentences([s.strip() for s in sents]); del t["lines"]
    return turns


def align_norm(s):
    s = re.sub(r"[^A-Z' ]+", " ", s.upper().replace("’", "'"))
    return re.sub(r"\s+", " ", s).strip()


def ref_norm(s):
    return re.sub(r"\s+", " ", s).strip()


def process(hid):
    start_wc, body = clean(raw_text(TDIR / f"{hid}.pdf"))
    turns = to_turns(body)
    sentences = [{"turn": ti, "speaker": t["speaker"], "speaker_canon": t["speaker_canon"],
                  "ref_text": ref_norm(s), "align_text": align_norm(s)}
                 for ti, t in enumerate(turns) for s in t["sentences"]]
    return {"hearing_id": hid, "start_wallclock": start_wc, "n_turns": len(turns),
            "n_sentences": len(sentences), "turns": turns, "sentences": sentences}


if __name__ == "__main__":
    ids = sys.argv[1:] or [p.stem for p in sorted(TDIR.glob("*.pdf"))]
    OUT.mkdir(parents=True, exist_ok=True)
    for hid in ids:
        doc = process(hid)
        (OUT / f"{hid}.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False))
        print(f"{hid}: start={doc['start_wallclock']} turns={doc['n_turns']} sentences={doc['n_sentences']}")
