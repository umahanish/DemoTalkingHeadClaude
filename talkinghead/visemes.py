"""Per-sound mouth shapes: which speech sound is heard when, and what the mouth does.

PocketSphinx (CMU, BSD licence, ``pip install pocketsphinx``) recognises the
speech sounds (phonemes) in the voice-over offline, with their start and end
times. With the script of the voice-over (``--script``) it does better: it
aligns the known words to the audio, so the phonemes come from the dictionary.

Each phoneme maps to a mouth shape (a viseme): lips pressed for m/b/p, lower
lip under the upper teeth for f/v, rounded for oo/w, wide for ee, open for ah.
``motion.py`` turns the shapes into smooth curves.
"""
from __future__ import annotations

import importlib.util
import os
import re

import numpy as np

# viseme: jaw, spread, round, upper-lip lift, press, f/v tuck, tongue
SHAPES = {
    "rest":   (0.00, 0.00, 0.00, 0.00, 0.0, 0.0, 0.0),
    "mbp":    (-0.15, 0.10, 0.00, 0.00, 1.0, 0.0, 0.0),   # lips pressed together
    "fv":     (0.12, 0.20, 0.00, 0.60, 0.0, 1.0, 0.0),    # lower lip under upper teeth
    "th":     (0.22, 0.20, 0.00, 0.45, 0.0, 0.0, 0.8),    # tongue tip between the teeth
    "l":      (0.40, 0.15, 0.00, 0.40, 0.0, 0.0, 1.0),    # tongue tip up behind the teeth
    "aa":     (1.00, 0.10, 0.00, 0.35, 0.0, 0.0, 0.0),    # father
    "ah":     (0.70, 0.10, 0.00, 0.35, 0.0, 0.0, 0.0),    # but
    "ae":     (0.75, 0.50, 0.00, 0.45, 0.0, 0.0, 0.0),    # cat
    "eh":     (0.58, 0.60, 0.00, 0.45, 0.0, 0.0, 0.0),    # bed
    "ih":     (0.40, 0.70, 0.00, 0.50, 0.0, 0.0, 0.0),    # bit
    "iy":     (0.30, 1.00, 0.00, 0.55, 0.0, 0.0, 0.0),    # see
    "ao":     (0.70, -0.20, 0.60, 0.25, 0.0, 0.0, 0.0),   # law
    "ow":     (0.52, -0.30, 0.85, 0.20, 0.0, 0.0, 0.0),   # go
    "er":     (0.35, -0.10, 0.55, 0.30, 0.0, 0.0, 0.0),   # bird, r
    "uw":     (0.28, -0.40, 1.00, 0.10, 0.0, 0.0, 0.0),   # food
    "w":      (0.18, -0.40, 1.00, 0.05, 0.0, 0.0, 0.0),   # we
    "s":      (0.10, 0.50, 0.00, 0.50, 0.0, 0.0, 0.0),    # s, z: teeth together
    "sh":     (0.14, -0.10, 0.50, 0.45, 0.0, 0.0, 0.0),   # sh, ch, j: teeth together, lips forward
    "td":     (0.30, 0.30, 0.00, 0.35, 0.0, 0.0, 0.3),    # t, d, n
    "kg":     (0.35, 0.25, 0.00, 0.30, 0.0, 0.0, 0.0),    # k, g, ng
}
SHAPE_NAMES = list(SHAPES)

PHONE_TO_SHAPE = {
    "M": "mbp", "B": "mbp", "P": "mbp",
    "F": "fv", "V": "fv",
    "TH": "th", "DH": "th",
    "L": "l",
    "AA": "aa", "AY": "aa", "AW": "ao", "AH": "ah", "HH": "ah",
    "AE": "ae", "EH": "eh", "EY": "eh",
    "IH": "ih", "IY": "iy", "Y": "iy",
    "AO": "ao", "OY": "ow", "OW": "ow", "UH": "ow",
    "ER": "er", "R": "er",
    "UW": "uw", "W": "w",
    "S": "s", "Z": "s",
    "SH": "sh", "ZH": "sh", "CH": "sh", "JH": "sh",
    "T": "td", "D": "td", "N": "td",
    "K": "kg", "G": "kg", "NG": "kg",
}


def available() -> bool:
    return importlib.util.find_spec("pocketsphinx") is not None


def _model(*parts: str) -> str:
    from pocketsphinx import get_model_path

    return os.path.join(get_model_path(), *parts)


def _words_in_dictionary(text: str) -> list[str]:
    words = re.sub(r"[^A-Za-z' ]", " ", text).lower().split()
    vocab = set()
    with open(_model("en-us", "cmudict-en-us.dict"), encoding="utf-8") as f:
        for line in f:
            vocab.add(line.split(" ", 1)[0].split("(")[0])
    return [w for w in words if w in vocab]


def recognise(samples: np.ndarray, sr: int, script: str | None = None) -> list[tuple[str, float, float]]:
    """Phonemes as (ARPAbet name, start s, end s). ``samples`` is mono float audio at ``sr``=16 kHz."""
    from pocketsphinx import Decoder

    if sr != 16000:
        raise ValueError("recognise() expects 16 kHz audio")
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
    if script:
        words = _words_in_dictionary(script)
        if words:
            try:
                return _align(pcm, " ".join(words))
            except RuntimeError:
                pass  # fall back to recognising the sounds without the words
    dec = Decoder(hmm=_model("en-us", "en-us"), allphone=_model("en-us", "en-us-phone.lm.bin"),
                  lm=None, samprate=16000, loglevel="FATAL", beam=1e-20, pbeam=1e-20, lw=2.0)
    dec.start_utt()
    dec.process_raw(pcm, full_utt=True)
    dec.end_utt()
    return [(s.word, s.start_frame / 100, (s.end_frame + 1) / 100) for s in dec.seg()]


def _align(pcm: bytes, text: str) -> list[tuple[str, float, float]]:
    from pocketsphinx import Decoder

    dec = Decoder(samprate=16000, loglevel="FATAL")
    dec.set_align_text(text)
    dec.start_utt()  # first pass: where the words are
    dec.process_raw(pcm, full_utt=True)
    dec.end_utt()
    dec.set_alignment()
    dec.start_utt()  # second pass: their phonemes
    dec.process_raw(pcm, full_utt=True)
    dec.end_utt()
    out = []
    for word in dec.get_alignment():
        for ph in word:
            out.append((ph.name, ph.start / 100, (ph.start + ph.duration) / 100))
    return out


ANTICIPATION = 0.04  # seconds: the mouth starts to form a sound just before it is heard


def shape_track(phones: list[tuple[str, float, float]], n: int, fps: float, offset: float) -> list[str]:
    """The mouth shape for each video frame (``offset`` = seconds of calm before the voice)."""
    track = ["rest"] * n
    for name, start, end in phones:
        shape = PHONE_TO_SHAPE.get(name.upper().rstrip("012"), "rest")
        a = max(0, int(round((start + offset - ANTICIPATION) * fps)))
        b = min(n, max(a + 1, int(round((end + offset - ANTICIPATION) * fps))))
        for i in range(a, b):
            track[i] = shape
    return track
