"""Audio in, loudness per video frame out.

Any format ffmpeg can read works (mp3, wav, m4a, ...). The voice is turned into a
0..1 "loudness envelope" with one value per video frame; that envelope drives the
jaw, the syllables, the nods and the phrase boundaries.
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess

import numpy as np

from . import paths

SAMPLE_RATE = 16000


def _winget_ffmpeg() -> str | None:
    """ffmpeg installed by winget on Windows, even when the PATH hasn't caught up yet."""
    if os.name != "nt":
        return None
    winget = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet")
    found = [os.path.join(winget, "Links", "ffmpeg.exe")]
    found += sorted(glob.glob(os.path.join(winget, "Packages", "Gyan.FFmpeg*", "*", "bin", "ffmpeg.exe")),
                    reverse=True)
    return next((p for p in found if os.path.isfile(p)), None)


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg") or _winget_ffmpeg()
    if not exe:
        raise SystemExit(
            "ffmpeg was not found. Install it (Windows: winget install Gyan.FFmpeg, "
            "macOS: brew install ffmpeg) and open a new terminal.")
    return exe


def decode(path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any audio file to mono float32 samples at ``sr`` Hz."""
    # ffmpeg reads a scratch copy with a name we chose, never a name from the command line
    src = paths.work_file()
    shutil.copyfile(path, src)
    try:
        cmd = [ffmpeg_exe(), "-v", "error", "-i", src, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
        raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    finally:
        os.remove(src)
    return np.frombuffer(raw, dtype=np.float32).copy()


def envelope(samples: np.ndarray, fps: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Loudness per video frame, 0 (silence) .. ~1 (loud vowel).

    1. RMS over a window of two frames, centred on each frame.
    2. Normalise so that the 95th percentile of the speech is 1.
    3. Noise gate, then a fast-attack / slower-release follower so the mouth
       opens on time and closes a little more gently.
    """
    hop = sr / fps
    n = int(np.ceil(len(samples) / hop))
    win = int(hop * 2)
    padded = np.pad(samples.astype(np.float64), (win, win))
    rms = np.empty(n)
    for i in range(n):
        c = int(i * hop + hop / 2) + win
        seg = padded[c - win // 2: c + win // 2]
        rms[i] = np.sqrt(np.mean(seg * seg) + 1e-12)
    voiced = rms[rms > rms.max() * 0.05] if rms.max() > 0 else rms
    ref = np.percentile(voiced, 95) if len(voiced) else 1.0
    e = np.clip(rms / max(ref, 1e-6), 0, 1.4)
    gate = 0.07
    e = np.clip((e - gate) / (1 - gate), 0, None)
    out = np.zeros_like(e)
    level = 0.0
    for i, x in enumerate(e):
        level = x if x > level else level * 0.55 + x * 0.45
        out[i] = level
    return out


def duration(path: str) -> float:
    return len(decode(path)) / SAMPLE_RATE
