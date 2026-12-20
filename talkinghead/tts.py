"""Optional: turn a script into a voice-over with the computer's own offline voices.

    python -m talkinghead.tts --text-file script.txt --out voice.wav

The script is read from input/ and the voice-over is written to input/.

Uses pyttsx3, which talks to Windows SAPI5 voices, macOS system voices, or
eSpeak on Linux (``pip install pyttsx3``). Nothing is sent to the internet and
no account is needed. A recording of your own voice usually sounds best; any
audio file works with ``talkinghead.make``.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

from . import paths
from .audio import ffmpeg_exe


def list_voices() -> None:
    import pyttsx3

    eng = pyttsx3.init()
    for v in eng.getProperty("voices"):
        print(f"{v.id}\n    {v.name}")


def speak_to_file(text: str, out: str, voice: str | None = None, rate: int = 165) -> None:
    import pyttsx3

    eng = pyttsx3.init()
    if voice:
        eng.setProperty("voice", voice)
    eng.setProperty("rate", rate)
    # the engine and ffmpeg only see scratch names we chose; the result is moved to ``out``
    # (macOS voices write AIFF whatever the file name says; Windows and Linux write WAV)
    raw = paths.work_file(".aiff" if sys.platform == "darwin" else ".wav")
    wav = paths.work_file(".wav")
    eng.save_to_file(text, raw)
    eng.runAndWait()
    try:
        # normalise whatever the engine wrote to plain mono audio
        subprocess.run([ffmpeg_exe(), "-y", "-v", "error", "-i", raw, "-ac", "1", "-ar", "22050", wav], check=True)
        shutil.move(wav, out)
    finally:
        for f in (raw, wav):
            if os.path.exists(f):
                os.remove(f)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text-file", help="plain text script in input/")
    ap.add_argument("--text", help="or the script itself")
    ap.add_argument("--out", default="voice.wav", help="file name to write in input/ (always .wav)")
    ap.add_argument("--voice", help="voice id from --list-voices")
    ap.add_argument("--rate", type=int, default=165, help="words per minute")
    ap.add_argument("--list-voices", action="store_true")
    a = ap.parse_args(argv)
    if a.list_voices:
        list_voices()
        return
    text = a.text
    if a.text_file:
        with open(paths.input_file(a.text_file, (paths.INPUT,)), encoding="utf-8") as f:
            text = f.read()
    if not text:
        ap.error("give --text or --text-file")
    out = paths.file_in(paths.INPUT, os.path.splitext(os.path.basename(a.out))[0] + ".wav")
    speak_to_file(text, out, a.voice, a.rate)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
