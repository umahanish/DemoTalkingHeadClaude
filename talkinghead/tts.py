"""Optional: turn a script into a voice-over with the computer's own offline voices.

    python -m talkinghead.tts --text-file script.txt --out input/voice.wav

Uses pyttsx3, which talks to Windows SAPI5 voices, macOS system voices, or
eSpeak on Linux (``pip install pyttsx3``). Nothing is sent to the internet and
no account is needed. A recording of your own voice usually sounds best; any
audio file works with ``talkinghead.make``.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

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
    out = os.path.abspath(out)  # never read as an ffmpeg option
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # macOS voices write AIFF whatever the file name says; Windows and Linux write WAV
    raw = os.path.splitext(out)[0] + (".raw.aiff" if sys.platform == "darwin" else ".raw.wav")
    eng.save_to_file(text, raw)
    eng.runAndWait()
    # normalise whatever the engine wrote to a plain 16-bit mono wav / mp3
    subprocess.run([ffmpeg_exe(), "-y", "-v", "error", "-i", raw, "-ac", "1", "-ar", "22050", out], check=True)
    os.remove(raw)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text-file", help="plain text script")
    ap.add_argument("--text", help="or the script itself")
    ap.add_argument("--out", default="input/voice.wav")
    ap.add_argument("--voice", help="voice id from --list-voices")
    ap.add_argument("--rate", type=int, default=165, help="words per minute")
    ap.add_argument("--list-voices", action="store_true")
    a = ap.parse_args(argv)
    if a.list_voices:
        list_voices()
        return
    text = a.text or (open(a.text_file, encoding="utf-8").read() if a.text_file else None)
    if not text:
        ap.error("give --text or --text-file")
    speak_to_file(text, a.out, a.voice, a.rate)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
