"""Photo + voice-over -> talking-head video. The one command most people need.

    python -m talkinghead.make --photo me.jpg --audio voice.mp3

The photo and voice are read from input/ (or examples/). Results go to output/,
or to output/NAME with ``--out NAME``: ``talking_head.mp4`` (square, with sound),
``keypoints.json`` and ``keypoints.png`` (check the dots sit on eyes, lips and jaw).
Add ``--preview`` to render six still frames into ``output/preview.jpg`` first:
it takes seconds and shows whether the photo works before the full render.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from . import audio, landmarks, motion, paths, visemes
from .face import Face

_FACE: Face | None = None
_CURVES: dict | None = None
_TEETH = True


def _init(face: Face, curves: dict, teeth: bool) -> None:
    global _FACE, _CURVES, _TEETH
    _FACE, _CURVES, _TEETH = face, curves, teeth


def _frame(i: int) -> bytes:
    c = {k: float(v[i]) for k, v in _CURVES.items()}
    return _FACE.render(c, teeth=_TEETH).tobytes()


def get_keypoints(photo: np.ndarray, out_dir: str, keypoints: str | None) -> dict:
    if keypoints:
        return landmarks.load(paths.input_file(keypoints, (out_dir, paths.INPUT, paths.EXAMPLES)))
    kp = landmarks.detect(photo)
    landmarks.save(kp, os.path.join(out_dir, "keypoints.json"))
    cv2.imwrite(os.path.join(out_dir, "keypoints.png"), landmarks.draw_check(photo, kp))
    return kp


def preview(face: Face, curves: dict, path: str, teeth: bool = True) -> list[int]:
    """Six frames: calm, the widest mouth, a blink, a nod, two random moments."""
    n = len(curves["jaw"])
    rng = np.random.default_rng(1)
    picks = [0, int(np.argmax(curves["jaw"])), int(np.argmax(curves["blink"])),
             int(np.argmax(curves["pitch"]))] + sorted(rng.integers(0, n, 2).tolist())
    tiles = []
    for i in picks:
        im = face.render({k: float(v[i]) for k, v in curves.items()}, teeth=teeth)
        im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
        cv2.putText(im, f"frame {i}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(im)
    sheet = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    cv2.imwrite(path, sheet)
    return picks


def encode(face: Face, curves: dict, audio_path: str, lead: float, fps: float, out: str,
           workers: int, teeth: bool = True, crf: int = 20) -> None:
    n, S = len(curves["jaw"]), face.size
    audio_path, out = os.path.abspath(audio_path), os.path.abspath(out)  # never read as ffmpeg options
    cmd = [audio.ffmpeg_exe(), "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{S}x{S}", "-r", str(fps), "-i", "-",
           "-i", audio_path,
           "-filter_complex", f"[1:a]adelay={int(lead * 1000)}:all=1,apad[a]",
           "-map", "0:v", "-map", "[a]", "-shortest",
           "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    try:
        if workers <= 1:
            _init(face, curves, teeth)
            frames = map(_frame, range(n))
            for k, buf in enumerate(frames):
                proc.stdin.write(buf)
                _progress(k + 1, n, t0)
        else:
            with ProcessPoolExecutor(workers, initializer=_init, initargs=(face, curves, teeth)) as ex:
                for k, buf in enumerate(ex.map(_frame, range(n), chunksize=4)):
                    proc.stdin.write(buf)
                    _progress(k + 1, n, t0)
    finally:
        proc.stdin.close()
        proc.wait()
    print(file=sys.stderr)
    if proc.returncode:
        raise SystemExit("ffmpeg failed while writing the video")


def _progress(k: int, n: int, t0: float) -> None:
    if k % 25 == 0 or k == n:
        rate = k / max(time.time() - t0, 1e-6)
        print(f"\rframes {k}/{n}  ({rate:.1f} fps, {(n - k) / rate:.0f} s left)  ",
              end="", file=sys.stderr, flush=True)


def speech_sounds(samples: np.ndarray, a, out_dir: str):
    """Phonemes for per-sound mouth shapes, or None for the loudness-only mouth."""
    if a.lipsync == "loudness":
        return None
    if not visemes.available():
        if a.lipsync == "phonemes":
            raise SystemExit("--lipsync phonemes needs pocketsphinx: pip install pocketsphinx")
        print("pocketsphinx is not installed, so the mouth follows the loudness only "
              "(pip install pocketsphinx for a shape per speech sound)", file=sys.stderr)
        return None
    script = None
    if a.script:
        with open(paths.input_file(a.script, (paths.INPUT,)), encoding="utf-8") as f:
            script = f.read()
    phones = visemes.recognise(samples, audio.SAMPLE_RATE, script)
    with open(os.path.join(out_dir, "phonemes.json"), "w", encoding="utf-8") as f:
        json.dump([{"phone": p, "start": round(s, 3), "end": round(e, 3)} for p, s, e in phones], f, indent=0)
    return phones


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photo", required=True, help="photo in input/: front-facing, mouth closed")
    ap.add_argument("--audio", required=True, help="voice-over in input/ (mp3, wav, m4a, ...)")
    ap.add_argument("--out", help="sub-folder of output/ for the results (default: output/ itself)")
    ap.add_argument("--keypoints", help="key point JSON (in the output folder, input/ or examples/) "
                                         "to use instead of detecting the face")
    ap.add_argument("--size", type=int, default=512, help="output video is size x size pixels")
    ap.add_argument("--fps", type=float, default=25)
    ap.add_argument("--zoom", type=float, default=1.0, help=">1 crops tighter on the face")
    ap.add_argument("--shift", default="0,0", help="move the crop, in face widths: 'x,y'")
    ap.add_argument("--lead", type=float, default=0.5, help="calm seconds before the voice starts")
    ap.add_argument("--tail", type=float, default=0.7, help="calm seconds after the voice ends")
    for k, h in (("jaw", "mouth opening"), ("lips", "lip shapes"), ("nod", "head nods"),
                 ("sway", "head turn and tilt"), ("smile", "smile at the start and end"),
                 ("expressiveness", "brow movement")):
        ap.add_argument(f"--{k}", type=float, default=1.0, help=f"strength of {h} (1 = default)")
    ap.add_argument("--glance", choices=["left", "right", "none"], default="left",
                    help="side the presenter sometimes glances to (towards your slides)")
    ap.add_argument("--no-teeth", action="store_true", help="plain dark mouth opening")
    ap.add_argument("--seed", type=int, default=7, help="another seed gives another take")
    ap.add_argument("--lipsync", choices=["auto", "phonemes", "loudness"], default="auto",
                    help="phonemes: a mouth shape per speech sound (needs pocketsphinx); "
                         "loudness: the older rhythm-only mouth; auto: phonemes when available")
    ap.add_argument("--script", help="text of the voice-over (a .txt in input/): the words are "
                                     "aligned to the audio for more exact mouth shapes")
    ap.add_argument("--preview", action="store_true", help="only write preview.jpg (six frames)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    return ap


def main(argv=None) -> None:
    a = build_parser().parse_args(argv)
    out_dir = paths.output_dir(a.out)
    photo_path, audio_path = paths.input_file(a.photo), paths.input_file(a.audio)
    photo = landmarks.load_photo(photo_path)
    kp = get_keypoints(photo, out_dir, a.keypoints)
    sx, sy = (float(v) for v in a.shift.split(","))
    face = Face(photo, kp, size=a.size, zoom=a.zoom, shift=(sx, sy))

    samples = audio.decode(audio_path)
    env = audio.envelope(samples, a.fps)
    phones = speech_sounds(samples, a, out_dir)
    style = motion.Style(jaw=a.jaw, lips=a.lips, nod=a.nod, sway=a.sway, smile=a.smile,
                         expressiveness=a.expressiveness, glance=a.glance, seed=a.seed)
    curves = motion.build(env, a.fps, a.lead, a.tail, style, phones)
    with open(os.path.join(out_dir, "curves.json"), "w", encoding="utf-8") as f:
        json.dump({"fps": a.fps, "lead": a.lead, **{k: np.round(v, 4).tolist() for k, v in curves.items()}}, f)

    teeth = not a.no_teeth
    if a.preview:
        preview(face, curves, os.path.join(out_dir, "preview.jpg"), teeth)
        print(f"wrote {os.path.join(out_dir, 'preview.jpg')}")
        return
    out = os.path.join(out_dir, "talking_head.mp4")
    encode(face, curves, audio_path, a.lead, a.fps, out, a.workers, teeth)
    print(f"wrote {out}  ({len(curves['jaw']) / a.fps:.1f} s, {a.size}x{a.size})")


if __name__ == "__main__":
    main()
