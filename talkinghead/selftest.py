"""End-to-end check with the synthetic face and voice. No photo, no internet needed.

    python -m talkinghead.selftest            # quick (about 10-30 s)
    python -m talkinghead.selftest --detect   # also run MediaPipe face detection

Checks that a video with sound comes out, that the mouth opens when the voice is
loud and closes when it is quiet, that blinks close the eyes, and that the
overlay on a background works. Prints PASS or the first thing that failed.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile

import cv2
import numpy as np

from . import compose, landmarks, make, synthetic


def _frames(path: str, size: int) -> np.ndarray:
    raw = subprocess.run([compose.ffmpeg_exe(), "-v", "error", "-i", os.path.abspath(path), "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, size, size).astype(np.float32)


def run(out_dir: str, detect: bool = False) -> None:
    size = 256
    rgb, kp = synthetic.face()
    photo = os.path.join(out_dir, "synthetic_face.png")
    kp_path = os.path.join(out_dir, "synthetic_face.keypoints.json")
    voice = os.path.join(out_dir, "babble.wav")
    cv2.imwrite(photo, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    landmarks.save(kp, kp_path)
    synthetic.write_wav(voice, synthetic.babble(6.0))

    if detect:
        found = landmarks.detect(rgb)
        err = np.linalg.norm(np.subtract(found["points"]["mouth_l"], kp["points"]["mouth_l"]))
        fw = np.linalg.norm(np.subtract(kp["points"]["face_r"], kp["points"]["face_l"]))
        assert err < 0.08 * fw, f"MediaPipe put the mouth corner {err:.0f}px from where it is"
        print("ok  MediaPipe found the face")

    args = ["--photo", photo, "--audio", voice, "--out", out_dir, "--keypoints", kp_path,
            "--size", str(size), "--workers", "2"]
    make.main(args + ["--preview"])
    assert os.path.exists(os.path.join(out_dir, "preview.jpg")), "no preview.jpg"
    print("ok  preview.jpg")
    make.main(args)
    video = os.path.join(out_dir, "talking_head.mp4")
    info = compose.probe(video)
    assert info["w"] == size and info["h"] == size, "wrong video size"
    streams = subprocess.run([compose.ffmpeg_exe(), "-i", video], capture_output=True, text=True).stderr
    assert "Audio:" in streams, "the video has no sound"
    curves = json.load(open(os.path.join(out_dir, "curves.json"), encoding="utf-8"))
    frames = _frames(video, size)
    n = len(curves["jaw"])
    assert abs(len(frames) - n) <= 1, f"{len(frames)} frames, expected {n}"
    print(f"ok  talking_head.mp4: {n} frames with sound")

    # where the mouth and an eye are in the output square
    from .face import Face
    face = Face(rgb, kp, size=size)
    mx, my = face.mc.astype(int)
    r = int(face.fw * 0.06)
    box = frames[:, my - r // 2: my + r, mx - r: mx + r]
    mouth = np.abs(box - box[0]).mean(axis=(1, 2))   # how much the mouth differs from the still
    jaw = np.array(curves["jaw"])[: len(mouth)]
    corr = np.corrcoef(mouth, jaw)[0, 1]
    assert corr > 0.6, f"mouth movement follows the voice too weakly (r={corr:.2f})"
    quiet = jaw < 0.03
    assert mouth[quiet].mean() < 0.25 * mouth[jaw > 0.5].mean(), "the mouth moves while the voice is silent"
    print(f"ok  mouth opens with the voice (r={corr:.2f}) and stays closed in silence")

    e = face.eyes[0]
    ex, ey = e["c"].astype(int)
    eye = frames[:, ey - 3: ey + 4, ex - int(e["hw"] * 0.6): ex + int(e["hw"] * 0.6)].mean(axis=(1, 2))
    blink = np.array(curves["blink"])[: len(eye)]
    if blink.max() > 0.8:
        shut, open_ = eye[blink > 0.8].mean(), eye[blink < 0.05].mean()
        assert abs(shut - open_) > 8, "blinks do not change the eye"
        print("ok  blinks close the eyes")

    bg = os.path.join(out_dir, "background.png")
    canvas = np.full((360, 640, 3), (60, 40, 30), np.uint8)
    cv2.putText(canvas, "slide", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
    cv2.imwrite(bg, canvas)
    final = os.path.join(out_dir, "overlay.mp4")
    compose.overlay(video, bg, final, "br", 140, 20, 4, "ffffff")
    assert compose.probe(final)["w"] == 640, "overlay has the wrong size"
    print("ok  overlay.mp4 on a background")
    print("PASS")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="keep the test files here (default: a temporary folder)")
    ap.add_argument("--detect", action="store_true", help="also test MediaPipe face detection")
    a = ap.parse_args(argv)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        run(a.out, a.detect)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run(tmp, a.detect)


if __name__ == "__main__":
    main()
