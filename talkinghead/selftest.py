"""End-to-end check with the synthetic face and voice in examples/. No photo needed.

    python -m talkinghead.selftest            # quick (about 10-30 s), results in output/selftest/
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

import cv2
import numpy as np

from . import audio, compose, landmarks, make, motion, paths, visemes


def _frames(path: str, size: int) -> np.ndarray:
    raw = subprocess.run([compose.ffmpeg_exe(), "-v", "error", "-i", os.path.abspath(path), "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, size, size).astype(np.float32)


def check_mouth_shapes() -> None:
    """Each speech sound gets its own mouth: closed for m, open for ah, round for oo, wide for ee."""
    fps = 25.0
    phones = [("SIL", 0, 0.3), ("M", 0.3, 0.45), ("AA", 0.45, 0.75), ("UW", 0.75, 1.05),
              ("IY", 1.05, 1.35), ("F", 1.35, 1.55), ("SIL", 1.55, 1.9)]
    t = np.arange(int(1.9 * fps)) / fps
    env = np.where((t > 0.3) & (t < 1.55), 0.7, 0.0)
    c = motion.build(env, fps, lead=0.0, tail=0.0, phones=phones)

    def mid(a, b, k):
        return c[k][int((a + b) / 2 * fps)]

    assert mid(0.3, 0.45, "jaw") < 0.08 and mid(0.3, 0.45, "press") > 0.5, "lips don't close for m"
    assert mid(0.45, 0.75, "jaw") > 0.6, "mouth doesn't open for ah"
    assert mid(0.75, 1.05, "round") > 0.6, "lips don't round for oo"
    assert mid(1.05, 1.35, "spread") > 0.6, "lips don't spread for ee"
    assert mid(1.35, 1.55, "fv") > 0.4, "lower lip doesn't tuck for f"
    print("ok  mouth shapes: closed m, open ah, round oo, wide ee, tucked f")
    if visemes.available():
        found = visemes.recognise(audio.decode(paths.input_file("babble.wav", (paths.EXAMPLES,))),
                                  audio.SAMPLE_RATE)
        assert found, "pocketsphinx found no speech sounds"
        print(f"ok  pocketsphinx recognised {len(found)} speech sounds")
    else:
        print("--  pocketsphinx not installed: skipped speech-sound recognition")


def check_teeth(rgb: np.ndarray, kp: dict) -> None:
    """Separate, bright upper and lower teeth in a wide-open mouth; nothing painted when closed."""
    from .face import Face

    face = Face(rgb, kp, size=512)
    c = {"jaw": 1.0, "upper": 0.4}
    lum = np.array([0.3, 0.59, 0.11], np.float32)
    with_t = face.render(c).astype(np.float32) @ lum
    no_t = face.render(c, teeth=False).astype(np.float32) @ lum
    closed = face.render({}).astype(np.float32) @ lum
    mx = int(face.mc[0])
    upper, lower = face.lip_edges(c)
    top = int(np.ceil(np.interp(mx, upper[:, 0], upper[:, 1]))) + 1
    bot = int(np.floor(np.interp(mx, lower[:, 0], lower[:, 1]))) - 1
    assert bot - top > 8, "the mouth doesn't open"
    w = int(0.55 * face.mw)
    region = (slice(top, bot + 1), slice(mx - w, mx + w))
    teeth = np.abs(with_t[region] - no_t[region]) > 20
    assert teeth.mean() > 0.3, f"too little of the opening shows teeth ({teeth.mean():.0%})"
    tooth_lum = with_t[region][teeth].mean()
    assert tooth_lum > 0.8 * face._skin_lum(), f"teeth too dull ({tooth_lum:.0f})"
    assert tooth_lum > no_t[region][teeth].mean() + 60, "teeth don't stand out from the mouth"
    # upper and lower rows: top and bottom of a column through the front teeth are teeth,
    # the middle is not (the column avoids the dark line between the two front teeth)
    col = teeth[:, w + max(2, int(0.08 * face.mw))]
    k = max(2, len(col) // 5)
    assert col[:k].mean() > 0.5, "upper row of teeth missing"
    assert col[-k:].mean() > 0.5, "lower row of teeth missing"
    assert not col[len(col) // 2 - 1: len(col) // 2 + 1].all(), "no dark gap between the rows"
    # separate teeth: dark gaps along a row through the upper teeth
    prof = with_t[top + 2, mx - w: mx + w]
    dips = [i for i in range(2, len(prof) - 2)
            if prof[i] < min(prof[i - 2], prof[i + 2]) - 4 and prof[i] <= prof[i - 1] and prof[i] <= prof[i + 1]]
    assert len(dips) >= 4, f"teeth are not separate ({len(dips)} gaps)"
    shut = (slice(top - 10, bot + 10), slice(mx - w, mx + w))
    assert np.abs(closed[shut] - face.render({}, teeth=False).astype(np.float32)[shut] @ lum).max() < 1, \
        "something is painted in a closed mouth"
    print(f"ok  teeth: upper and lower rows, {len(dips)} gaps, brightness {tooth_lum:.0f}")


def run(detect: bool = False) -> None:
    size = 256
    out_dir = paths.output_dir("selftest")
    photo, voice = "synthetic_face.png", "babble.wav"
    kp_name = "synthetic_face.keypoints.json"
    rgb = landmarks.load_photo(paths.input_file(photo, (paths.EXAMPLES,)))
    kp = landmarks.load(paths.input_file(kp_name, (paths.EXAMPLES,)))

    if detect:
        found = landmarks.detect(rgb)
        err = np.linalg.norm(np.subtract(found["points"]["mouth_l"], kp["points"]["mouth_l"]))
        fw = np.linalg.norm(np.subtract(kp["points"]["face_r"], kp["points"]["face_l"]))
        assert err < 0.08 * fw, f"MediaPipe put the mouth corner {err:.0f}px from where it is"
        print("ok  MediaPipe found the face")

    args = ["--photo", photo, "--audio", voice, "--out", "selftest", "--keypoints", kp_name,
            "--size", str(size), "--workers", "2", "--nod", "0", "--sway", "0"]  # keep the head still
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

    check_mouth_shapes()
    check_teeth(rgb, kp)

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
    ap.add_argument("--detect", action="store_true", help="also test MediaPipe face detection")
    a = ap.parse_args(argv)
    run(a.detect)


if __name__ == "__main__":
    main()
