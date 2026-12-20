"""Clearly synthetic test material: a drawn face and a "babble" voice.

Nothing here is a real person or a real voice. They exist so the whole pipeline
can be tested (and demonstrated in a public repo) without anyone's photo.

    python -m talkinghead.synthetic            # writes to output/
    python -m talkinghead.synthetic --out examples
      -> synthetic_face.png, synthetic_face.keypoints.json, babble.wav
"""
from __future__ import annotations

import argparse
import wave

import cv2
import numpy as np

from . import landmarks, paths


# --------------------------------------------------------------------- face
def face(size: int = 768, seed: int = 3) -> tuple[np.ndarray, dict]:
    """Draw a simple, plainly artificial portrait and return (RGB image, key points)."""
    rng = np.random.default_rng(seed)
    s = size / 768.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

    def E(cx, cy, a, b):  # normalised ellipse radius
        return np.sqrt(((xx - cx * s) / (a * s)) ** 2 + ((yy - cy * s) / (b * s)) ** 2)

    def paint(img, mask, colour):
        m = np.clip(mask, 0, 1)[..., None]
        return img * (1 - m) + np.asarray(colour, np.float32) * m

    def soft(r, edge=0.02):
        return np.clip((1 - r) / edge, 0, 1)

    # background and shoulders
    img = np.empty((size, size, 3), np.float32)
    grad = (yy / size)[..., None]
    img[:] = np.array([196, 206, 214], np.float32) * (1 - 0.25 * grad)
    img = paint(img, soft(E(384, 930, 380, 300), 0.01), (48, 84, 104))
    img = paint(img, soft(E(384, 640, 64, 130), 0.03), (170, 122, 96))       # neck
    for ex in (226, 542):
        img = paint(img, soft(E(ex, 380, 20, 36), 0.05), (186, 136, 108))    # ears

    # face with simple shading from a sphere-like normal
    cx, cy, a, b = 384, 370, 150, 190
    r = E(cx, cy, a, b)
    nz = np.sqrt(np.clip(1 - r ** 2, 0, 1))
    nx = (xx - cx * s) / (a * s)
    light = 0.62 + 0.30 * nz - 0.08 * nx
    skin = np.array([206, 156, 126], np.float32)
    img = paint(img, soft(r, 0.015), skin * light[..., None])
    # cheeks, chin shading
    for chx in (300, 468):
        g = np.exp(-(((xx - chx * s) / (40 * s)) ** 2 + ((yy - 430 * s) / (30 * s)) ** 2))
        img = paint(img, 0.18 * g * soft(r, 0.02), (214, 130, 112))

    # hair cap
    hair = soft(E(cx, cy - 8, a * 1.07, b * 1.07), 0.02) * (yy < (232 + 55 * ((xx / s - cx) / a) ** 2) * s)
    tex = 0.85 + 0.15 * rng.random((size, size)).astype(np.float32)
    img = paint(img, hair, np.array([46, 34, 28], np.float32) * tex[..., None])

    # eyes
    eyes = {}
    for side, ex in (("L", 318), ("R", 450)):
        ey, hw, hu, hl = 352, 32, 13, 10
        u = (xx - ex * s) / (hw * s)
        inside = np.clip(1 - u * u, 0, 1)
        top = (ey - hu * np.sqrt(inside)) * s
        bot = (ey + hl * np.sqrt(inside)) * s
        almond = ((yy > top) & (yy < bot) & (np.abs(u) < 1)).astype(np.float32)
        almond = cv2.GaussianBlur(almond, (3, 3), 0.7)
        img = paint(img, almond, (236, 232, 226))
        iris = soft(E(ex, ey, 12.5, 12.5), 0.06) * almond
        img = paint(img, iris, (88, 62, 44))
        img = paint(img, soft(E(ex, ey, 5.5, 5.5), 0.1) * almond, (18, 14, 12))
        img = paint(img, soft(E(ex + 4, ey - 4, 2.2, 2.2), 0.3) * almond, (250, 250, 250))
        lid = np.exp(-((yy - top) / (1.6 * s)) ** 2) * (np.abs(u) < 1.05)
        img = paint(img, lid * 0.9, (40, 28, 24))
        crease = np.exp(-((yy - top + 9 * s) / (2.0 * s)) ** 2) * inside ** 0.5
        img = paint(img, crease * 0.25, (120, 80, 64))
        # brow: a thick arc
        bu = (xx - ex * s) / (40 * s)
        by = (314 - 10 * np.clip(1 - bu * bu, 0, 1)) * s
        brow = np.exp(-((yy - by) / (5 * s)) ** 4) * soft(np.abs(bu), 0.25)
        img = paint(img, brow * 0.95, (52, 38, 30))
        eyes[side] = dict(out=(ex - hw if side == "L" else ex + hw, ey),
                          inn=(ex + hw if side == "L" else ex - hw, ey),
                          top=(ex, ey - hu), bot=(ex, ey + hl), iris=(ex, ey), brow=(ex, 306))

    # nose
    for nx_, sgn in ((370, -1), (398, 1)):
        g = np.exp(-(((xx - nx_ * s) / (9 * s)) ** 2 + ((yy - 400 * s) / (34 * s)) ** 2))
        img = paint(img, 0.22 * g, (120, 78, 60))
    img = paint(img, 0.18 * np.exp(-(((xx - 384 * s) / (14 * s)) ** 2 + ((yy - 432 * s) / (10 * s)) ** 2)), (236, 190, 160))
    for nx_ in (373, 395):
        img = paint(img, soft(E(nx_, 442, 6, 3.5), 0.2), (78, 46, 38))

    # lips (closed): upper lip, lower lip, parting line
    ml, mr, my = 338, 430, 492
    u = (xx / s - (ml + mr) / 2) / ((mr - ml) / 2)
    inside = np.clip(1 - u * u, 0, 1)
    part = (my + 2.5 * inside) * s
    upper_top = (my - 13 * inside ** 0.6 + 4 * np.exp(-(u / 0.15) ** 2)) * s
    lower_bot = (my + 16 * inside ** 0.7) * s
    up = ((yy > upper_top) & (yy < part)).astype(np.float32)
    lo = ((yy >= part) & (yy < lower_bot)).astype(np.float32)
    img = paint(img, cv2.GaussianBlur(up, (5, 5), 1.0), (158, 82, 78))
    img = paint(img, cv2.GaussianBlur(lo, (5, 5), 1.0), (178, 98, 92))
    img = paint(img, np.exp(-((yy - part) / (1.3 * s)) ** 2) * (np.abs(u) < 1.0), (70, 34, 34))
    img = paint(img, 0.25 * np.exp(-(((xx - 384 * s) / (20 * s)) ** 2 + ((yy - 520 * s) / (6 * s)) ** 2)), (120, 76, 60))

    img += rng.normal(0, 2.0, img.shape).astype(np.float32)
    img = cv2.GaussianBlur(img, (3, 3), 0.6)
    rgb = np.clip(img, 0, 255).astype(np.uint8)

    def P(x, y):
        return [round(x * s, 2), round(y * s, 2)]

    lip_x = np.linspace(ml, mr, 11)
    lip_line = [P(x, my + 2.5 * (1 - ((x - (ml + mr) / 2) / ((mr - ml) / 2)) ** 2)) for x in lip_x]
    ang = np.linspace(-np.pi / 2, 1.5 * np.pi, 36, endpoint=False)
    oval = [P(cx + a * np.cos(t), cy + b * np.sin(t)) for t in ang]
    pts = {
        "forehead": P(cx, cy - b), "chin": P(cx, cy + b), "face_l": P(cx - a, cy), "face_r": P(cx + a, cy),
        "nose_tip": P(384, 434), "mouth_l": P(ml, my), "mouth_r": P(mr, my),
        "lip_top": P(384, my - 13), "lip_bot": P(384, my + 16),
        "lip_in_top": P(384, my + 2.5), "lip_in_bot": P(384, my + 2.5),
    }
    for side in ("L", "R"):
        e = eyes[side]
        pts.update({f"eye{side}_out": P(*e["out"]), f"eye{side}_in": P(*e["inn"]),
                    f"eye{side}_top": P(*e["top"]), f"eye{side}_bot": P(*e["bot"]),
                    f"eye{side}_iris": P(*e["iris"]), f"brow{side}": P(*e["brow"])})
    kp = {"image_size": [size, size], "source": "synthetic", "points": pts, "oval": oval,
          "lip_inner_upper": lip_line, "lip_inner_lower": lip_line}
    landmarks.validate(kp)
    return rgb, kp


# -------------------------------------------------------------------- voice
def babble(seconds: float = 8.0, sr: int = 22050, seed: int = 5) -> np.ndarray:
    """Speech-like nonsense: voiced syllables grouped into phrases with pauses.

    It is only a rhythm source for testing the lip sync; it says no words.
    """
    rng = np.random.default_rng(seed)
    out = np.zeros(int(seconds * sr), np.float32)
    t = 0.35
    while t < seconds - 0.6:
        n_syl = rng.integers(4, 11)
        for _ in range(n_syl):
            d = rng.uniform(0.11, 0.26)
            if t + d > seconds - 0.3:
                break
            n = int(d * sr)
            tt = np.arange(n) / sr
            f0 = rng.uniform(105, 135) * (1 + 0.05 * np.sin(2 * np.pi * 3 * tt))
            phase = 2 * np.pi * np.cumsum(f0) / sr
            f1, f2 = rng.uniform(300, 850), rng.uniform(900, 2300)
            sig = np.zeros(n)
            for k in range(1, 30):
                fk = k * f0.mean()
                w = np.exp(-((fk - f1) / 180) ** 2) + 0.5 * np.exp(-((fk - f2) / 260) ** 2) + 0.05
                sig += w * np.sin(k * phase)
            env = np.sin(np.pi * np.clip(tt / d, 0, 1)) ** 0.8 * rng.uniform(0.5, 1.0)
            i0 = int(t * sr)
            out[i0:i0 + n] += (sig * env).astype(np.float32)
            t += d + rng.uniform(0.02, 0.09)
        t += rng.uniform(0.4, 0.75)
    out /= max(1e-6, np.abs(out).max()) / 0.8
    return out


def write_wav(path: str, x: np.ndarray, sr: int = 22050) -> None:
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", choices=["output", "examples"], default="output")
    ap.add_argument("--seconds", type=float, default=8.0)
    a = ap.parse_args(argv)
    folder = paths.EXAMPLES if a.out == "examples" else paths.output_dir()
    rgb, kp = face()
    cv2.imwrite(paths.file_in(folder, "synthetic_face.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    landmarks.save(kp, paths.file_in(folder, "synthetic_face.keypoints.json"))
    write_wav(paths.file_in(folder, "babble.wav"), babble(a.seconds))
    print(f"wrote synthetic_face.png, synthetic_face.keypoints.json and babble.wav to {folder}")


if __name__ == "__main__":
    main()
