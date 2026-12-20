"""Put the talking head in a round, ringed window on slides, a screen recording or a picture.

    python -m talkinghead.compose --background slides.mp4 --out final.mp4 --corner br --diameter 260

The talking head is read from output/ (``--run NAME`` for output/NAME), the
background from input/ (or examples/); the result is written next to the head.
The background can be a video or a still image. The result takes the sound of
the talking head and lasts as long as the head video (a shorter background
video is frozen on its last frame).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import tempfile

import cv2
import numpy as np

from . import paths
from .audio import ffmpeg_exe

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def probe(path: str) -> dict:
    """Width, height and duration (seconds; 0 for an image) of a video or image file."""
    if os.path.splitext(path)[1].lower() in IMAGE_EXT:
        img = cv2.imread(path)
        if img is None:
            raise SystemExit(f"could not read the image {os.path.basename(path)}")
        return {"w": img.shape[1], "h": img.shape[0], "duration": 0.0}
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise SystemExit(f"could not read the video {os.path.basename(path)}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        return {"w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "duration": cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps}
    finally:
        cap.release()


def circle_assets(d: int, ring: int, colour: tuple[int, int, int], folder: str) -> tuple[str, str]:
    ss = 4
    big = np.zeros((d * ss, d * ss), np.uint8)
    cv2.circle(big, (d * ss // 2, d * ss // 2), d * ss // 2 - ss, 255, -1, cv2.LINE_AA)
    mask = cv2.resize(big, (d, d), interpolation=cv2.INTER_AREA)
    mask_path = os.path.join(folder, "mask.png")
    cv2.imwrite(mask_path, mask)
    D = d + 2 * ring
    rbig = np.zeros((D * ss, D * ss, 4), np.uint8)
    c = (D * ss // 2, D * ss // 2)
    bgr = (colour[2], colour[1], colour[0], 255)
    cv2.circle(rbig, c, (D * ss) // 2 - ss, bgr, -1, cv2.LINE_AA)
    cv2.circle(rbig, c, (d * ss) // 2 - 2 * ss, (0, 0, 0, 0), -1, cv2.LINE_AA)
    ring_img = cv2.resize(rbig, (D, D), interpolation=cv2.INTER_AREA)
    ring_path = os.path.join(folder, "ring.png")
    cv2.imwrite(ring_path, ring_img)
    return mask_path, ring_path


def overlay(head: str, background: str, out: str, corner: str = "br", diameter: int = 260,
            margin: int = 40, ring: int = 6, ring_colour: str = "ffffff") -> None:
    # absolute paths never start with "-", so ffmpeg can't read a file name as an option
    head, background, out = (os.path.abspath(p) for p in (head, background, out))
    info = probe(head)
    W, H = probe(background)["w"], probe(background)["h"]
    D = diameter + 2 * ring
    x = margin if corner[1] == "l" else W - margin - D
    y = margin if corner[0] == "t" else H - margin - D
    colour = tuple(int(ring_colour[i:i + 2], 16) for i in (0, 2, 4))
    is_image = os.path.splitext(background)[1].lower() in IMAGE_EXT
    with tempfile.TemporaryDirectory() as tmp:
        mask, ring_png = circle_assets(diameter, ring, colour, tmp)
        bg_in = ["-loop", "1", "-i", background] if is_image else ["-i", background]
        graph = (
            f"[0:v]tpad=stop_mode=clone:stop_duration={info['duration']:.3f},setsar=1[bg];"
            f"[1:v]scale={diameter}:{diameter},format=rgba[h];"
            f"[2:v]format=gray,scale={diameter}:{diameter}[m];"
            f"[h][m]alphamerge[hc];"
            f"[bg][hc]overlay={x + ring}:{y + ring}:shortest=0[v1];"
            f"[v1][3:v]overlay={x}:{y},format=yuv420p[v]")
        cmd = [ffmpeg_exe(), "-y", "-v", "error", *bg_in, "-i", head,
               "-loop", "1", "-i", mask, "-loop", "1", "-i", ring_png,
               "-filter_complex", graph, "-map", "[v]", "-map", "1:a?",
               "-t", f"{info['duration']:.3f}", "-c:v", "libx264", "-crf", "20", "-preset", "medium",
               "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", out]
        subprocess.run(cmd, check=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="sub-folder of output/ that holds the head (default: output/)")
    ap.add_argument("--head", default="talking_head.mp4", help="head video in that folder")
    ap.add_argument("--background", required=True, help="video or image in input/")
    ap.add_argument("--out", default="final.mp4", help="file name to write in that folder")
    ap.add_argument("--corner", choices=["tl", "tr", "bl", "br"], default="br")
    ap.add_argument("--diameter", type=int, default=260)
    ap.add_argument("--margin", type=int, default=40)
    ap.add_argument("--ring", type=int, default=6, help="ring width in pixels, 0 for none")
    ap.add_argument("--ring-colour", default="ffffff", help="hex colour, e.g. 5b2a86")
    a = ap.parse_args(argv)
    run = paths.output_dir(a.run)
    head = paths.input_file(a.head, (run,))
    background = paths.input_file(a.background)
    out = paths.file_in(run, a.out)
    overlay(head, background, out, a.corner, a.diameter, a.margin, a.ring, a.ring_colour)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
