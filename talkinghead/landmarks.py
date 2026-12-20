"""Find the face in a photo and save a small set of named key points.

The rest of the pipeline only needs about 20 named points plus three outlines
(face oval, upper and lower inner lip). They come from one of two places:

* ``detect``     MediaPipe FaceLandmarker (CPU) on a real photo, or
* ``synthetic``  the exact points of the procedurally drawn test face.

Usage::

    python -m talkinghead.landmarks --photo me.jpg --out me.keypoints.json

The photo is read from input/ (or examples/), the JSON is written to output/,
with ``<out>.png`` beside it: a check image with the points drawn on the photo.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

import numpy as np

from . import paths

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_MODEL = os.path.join(paths.MODELS, "face_landmarker.task")

# MediaPipe face mesh indices -> our names. "L"/"R" mean the LEFT / RIGHT side of
# the IMAGE (not of the person).
MP_POINTS = {
    "eyeL_out": 33, "eyeL_in": 133, "eyeL_top": 159, "eyeL_bot": 145, "eyeL_iris": 468,
    "eyeR_in": 362, "eyeR_out": 263, "eyeR_top": 386, "eyeR_bot": 374, "eyeR_iris": 473,
    "browL": 105, "browR": 334,
    "nose_tip": 1,
    "mouth_l": 61, "mouth_r": 291,
    "lip_top": 0, "lip_bot": 17, "lip_in_top": 13, "lip_in_bot": 14,
    "chin": 152, "forehead": 10, "face_l": 234, "face_r": 454,
}
MP_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
           400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
           54, 103, 67, 109]
MP_LIP_UP = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
MP_LIP_LO = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]

REQUIRED = list(MP_POINTS)


def load_photo(path: str) -> np.ndarray:
    """Read a photo as RGB uint8, honouring the phone's EXIF rotation."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(im).copy()


def ensure_model(path: str = DEFAULT_MODEL) -> str:
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"downloading the MediaPipe face model to {path} ...", file=sys.stderr)
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def detect(photo: np.ndarray, model: str = DEFAULT_MODEL) -> dict:
    """Run MediaPipe FaceLandmarker and return our key point dictionary."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=ensure_model(model)), num_faces=1)
    with vision.FaceLandmarker.create_from_options(opts) as det:
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                  data=np.ascontiguousarray(photo)))
    if not res.face_landmarks:
        raise SystemExit("No face found. Use a front-facing photo with the whole face visible.")
    h, w = photo.shape[:2]
    lm = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], dtype=float)

    def pts(idx):
        return lm[idx].round(2).tolist()

    return {
        "image_size": [w, h],
        "source": "mediapipe",
        "points": {k: pts(i) for k, i in MP_POINTS.items()},
        "oval": pts(MP_OVAL),
        "lip_inner_upper": pts(MP_LIP_UP),
        "lip_inner_lower": pts(MP_LIP_LO),
    }


def validate(kp: dict) -> None:
    missing = [k for k in REQUIRED if k not in kp.get("points", {})]
    for key in ("oval", "lip_inner_upper", "lip_inner_lower"):
        if len(kp.get(key, [])) < 3:
            missing.append(key)
    if missing:
        raise SystemExit(f"key point file is missing: {', '.join(missing)}")


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        kp = json.load(f)
    validate(kp)
    return kp


def save(kp: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(kp, f, indent=1)


def draw_check(photo: np.ndarray, kp: dict) -> np.ndarray:
    """Return a copy of the photo with the key points drawn, for a quick visual check."""
    import cv2

    img = cv2.cvtColor(photo, cv2.COLOR_RGB2BGR)
    fw = np.linalg.norm(np.subtract(kp["points"]["face_r"], kp["points"]["face_l"]))
    r = max(2, int(fw / 120))
    for name in ("oval", "lip_inner_upper", "lip_inner_lower"):
        poly = np.array(kp[name], dtype=np.int32)
        cv2.polylines(img, [poly], name == "oval", (255, 200, 0), max(1, r // 2), cv2.LINE_AA)
    for (x, y) in kp["points"].values():
        cv2.circle(img, (int(x), int(y)), r, (0, 255, 0), -1, cv2.LINE_AA)
    return img


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photo", required=True, help="photo file name in input/")
    ap.add_argument("--out", default="keypoints.json", help="key point JSON to write in output/")
    a = ap.parse_args(argv)

    import cv2

    photo = load_photo(paths.input_file(a.photo))
    out = paths.file_in(paths.output_dir(), a.out)
    kp = detect(photo)
    save(kp, out)
    cv2.imwrite(os.path.splitext(out)[0] + ".png", draw_check(photo, kp))
    print(f"wrote {out} (check the dots in {os.path.splitext(out)[0]}.png)")


if __name__ == "__main__":
    main()
