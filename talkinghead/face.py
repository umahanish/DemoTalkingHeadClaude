"""The face model: a smooth displacement field over the photo, one term per movement.

For a frame with curve values ``c`` (see ``motion.CURVES``) the field
``D(x, y) = (dx, dy)`` says where each point of the still photo moves to. It is
a sum of small, local, smooth terms (jaw, lips, cheeks, brows, eyelids, eyes,
head rotation). To draw the frame we need the inverse: for every output pixel
``p`` find the photo point ``q`` with ``q + D(q) = p``. A few fixed-point steps
``q <- p - D(q)`` find it because every term is gentle compared with its size.
Where the lips part there is no photo to show, so the mouth opening is painted
(dark cavity, upper teeth, a hint of tongue).

All sizes are expressed in "face widths" (``fw``, cheek to cheek), so the same
numbers work for any photo size. See docs/HOW-IT-WORKS.md for the drawings.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import teeth as teeth_mod


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


class Face:
    """A cropped, resized portrait plus everything needed to animate it."""

    def __init__(self, photo: np.ndarray, kp: dict, size: int = 512,
                 zoom: float = 1.0, shift: tuple[float, float] = (0.0, 0.0)):
        P = {k: np.array(v, dtype=float) for k, v in kp["points"].items()}
        fw_photo = np.linalg.norm(P["face_r"] - P["face_l"])
        cx = (P["face_l"][0] + P["face_r"][0]) / 2
        cy = (P["forehead"][1] + P["chin"][1]) / 2 + 0.12 * fw_photo
        side = 2.3 * fw_photo / zoom
        cx += shift[0] * fw_photo
        cy += shift[1] * fw_photo
        x0, y0 = cx - side / 2, cy - side / 2
        # keep the square inside the photo where it fits, so no edge is smeared
        H, W = photo.shape[:2]
        if side <= W:
            x0 = float(np.clip(x0, 0, W - side))
        if side <= H:
            y0 = float(np.clip(y0, 0, H - side))
        scale = size / side
        # crop (mirroring the edge if the square is wider than the photo), resize to size x size
        M = np.array([[scale, 0, -x0 * scale], [0, scale, -y0 * scale]], dtype=np.float64)
        self.img = cv2.warpAffine(photo, M, (size, size), flags=cv2.INTER_AREA,
                                  borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
        self.size = size

        def tr(a):
            a = np.asarray(a, dtype=float)
            return np.stack([(a[..., 0] - x0) * scale, (a[..., 1] - y0) * scale], -1)

        self.P = {k: tr(v) for k, v in P.items()}
        self.oval = tr(kp["oval"])
        up, lo = tr(kp["lip_inner_upper"]), tr(kp["lip_inner_lower"])
        self.fw = fw_photo * scale
        self._geometry(up, lo)
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        self.gx, self.gy = xx, yy
        self._depth_and_mask()

    # ------------------------------------------------------------------ setup
    def _geometry(self, up: np.ndarray, lo: np.ndarray) -> None:
        P, fw = self.P, self.fw
        self.ml, self.mr = P["mouth_l"], P["mouth_r"]
        self.mc = (self.ml + self.mr) / 2
        self.mw = max(np.linalg.norm(self.mr - self.ml) / 2, 0.05 * fw)
        # parting line: for each x, mean of upper and lower inner lip
        xs = np.linspace(self.ml[0], self.mr[0], 41)
        yu = np.interp(xs, *self._sorted(up))
        yl = np.interp(xs, *self._sorted(lo))
        self.line_x = xs
        self.line_y = (yu + yl) / 2
        self.closed_gap = float(np.max(yl - yu))  # a slightly open mouth in the photo
        # eyes: centre, half width, upper/lower arc heights
        self.eyes = []
        for s in ("L", "R"):
            a, b = P[f"eye{s}_out"], P[f"eye{s}_in"]
            c = (a + b) / 2
            hw = abs(b[0] - a[0]) / 2
            hu = max(c[1] - P[f"eye{s}_top"][1], 0.01 * fw)
            hl = max(P[f"eye{s}_bot"][1] - c[1], 0.008 * fw)
            self.eyes.append(dict(c=c, hw=hw, hu=hu, hl=hl, iris=P[f"eye{s}_iris"],
                                  brow=P[f"brow{s}"]))

    @staticmethod
    def _sorted(pts):
        o = np.argsort(pts[:, 0])
        return pts[o, 0], pts[o, 1]

    def line_y_at(self, x):
        return np.interp(x, self.line_x, self.line_y)

    def _depth_and_mask(self) -> None:
        P, fw = self.P, self.fw
        top, chin = P["forehead"][1], P["chin"][1]
        self.hc = np.array([(P["face_l"][0] + P["face_r"][0]) / 2, (top + chin) / 2])
        a, b = 0.55 * fw, 0.62 * (chin - top)
        ex = (self.gx - self.hc[0]) / a
        ey = (self.gy - self.hc[1]) / b
        z = 0.6 * fw * np.sqrt(np.clip(1 - ex * ex - ey * ey, 0, None))
        nt = P["nose_tip"]
        z += 0.12 * fw * np.exp(-((self.gx - nt[0]) ** 2 + (self.gy - nt[1]) ** 2) / (2 * (0.07 * fw) ** 2))
        k = int(0.05 * fw) | 1
        self.depth = cv2.GaussianBlur(z.astype(np.float32), (k * 4 + 1, k * 4 + 1), k)
        # head mask: face ellipse grown to cover hair and ears, fading into the neck
        rho = np.sqrt((ex / 1.3) ** 2 + (ey / 1.3) ** 2)
        self.head = (1 - smoothstep((rho - 0.85) / 0.45)).astype(np.float32)
        self.pivot = np.array([self.hc[0], chin + 0.3 * fw])

    # ------------------------------------------------------------------ field
    def field(self, c: dict, x: np.ndarray, y: np.ndarray, depth=None, head=None):
        """Forward displacement (dx, dy) at points (x, y) for curve values ``c``."""
        fw = self.fw
        dx = np.zeros_like(x, dtype=np.float32)
        dy = np.zeros_like(y, dtype=np.float32)
        jaw = float(c.get("jaw", 0))
        smile = float(c.get("smile", 0))

        # --- jaw: everything below the lip line drops, most at the chin
        yl = self.line_y_at(x)
        u = (x - self.mc[0]) / self.mw
        au = np.abs(u)
        width = 0.007 * fw + (0.11 * fw - 0.007 * fw) * smoothstep((au - 0.8) / 0.7)
        below = smoothstep((y - yl) / width + 0.5)
        chin_y = self.P["chin"][1]
        t = np.clip((y - yl) / np.maximum(chin_y - yl, 1.0), 0, 1)
        hx = np.exp(-((x - self.mc[0]) / (0.42 * fw)) ** 4)
        near = np.exp(-((y - yl) / (0.05 * fw)) ** 2)
        lens = np.clip(1 - (u / 0.92) ** 2, 0, 1) ** 0.9
        taper = 1 - near * (1 - lens)
        neck = np.where(y > chin_y, np.exp(-((y - chin_y) / (0.2 * fw)) ** 2), 1.0)
        dy += jaw * 0.105 * fw * below * hx * taper * (1 + 0.3 * t) * neck

        # --- upper lip lift (shows teeth on open vowels)
        up = float(c.get("upper", 0)) * 0.012 * fw + jaw * 0.004 * fw
        gu = np.exp(-((x - self.mc[0]) / (0.9 * self.mw)) ** 2 - ((y - (yl - 0.03 * fw)) / (0.035 * fw)) ** 2)
        dy -= up * gu * (1 - below)

        # --- lips pressed together (m, b, p) and lower lip tucked under the teeth (f, v)
        press, fv = float(c.get("press", 0)), float(c.get("fv", 0))
        if press or fv:
            lips = np.exp(-((x - self.mc[0]) / (0.95 * self.mw)) ** 4)
            near_line = np.exp(-((y - yl) / (0.035 * fw)) ** 2)
            dy += press * 0.004 * fw * lips * near_line * (1 - below)        # upper lip down
            dy -= press * 0.004 * fw * lips * near_line * below              # lower lip up
            dy -= fv * 0.014 * fw * lips * np.exp(-((y - yl - 0.02 * fw) / (0.03 * fw)) ** 2) * below

        # --- mouth corners: spread / round / smile, and they follow the jaw a little
        spread, rnd = float(c.get("spread", 0)), float(c.get("round", 0))
        for corner, side in ((self.ml, -1.0), (self.mr, 1.0)):
            g = np.exp(-((x - corner[0]) ** 2 + (y - corner[1]) ** 2) / (2 * (0.065 * fw) ** 2))
            dx += side * (0.03 * spread - 0.045 * rnd + 0.022 * smile) * fw * g
            dy += (-0.024 * smile + 0.018 * jaw) * fw * g

        # --- cheeks up with a smile
        for e, side in zip(self.eyes, (-1.0, 1.0)):
            cc = e["c"] + np.array([side * 0.05 * fw, 0.2 * fw])
            g = np.exp(-((x - cc[0]) ** 2 + (y - cc[1]) ** 2) / (2 * (0.09 * fw) ** 2))
            dy -= smile * 0.018 * fw * g

        # --- brows and forehead up
        brow = float(c.get("brow", 0))
        if brow:
            for e in self.eyes:
                b = e["brow"]
                g = np.exp(-((x - b[0]) / (0.14 * fw)) ** 2 - ((y - b[1]) / (0.09 * fw)) ** 2)
                dy -= brow * 0.022 * fw * g

        # --- eyes: gaze (iris shift) and blink (upper-lid curtain)
        for e in self.eyes:
            ex_, ey_ = self._eye(e, c, x, y)
            dx += ex_
            dy += ey_

        # --- head rotation about a pivot in the neck, using the rough depth map
        yaw, pitch, roll = (math.radians(float(c.get(k, 0))) for k in ("yaw", "pitch", "roll"))
        if yaw or pitch or roll:
            if depth is None:
                mx = x.astype(np.float32).reshape(1, -1)
                my = y.astype(np.float32).reshape(1, -1)
                depth = cv2.remap(self.depth, mx, my, cv2.INTER_LINEAR).reshape(x.shape)
                head = cv2.remap(self.head, mx, my, cv2.INTER_LINEAR).reshape(x.shape)
            X = x - self.pivot[0]
            Y = y - self.pivot[1]
            Z = depth - 0.35 * fw
            X1 = X * math.cos(yaw) + Z * math.sin(yaw)
            Z1 = -X * math.sin(yaw) + Z * math.cos(yaw)
            Y2 = Y * math.cos(pitch) + Z1 * math.sin(pitch)
            X3 = X1 * math.cos(roll) - Y2 * math.sin(roll)
            Y3 = X1 * math.sin(roll) + Y2 * math.cos(roll)
            dx += (X3 - X) * head
            dy += (Y3 - Y) * head
        return dx, dy

    @staticmethod
    def _eye(e: dict, c: dict, x, y):
        """Displacement for one eye: the iris shifts with the gaze, the upper lid slides down to blink."""
        dx = np.zeros_like(x, dtype=np.float32)
        dy = np.zeros_like(y, dtype=np.float32)
        blink = float(c.get("blink", 0))
        gx, gy = float(c.get("gaze_x", 0)), float(c.get("gaze_y", 0))
        ex = (x - e["c"][0]) / e["hw"]
        inside = np.clip(1 - ex * ex, 0, 1)
        yu = e["c"][1] - e["hu"] * np.sqrt(inside)
        ylo = e["c"][1] + e["hl"] * np.sqrt(inside)
        if gx or gy:
            ir = e["iris"]
            r = 0.5 * (e["hu"] + e["hl"])
            g = np.exp(-((x - ir[0]) / (0.6 * e["hw"])) ** 2 - ((y - ir[1]) / (1.1 * r)) ** 2)
            band = smoothstep((y - yu) / (0.25 * r + 1e-3)) * smoothstep((ylo - y) / (0.25 * r + 1e-3))
            dx += gx * 0.17 * e["hw"] * g * band
            dy += gy * 0.12 * r * g * band
        if blink > 0:
            gap = ylo - yu
            span = 2.2 * (e["hu"] + e["hl"])
            above = blink * gap * smoothstep((y - (yu - span)) / span)
            inband = blink * (ylo - y)
            dy += np.where(y < yu, above, np.where(y <= ylo, inband, 0.0)).astype(np.float32)
        return dx, dy

    # ----------------------------------------------------------------- render
    def render(self, c: dict, iters: int = 8, teeth: bool = True) -> np.ndarray:
        """One RGB uint8 frame for curve values ``c``."""
        gx, gy = self.gx, self.gy
        Dx, Dy = self.field(c, gx, gy, depth=self.depth, head=self.head)
        Dx = Dx.astype(np.float32)
        Dy = Dy.astype(np.float32)
        qx, qy = gx.copy(), gy.copy()
        for _ in range(iters):
            dx = cv2.remap(Dx, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            dy = cv2.remap(Dy, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            qx, qy = gx - dx, gy - dy
        out = cv2.remap(self.img, qx, qy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        out = self._mouth(out, c, teeth)
        return np.clip(out, 0, 255).astype(np.uint8)

    def lip_edges(self, c: dict) -> tuple[np.ndarray, np.ndarray]:
        """Upper and lower lip edges of the opening for curve values ``c``: two (n, 2) arrays."""
        xs, ys, eps = self.line_x, self.line_y, 1.0
        xa = np.concatenate([xs, xs]).astype(np.float32)
        ya = np.concatenate([ys - eps, ys + eps]).astype(np.float32)
        dx, dy = self.field(c, xa, ya)
        n = len(xs)
        # sample just above / below the line, then take the offset back out so a
        # closed mouth gives a zero gap
        upper = np.stack([xa[:n] + dx[:n], ya[:n] + dy[:n] + eps], -1)
        lower = np.stack([xa[n:] + dx[n:], ya[n:] + dy[n:] - eps], -1)
        return upper, lower

    def _mouth(self, out, c, teeth):
        """Paint the inside of the mouth where the lips have parted."""
        fw = self.fw
        xs = self.line_x
        upper, lower = self.lip_edges(c)
        gap = lower[:, 1] - upper[:, 1]
        if gap.max() < 1.0:
            return out
        x0 = int(max(0, np.floor(min(upper[:, 0].min(), lower[:, 0].min())) - 2))
        x1 = int(min(self.size, np.ceil(max(upper[:, 0].max(), lower[:, 0].max())) + 3))
        y0 = int(max(0, np.floor(upper[:, 1].min()) - 2))
        y1 = int(min(self.size, np.ceil(lower[:, 1].max()) + 3))
        if x1 <= x0 or y1 <= y0:
            return out
        # anti-aliased mask of the opening (drawn 4x larger, then shrunk)
        ss = 4
        poly = np.concatenate([upper, lower[::-1]]) - [x0, y0]
        big = np.zeros(((y1 - y0) * ss, (x1 - x0) * ss), np.uint8)
        cv2.fillPoly(big, [np.round(poly * ss).astype(np.int32)], 255, cv2.LINE_AA)
        mask = cv2.resize(big, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        # per-column top and bottom of the opening
        cols = np.arange(x0, x1) + 0.5
        top = np.interp(cols, upper[:, 0], upper[:, 1])
        bot = np.interp(cols, lower[:, 0], lower[:, 1])
        rows = (np.arange(y0, y1) + 0.5)[:, None]

        # teeth are fixed to the head: place them by the resting mouth, moved with the head
        head_dx = float(np.mean(upper[:, 0] - xs))
        u = (cols - self.mc[0] - head_dx) / self.mw
        inner = teeth_mod.paint(rows, top, bot, u, fw, self.mw, self._lip_colour(),
                                self._skin_lum(), c, teeth)
        region = out[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = region * (1 - mask[..., None]) + inner * mask[..., None]
        return out

    def _skin_lum(self) -> float:
        """Brightness of the cheeks, so the teeth match the photo's light."""
        if not hasattr(self, "_skinl"):
            vals = []
            for e in self.eyes:
                cx, cy = (e["c"] + np.array([0, 0.22 * self.fw])).astype(int)
                r = max(2, int(0.03 * self.fw))
                patch = self.img[max(0, cy - r): cy + r, max(0, cx - r): cx + r].reshape(-1, 3)
                if len(patch):
                    vals.append(float(np.median(patch @ np.array([0.3, 0.59, 0.11], np.float32))))
            self._skinl = float(np.mean(vals)) if vals else 130.0
        return self._skinl

    def _lip_colour(self) -> np.ndarray:
        if not hasattr(self, "_lipc"):
            cx, cy = self.mc
            y = int(cy + 0.035 * self.fw)
            r = max(2, int(0.02 * self.fw))
            x0, x1 = int(cx - 2 * r), int(cx + 2 * r)
            patch = self.img[max(0, y - r): y + r, max(0, x0): x1].reshape(-1, 3)
            self._lipc = np.median(patch, 0).astype(np.float32) if len(patch) else np.array([150, 90, 90], np.float32)
        return self._lipc
