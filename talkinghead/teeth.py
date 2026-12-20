"""Paint the inside of an open mouth: cavity, tongue, lower teeth, upper teeth.

The photo has a closed mouth, so there is nothing to copy; everything here is
drawn, per pixel, inside the opening that ``face.py`` cut between the lips.

* Teeth are separate: incisors, laterals, canines and premolars, each with its
  own width and height, a rounded biting edge and a thin dark gap.
* They are fixed to the head, not the lips: their positions come from the mouth
  at rest, so a wide smile shows more teeth instead of stretching them.
* Upper teeth hang from the upper lip; lower teeth stand on the lower lip and
  sit in shadow. With the jaw almost closed (s, z, sh) the two rows meet.
* Colours: enamel is a warm off-white, scaled only a little by the photo's
  skin brightness, darker towards the corners and under the upper lip.
"""
from __future__ import annotations

import numpy as np

# (outer edge in mouth half-widths, height factor, pointed?) from the middle outwards
UPPER = [(0.19, 1.00, False), (0.34, 0.84, False), (0.48, 0.92, True),
         (0.60, 0.74, False), (0.70, 0.66, False)]
LOWER = [(0.13, 1.00, False), (0.25, 0.96, False), (0.37, 0.98, True), (0.48, 0.78, False)]
ENAMEL = np.array([228, 220, 202], np.float32)      # warm off-white, not paper white


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _row(u: np.ndarray, layout, px_per_u: float):
    """For each column: tooth height factor (0 outside the row) and darkness of the gaps."""
    au = np.abs(u)
    height = np.zeros_like(u)
    gap = np.zeros_like(u)
    inner = 0.0
    for outer, h, pointed in layout:
        inside = (au >= inner) & (au < outer)
        s = np.clip((au - inner) / (outer - inner), 0, 1)        # 0 .. 1 across this tooth
        edge = 1 - 0.35 * np.abs(2 * s - 1) if pointed else 1 - 0.22 * (2 * s - 1) ** 4
        height = np.where(inside, h * edge, height)
        # thin dark line at each side of the tooth, about one pixel wide
        d = np.minimum(au - inner, outer - au) * px_per_u
        gap = np.where(inside, np.exp(-(d / 0.5) ** 2), gap)
        inner = outer
    gap = np.where(au < 0.5 / max(px_per_u, 1), 1.0, gap)        # the middle line
    return height, gap


def paint(rows, top, bot, u, fw, px_per_u, lip, skin_lum, c, teeth=True):
    """RGB of the mouth interior for a box of ``rows`` x columns (one value per column in ``top``).

    ``top``/``bot``: per-column y of the upper and lower lip edge; ``u``: per-column
    position across the resting mouth (-1 .. 1); ``c``: the frame's curve values.
    """
    g = np.maximum(bot - top, 1e-3)                               # opening height per column
    y = rows - top[None, :]                                       # depth below the upper lip
    yb = bot[None, :] - rows                                      # height above the lower lip
    tt = np.clip(y / g[None, :], 0, 1)

    # dark cavity, a little lighter near the lips
    cavity = lip * 0.2 + np.array([8, 0, 0], np.float32)
    inner = cavity * (0.7 + 0.45 * np.abs(2 * tt - 1))[..., None]
    inner = inner * (1 - 0.35 * smoothstep((np.abs(u)[None, :] - 0.5) / 0.4))[..., None]

    # tongue: low in a wide opening, or tip raised behind the teeth for l / th
    tongue_up = float(c.get("tongue", 0))
    tongue_col = lip * 0.78 + np.array([18, 0, 4], np.float32)
    rx = 0.62 + 0.1 * tongue_up
    ry = g * (0.38 + 0.45 * tongue_up)
    ell = (u[None, :] / rx) ** 2 + (yb / np.maximum(ry[None, :], 1e-3)) ** 2
    tongue = smoothstep((1 - ell) / 0.25) * smoothstep((g[None, :] - 0.02 * fw) / (0.02 * fw))
    shade = 0.75 + 0.25 * smoothstep(1 - ell)
    inner = inner * (1 - tongue[..., None]) + (tongue_col * shade[..., None]) * tongue[..., None]
    if not teeth:
        return inner

    bright = float(np.clip(skin_lum / 175.0, 0.6, 1.0))
    enamel = ENAMEL * bright
    side = (1 - 0.6 * np.clip(np.abs(u) / 0.72, 0, 1) ** 1.4)[None, :]   # corners are in shadow

    # lower row: stands on the lower lip, shorter, in shadow
    lo_h, lo_gap = _row(u, LOWER, px_per_u * 0.95)
    hl = np.minimum(g * 0.45, 0.032 * fw) * lo_h
    lo = smoothstep((hl[None, :] - yb) / 1.2 + 0.5) * (hl[None, :] > 0.5)
    lo_shade = side * (0.95 - 0.1 * smoothstep(yb / np.maximum(hl[None, :], 1))) * (1 - 0.3 * lo_gap[None, :])
    inner = inner * (1 - lo[..., None]) + (enamel * lo_shade[..., None]) * lo[..., None]

    # upper row: hangs from the upper lip, in front of everything
    up_h, up_gap = _row(u, UPPER, px_per_u)
    hu = np.minimum(g * 0.62 + 0.004 * fw, 0.052 * fw) * up_h
    up = smoothstep((hu[None, :] - y) / 1.2 + 0.5) * (hu[None, :] > 0.5)
    under_lip = 0.68 + 0.32 * smoothstep(y / max(1.0, 0.009 * fw))          # shadow of the lip
    tip = 1 - 0.08 * smoothstep((y - 0.8 * hu[None, :]) / np.maximum(0.2 * hu[None, :], 1))  # see-through edge
    shine = 1 + 0.1 * np.exp(-((y / np.maximum(hu[None, :], 1) - 0.35) / 0.15) ** 2) * (np.abs(u)[None, :] < 0.3)
    up_shade = side * under_lip * tip * shine * (1 - 0.3 * up_gap[None, :])
    inner = inner * (1 - up[..., None]) + (enamel * up_shade[..., None]) * up[..., None]
    return inner
