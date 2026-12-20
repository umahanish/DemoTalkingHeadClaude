"""Turn a loudness envelope into smooth per-frame animation curves.

Every curve is a plain numpy array with one value per video frame:

======== ====================================================== ==========
name     meaning                                                range
======== ====================================================== ==========
jaw      how far the mouth is open                              0 .. ~1.1
spread   lips pulled wide ("ee") vs. neutral                    -0.3 .. 1
round    lips rounded and narrowed ("oo")                       0 .. 1
upper    extra upper-lip lift                                   0 .. 1
smile    mouth corners up, cheeks up                            0 .. 1
brow     eyebrows up                                            0 .. 1
blink    upper eyelids closed                                   0 .. 1
gaze_x   eyes look left (-) / right (+)                         -1 .. 1
gaze_y   eyes look up (-) / down (+)                            -1 .. 1
yaw      head turn, degrees                                     ~ +-4
pitch    head nod, degrees (+ = chin down)                      ~ +-4
roll     head tilt, degrees                                     ~ +-2
======== ====================================================== ==========

The ideas are ordinary speech-animation practice: syllables are peaks of the
loudness, each syllable gets a mouth shape, a damped spring blends shapes into
each other (coarticulation), stressed syllables get small nods, phrases are
separated by pauses, blinks come at random intervals and at phrase ends.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CURVES = ("jaw", "spread", "round", "upper", "smile", "brow", "blink",
          "gaze_x", "gaze_y", "yaw", "pitch", "roll")

# mouth shape: (jaw scale, spread, round, upper-lip lift, probability)
MOUTH_SHAPES = {
    "ah": (1.00, 0.10, 0.00, 0.30, 0.30),
    "eh": (0.65, 0.65, 0.00, 0.45, 0.22),
    "ee": (0.42, 1.00, 0.00, 0.55, 0.12),
    "oh": (0.80, -0.20, 0.80, 0.20, 0.16),
    "oo": (0.40, -0.30, 1.00, 0.10, 0.10),
    "ff": (0.28, 0.20, 0.00, 0.50, 0.10),
}


@dataclass
class Style:
    jaw: float = 1.0             # mouth opening strength
    lips: float = 1.0            # spread / round strength
    nod: float = 1.0             # nod strength
    sway: float = 1.0            # head turn and tilt between phrases
    smile: float = 1.0           # warmth at the start and end
    expressiveness: float = 1.0  # brows
    glance: str = "left"         # left | right | none: occasional look-away side
    seed: int = 7


def spring(target: np.ndarray, fps: float, omega: float, zeta: float, steps: int = 4) -> np.ndarray:
    """Follow ``target`` with a damped mass-spring (semi-implicit Euler, sub-stepped)."""
    dt = 1.0 / fps / steps
    y, v = float(target[0]), 0.0
    out = np.empty(len(target))
    for i, x in enumerate(target):
        for _ in range(steps):
            a = omega * omega * (x - y) - 2 * zeta * omega * v
            v += a * dt
            y += v * dt
        out[i] = y
    return out


def bump(n: int, fps: float, t0: float, rise: float, hold: float, fall: float) -> np.ndarray:
    """Smooth 0 -> 1 -> 0 pulse starting at ``t0`` seconds (minimum-jerk edges)."""
    t = np.arange(n) / fps

    def mj(s):
        s = np.clip(s, 0, 1)
        return s ** 3 * (10 - 15 * s + 6 * s * s)

    up = mj((t - t0) / max(rise, 1e-3))
    down = 1 - mj((t - t0 - rise - hold) / max(fall, 1e-3))
    return np.minimum(up, down)


def syllables(env: np.ndarray, min_gap: int = 3, floor: float = 0.25) -> list[int]:
    peaks = [i for i in range(1, len(env) - 1)
             if env[i] > floor and env[i] >= env[i - 1] and env[i] > env[i + 1]]
    kept: list[int] = []
    for p in sorted(peaks, key=lambda i: -env[i]):
        if all(abs(p - k) >= min_gap for k in kept):
            kept.append(p)
    return sorted(kept)


def phrases(env: np.ndarray, fps: float, quiet: float = 0.06, min_pause: float = 0.3) -> list[tuple[int, int]]:
    """Speech segments (start, end) separated by pauses of at least ``min_pause`` s."""
    talking = env > quiet
    segs, start, silent = [], None, 0
    for i, on in enumerate(talking):
        if on:
            if start is None:
                start = i
            silent = 0
        elif start is not None:
            silent += 1
            if silent >= min_pause * fps:
                segs.append((start, i - silent + 1))
                start, silent = None, 0
    if start is not None:
        segs.append((start, len(env)))
    return [(s, e) for s, e in segs if e - s >= 0.15 * fps]


class _Ctx:
    """What every curve builder needs: frame rate, padded loudness, syllables, phrases."""

    def __init__(self, env: np.ndarray, fps: float, st: Style):
        self.env, self.fps, self.st = env, fps, st
        self.n = len(env)
        self.t = np.arange(self.n) / fps
        self.rng = np.random.default_rng(st.seed)
        self.syl = syllables(env)
        self.phr = phrases(env, fps)
        k = int(1.2 * fps)
        local = np.convolve(env, np.ones(k) / k, mode="same")
        self.stressed = [p for p in self.syl if env[p] > 0.6 and env[p] > 1.2 * local[p]]


def _mouth(c: _Ctx) -> dict[str, np.ndarray]:
    """Mouth shape per syllable, held until the midpoint to the next one."""
    n, env, rng = c.n, c.env, c.rng
    names = list(MOUTH_SHAPES)
    probs = np.array([MOUTH_SHAPES[k][4] for k in names])
    jaw_scale = np.full(n, 0.8)
    spread_t, round_t, upper_t = np.zeros(n), np.zeros(n), np.zeros(n)
    bounds = [0] + [(a + b) // 2 for a, b in zip(c.syl, c.syl[1:])] + [n]
    for k in range(len(c.syl)):
        shape = MOUTH_SHAPES[names[rng.choice(len(names), p=probs / probs.sum())]]
        sl = slice(bounds[k], bounds[k + 1])
        jaw_scale[sl], spread_t[sl], round_t[sl], upper_t[sl] = shape[:4]
    jaw_t = np.clip(env, 0, 1.2) ** 0.75 * jaw_scale
    # short lip closures (m, b, p) in some troughs between syllables
    for a, b in zip(c.syl, c.syl[1:]):
        trough = a + int(np.argmin(env[a:b]))
        if env[trough] < 0.15 and rng.random() < 0.4:
            jaw_t[trough] = 0.0
    speaking = (spring((env > 0.06).astype(float), c.fps, 8, 1.0) > 0.3).astype(float)
    jaw = np.clip(spring(jaw_t, c.fps, 26, 0.75), 0, 1.25) * c.st.jaw
    return {
        "jaw": jaw,
        "spread": spring(spread_t * speaking, c.fps, 20, 0.9) * c.st.lips,
        "round": np.clip(spring(round_t * speaking, c.fps, 20, 0.9), 0, 1) * c.st.lips,
        "upper": np.clip(spring(upper_t * speaking * jaw, c.fps, 20, 0.9), 0, 1),
    }


def _smile(c: _Ctx, jaw: np.ndarray) -> np.ndarray:
    """Warm at the start and the end, eased while talking."""
    target = np.full(c.n, 0.12)
    target[c.t < 2.0] = 0.55
    target[c.t > c.t[-1] - 2.0] = 0.55
    return np.clip(spring(target, c.fps, 3, 1.0) * (1 - 0.45 * jaw), 0, 1) * c.st.smile


def _brows(c: _Ctx) -> np.ndarray:
    """Lift at phrase starts and on some stressed syllables."""
    brow = np.zeros(c.n)
    for s, _ in c.phr:
        brow = np.maximum(brow, 0.7 * bump(c.n, c.fps, s / c.fps - 0.1, 0.15, 0.25, 0.6))
    for p in c.stressed:
        if c.rng.random() < 0.3:
            brow = np.maximum(brow, 0.45 * bump(c.n, c.fps, p / c.fps - 0.1, 0.12, 0.1, 0.35))
    return np.clip(spring(brow, c.fps, 12, 0.9), 0, 1) * c.st.expressiveness


def _blinks(c: _Ctx) -> np.ndarray:
    """Random every 2.5-5.5 s, plus some phrase ends; never two within 0.8 s."""
    times = []
    tb = c.rng.uniform(1.0, 2.5)
    while tb < c.t[-1] - 0.3:
        times.append(tb)
        tb += c.rng.uniform(2.5, 5.5)
    times += [e / c.fps + 0.05 for _, e in c.phr if c.rng.random() < 0.35]
    blink = np.zeros(c.n)
    last = -9.0
    for tb in sorted(times):
        if tb - last >= 0.8:
            last = tb
            blink = np.maximum(blink, bump(c.n, c.fps, tb, 0.08, 0.03, 0.15))
    return np.clip(blink, 0, 0.97)


def _gaze(c: _Ctx) -> tuple[np.ndarray, np.ndarray]:
    """Small saccades, plus an occasional glance aside in long phrases."""
    gx, gy = np.zeros(c.n), np.zeros(c.n)
    ts = 0.0
    while ts < c.t[-1]:
        dur = c.rng.uniform(0.7, 2.2)
        sl = (c.t >= ts) & (c.t < ts + dur)
        gx[sl], gy[sl] = c.rng.normal(0, 0.22), c.rng.normal(0, 0.15)
        ts += dur
    if c.st.glance in ("left", "right"):
        side = -1.0 if c.st.glance == "left" else 1.0
        long_phrases = [(s, e) for s, e in c.phr if (e - s) / c.fps > 3.0]
        for s, e in long_phrases:
            if c.rng.random() < 0.5:
                g0 = c.rng.uniform(s / c.fps + 0.5, e / c.fps - 1.6)
                sl = (c.t >= g0) & (c.t < g0 + c.rng.uniform(0.8, 1.4))
                gx[sl], gy[sl] = 0.9 * side, 0.1
    return (np.clip(spring(gx, c.fps, 40, 1.0), -1, 1),
            np.clip(spring(gy, c.fps, 40, 1.0), -1, 1))


def _nods(c: _Ctx) -> np.ndarray:
    """Stressed syllables, a settle at phrase ends, a small lift at phrase starts."""
    pitch = np.zeros(c.n)
    for p in c.stressed:
        if c.rng.random() < 0.5:
            pitch += c.rng.uniform(1.2, 2.6) * bump(c.n, c.fps, p / c.fps - 0.12, 0.16, 0.04, 0.3)
    for s, e in c.phr:
        pitch -= 1.0 * bump(c.n, c.fps, s / c.fps - 0.2, 0.25, 0.1, 0.4)
        pitch += c.rng.uniform(2.0, 3.0) * bump(c.n, c.fps, e / c.fps - 0.15, 0.25, 0.05, 0.55)
    pitch = spring(pitch, c.fps, 12, 0.9)
    return 4.0 * np.tanh(pitch / 4.0) * c.st.nod


def _drift(c: _Ctx, sigma: float, theta: float = 1.2) -> np.ndarray:
    """Slow random wander (Ornstein-Uhlenbeck)."""
    x, out, dt = 0.0, np.empty(c.n), 1 / c.fps
    for i in range(c.n):
        x += -theta * x * dt + sigma * np.sqrt(dt) * c.rng.normal()
        out[i] = x
    return out


def _turns(c: _Ctx) -> tuple[np.ndarray, np.ndarray]:
    """A new head position per phrase (turning the other way from last time)."""
    yaw_t, roll_t = np.zeros(c.n), np.zeros(c.n)
    prev = 0.0
    for s, _ in c.phr:
        y = -np.sign(prev or 1) * c.rng.uniform(0.6, 2.5)
        yaw_t[s:], roll_t[s:] = y, c.rng.uniform(-1.4, 1.4)
        prev = y
    return spring(yaw_t, c.fps, 3.5, 1.0), spring(roll_t, c.fps, 3.5, 1.0)


def build(env_voice: np.ndarray, fps: float, lead: float = 0.5, tail: float = 0.7,
          style: Style | None = None) -> dict[str, np.ndarray]:
    """All curves for a video of ``lead + voice + tail`` seconds."""
    st = style or Style()
    n_lead, n_tail = int(round(lead * fps)), int(round(tail * fps))
    c = _Ctx(np.concatenate([np.zeros(n_lead), env_voice, np.zeros(n_tail)]), fps, st)
    curves = _mouth(c)
    curves["smile"] = _smile(c, curves["jaw"])
    curves["brow"] = _brows(c)
    curves["blink"] = _blinks(c)
    curves["gaze_x"], curves["gaze_y"] = _gaze(c)
    pitch = _nods(c)
    yaw, roll = _turns(c)
    curves["yaw"] = (yaw + _drift(c, 0.6)) * st.sway
    curves["roll"] = (roll + _drift(c, 0.35)) * st.sway
    curves["pitch"] = pitch + _drift(c, 0.4) * st.sway
    return curves
