# How it works

The whole method fits in one sentence: **move the pixels of one photo with a smooth, hand-designed
displacement field whose strength follows the voice.** Everything below explains the pieces. Sizes are
given in *face widths* (`fw`, cheek to cheek in the output square) so the numbers work for any photo.

## 1. Key points (`landmarks.py`)

MediaPipe FaceLandmarker (Google, CPU) finds 478 face points. We keep about 20 named ones (eye corners,
lids and irises, brows, nose tip, mouth corners, lip edges, chin, forehead, cheeks), the face oval and
the upper and lower inner-lip lines. Names with `L`/`R` mean the left/right side of the *image*.
The result is a small JSON file you can inspect, reuse (`--keypoints`) or even write by hand.

The photo is cropped to a square of 2.3 face widths around the face and resized to `--size`.

## 2. Loudness (`audio.py`)

ffmpeg decodes the voice to 16 kHz mono. For every video frame:

1. RMS over a two-frame window centred on the frame,
2. divided by the 95th percentile of the voiced frames (so a quiet and a loud recording behave alike),
3. a noise gate at 0.07,
4. a follower that rises instantly and falls by 45 % per frame, so the mouth opens on time and closes
   a little more softly.

## 3. Animation curves (`motion.py`)

| Curve | Built from |
|---|---|
| `jaw` | loudness^0.75 × the jaw size of the current mouth shape; some quiet troughs between syllables become full closures (m, b, p). Smoothed by a spring (ω = 26 rad/s, ζ = 0.75). |
| `spread`, `round`, `upper` | Each syllable (a loudness peak above 0.25, at least 3 frames apart) draws a mouth shape: *ah, eh, ee, oh, oo, ff* with fixed jaw/spread/round/upper-lip values. A spring (ω = 20, ζ = 0.9) blends one shape into the next, which is what real speech does (coarticulation). |
| `smile` | 0.55 for the first and last two seconds, 0.12 otherwise, eased while the mouth is open. |
| `brow` | a lift at every phrase start and on 30 % of stressed syllables. |
| `blink` | every 2.5–5.5 s at random, plus 35 % of phrase ends; 80 ms to close, 150 ms to open. |
| `gaze_x`, `gaze_y` | small saccades every 0.7–2.2 s, and in half of the phrases longer than 3 s one glance of about a second to the `--glance` side. |
| `pitch` | small nods on half of the stressed syllables (louder than 0.6 and 1.2 × the local average), a settling nod at each phrase end, a slight chin lift at each phrase start; soft-limited to ±4°. |
| `yaw`, `roll` | a new head position per phrase (turning the other way from last time), plus slow random drift. |

Phrases are stretches of speech separated by at least 0.3 s of quiet. All pulses use minimum-jerk
edges `10s³ − 15s⁴ + 6s⁵`, so nothing starts or stops abruptly. `--seed` changes every random choice.

The spring is a damped mass-spring, integrated with four sub-steps per frame:

```
a = ω² (target − y) − 2 ζ ω v ;   v += a dt ;   y += v dt
```

## 4. The displacement field (`face.py`)

For every point `(x, y)` of the cropped photo, `D(x, y) = (dx, dy)` says where it moves. `D` is the sum of:

- **Jaw.** Points below the lip-parting line drop by `0.105 fw × jaw`, a little more towards the chin
  (×1.3), fading on the neck and towards the sides of the face. The line between "moves" and "stays" is
  sharp inside the mouth and wide outside it, so the lips part cleanly while the cheeks bend softly.
  Near the lips the drop is multiplied by `(1 − (u/0.92)²)^0.9` (`u` = −1 … 1 across the mouth), so the
  opening is a lens with closed corners, not a slot.
- **Upper lip.** A band above the line lifts a little on open vowels, which shows the teeth.
- **Mouth corners.** A Gaussian bump at each corner moves out for *spread*, in for *round*, up and out for
  *smile*, and down slightly with the jaw.
- **Cheeks.** Rise with the smile.
- **Brows.** Rise with `brow`; the forehead goes with them.
- **Eyelids.** Each eye is modelled as two arcs. During a blink the skin above the upper arc slides down
  like a curtain (`blink × gap`, ramped in over 2.2 eye heights) and everything inside the eye is pressed
  onto the lower lid (`blink × (y_lower − y)`).
- **Gaze.** The iris area shifts inside the eye opening.
- **Head.** A rough depth map (an ellipsoid for the head plus a bump for the nose) turns 2-D into 2.5-D.
  Each point is rotated about a pivot in the neck by yaw, pitch and roll, and the result is weighted by a
  soft head mask so the shoulders stay put.

## 5. Drawing a frame

`D` says where photo points go, but a frame needs the opposite: for each output pixel `p`, the photo
point `q` with `q + D(q) = p`. Eight fixed-point steps find it:

```
q₀ = p ;   q_{k+1} = p − D(q_k)
```

This converges because each term is small and smooth compared with its own size. The photo is sampled at
`q` with bicubic interpolation (`cv2.remap`).

Where the lips part there is nothing in the photo to show. The lip line is pushed through `D` twice
(just above and just below), which gives the new upper and lower edges of the opening. Inside that
shape, drawn anti-aliased, we paint a dark cavity, an upper row of teeth whose height grows with the
opening, and a hint of tongue in wide openings, all with colours taken from the person's lips so they
match the light. When the mouth is closed nothing is painted and the frame is the original photo.

## 6. Video

Frames are rendered in parallel processes and streamed straight into ffmpeg (H.264, yuv420p), with the
voice delayed by `--lead` seconds. No frame files are written to disk.
