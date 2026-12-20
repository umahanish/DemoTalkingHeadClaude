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

## 3. Speech sounds (`visemes.py`)

PocketSphinx recognises the phonemes of the voice-over offline: with only the audio it uses its phoneme
recogniser; with `--script` it first aligns the known words to the audio and takes their phonemes from
its pronouncing dictionary (on a test clip the word starts landed within about 0.05 s of the true ones).
Each phoneme maps to one of 20 mouth shapes (visemes), each a fixed set of values for jaw, spread,
round, upper lip, press (m, b, p), f/v tuck and tongue tip. Every video frame takes the shape of the sound
heard 0.04 s later, because the mouth forms a sound just before it is heard. Without PocketSphinx the
older loudness mouth below is used.

## 4. Animation curves (`motion.py`)

| Curve | Built from |
|---|---|
| `jaw` | With phonemes: the shape's jaw × (0.55 + 0.6 × loudness), and a little below zero for m, b, p so the lips really close; spring ω = 30, ζ = 0.8. Without: loudness^0.75 × the jaw size of the current mouth shape; some quiet troughs between syllables become full closures. |
| `spread`, `round`, `upper` | With phonemes: the values of each sound's shape. Without: each syllable (a loudness peak above 0.25, at least 3 frames apart) draws a mouth shape *ah, eh, ee, oh, oo, ff*. Either way a spring (ω ≈ 20, ζ = 0.9) blends one shape into the next, which is what real speech does (coarticulation). |
| `press`, `fv`, `tongue` | Lips pressed (m, b, p), lower lip under the upper teeth (f, v), tongue tip up (l, th). Phonemes only. |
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

## 5. The displacement field (`face.py`)

For every point `(x, y)` of the cropped photo, `D(x, y) = (dx, dy)` says where it moves. `D` is the sum of:

- **Jaw.** Points below the lip-parting line drop by `0.105 fw × jaw`, a little more towards the chin
  (×1.3), fading on the neck and towards the sides of the face. The line between "moves" and "stays" is
  sharp inside the mouth and wide outside it, so the lips part cleanly while the cheeks bend softly.
  Near the lips the drop is multiplied by `(1 − (u/0.92)²)^0.9` (`u` = −1 … 1 across the mouth), so the
  opening is a lens with closed corners, not a slot.
- **Upper lip.** A band above the line lifts a little on open vowels, which shows the teeth.
- **Press and tuck.** For m, b, p the lips press together; for f, v the lower lip rises under the upper teeth.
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

## 6. Drawing a frame

`D` says where photo points go, but a frame needs the opposite: for each output pixel `p`, the photo
point `q` with `q + D(q) = p`. Eight fixed-point steps find it:

```
q₀ = p ;   q_{k+1} = p − D(q_k)
```

This converges because each term is small and smooth compared with its own size. The photo is sampled at
`q` with bicubic interpolation (`cv2.remap`).

Where the lips part there is nothing in the photo to show. The lip line is pushed through `D` twice
(just above and just below), which gives the new upper and lower edges of the opening. Inside that
shape, drawn anti-aliased, `teeth.py` paints a dark cavity, a tongue, and separate lower and upper teeth.
The teeth are placed by the resting mouth and move with the head, not the lips, so a wide mouth shows
more of them instead of stretching them. Each tooth (incisors, laterals, pointed canines, premolars) has
its own width and height, a rounded biting edge and a thin dark gap. Upper teeth hang from the upper lip
and stand in its shadow at the top; lower teeth stand on the lower lip, shorter and darker; with the jaw
almost shut (s, z, sh) the rows meet. Enamel is a warm off-white, scaled by the cheek brightness of the
photo and darker towards the corners. When the mouth is closed nothing is painted and the frame is the
original photo.

## 7. Video

Frames are rendered in parallel processes and streamed straight into ffmpeg (H.264, yuv420p), with the
voice delayed by `--lead` seconds. No frame files are written to disk.
