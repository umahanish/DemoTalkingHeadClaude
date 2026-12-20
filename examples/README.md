# examples/

Everything here is synthetic, made by `python -m talkinghead.synthetic --out examples --seconds 10`:

- `synthetic_face.png`: a face drawn by code, not a real person.
- `synthetic_face.keypoints.json`: its exact key points (so no face detection is needed).
- `babble.wav`: a wordless, speech-like rhythm. It says nothing; it only drives the mouth.
- `example_output.mp4` and `preview.jpg`: the result of

```bash
python -m talkinghead.make --photo examples/synthetic_face.png --audio examples/babble.wav \
       --keypoints examples/synthetic_face.keypoints.json --out output
```
