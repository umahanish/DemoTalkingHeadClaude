---
name: talking-head
description: Make a talking-head presenter video from one still photo and a voice-over with the DemoTalkingHeadClaude repo (CPU only, no paid service). Use when asked to make a photo talk, create a presenter or narrator video, or put a talking head in the corner of slides or a screen recording.
---

# Talking head from one photo

Repo: https://github.com/umahanish/DemoTalkingHeadClaude. Code in `talkinghead/`, how it works in
`docs/HOW-IT-WORKS.md`. It warps ONE photo with smooth displacement fields (jaw, lips, cheeks, brows,
eyelids, eyes, small head rotations) driven by the voice: a mouth shape per speech sound (PocketSphinx,
offline) and the loudness. Teeth are drawn. CPU only.

## Inputs (ask only for what is missing)

1. **Photo**: front-facing, mouth closed, face at least ~300 px wide. Required.
2. **Voice**: an audio file (mp3/wav/m4a), or a script to voice with `talkinghead.tts`
   (offline, the computer's own voices). If the user has the text of the voice-over, save it as
   `input/script.txt` and add `--script script.txt` for exact per-sound mouth shapes.
3. **Where it goes**: square video only (default), or overlaid on a background video or image
   (corner, diameter, ring colour).
4. Optional: glance side (towards the slides), strength of mouth / nods / smile.

The tool only reads from `input/` (and `examples/`) and only writes to `output/`; give bare file names.
Copy the user's files into `input/` first.

Only animate someone who has agreed to it. Keep their photo and voice in `input/` (git-ignored) and never
commit them, or videos of them, to the repository.

## Steps

```bash
# once (Windows: powershell -ExecutionPolicy Bypass -File scripts\setup.ps1)
bash scripts/setup.sh                       # venv, packages, face model, self-test -> PASS

# activate: source .venv/bin/activate   (Windows: .\.venv\Scripts\Activate.ps1)
python -m talkinghead.make --photo PHOTO --audio VOICE --preview        # [--out RUN] for output/RUN/
#   check output/keypoints.png (dots on eyes, brows, lips, chin) and output/preview.jpg
python -m talkinghead.make --photo PHOTO --audio VOICE --keypoints keypoints.json [--size 720]
# optional overlay: BG in input/, result written next to the head
python -m talkinghead.compose --background BG --out final.mp4 --corner br --diameter 260
```

`scripts/make_talking_head.sh` / `.ps1` run the preview and the full render in one go.

## Rules of thumb

- Always make the preview and look at both check images before the full render.
- If the dots in `keypoints.png` are off, or no face is found, ask for a more front-facing photo.
- Rendering is roughly real time at 512 px on 4 cores; cost grows with `--size` squared.
- Feedback → options: "lips don't match the words" → add `--script`; "teeth look odd" `--no-teeth`;
  "mouth too big" `--jaw 0.8 --lips 0.8`; "more alive" `--nod 1.3 --expressiveness 1.3`;
  "too much head movement" `--nod 0.6 --sway 0.5`; "another take" `--seed N`;
  presenter in the right-hand corner of slides → `--glance left`.
- If anything seems broken, run `python -m talkinghead.selftest` (synthetic face, no photo needed).
