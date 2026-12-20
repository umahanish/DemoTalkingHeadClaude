# How to give the demo

A presenter's guide for showing the talking head live to a class, in person or on Google Meet.
It takes about 15 minutes, plus questions. Everything students see comes from this repo.

---

## 1. The day before

Do all of this on the computer you will present from.

**Setup**

- [ ] Run the setup once (README, section 1) and check that `python -m talkinghead.selftest` ends with `PASS`.
- [ ] Activate the environment in the terminal you will use:
      Windows `.\.venv\Scripts\Activate.ps1`, macOS `source .venv/bin/activate`.

**Files in `input/`** (git-ignored, they stay on your computer)

- [ ] `me.jpg`: your photo, facing the camera, mouth closed. Use only your own photo, or one of someone
      who has agreed to it.
- [ ] `voice.m4a` (or .mp3/.wav): a 30–60 second voice-over for the finished video. Record it with Voice
      Recorder (Windows) or Voice Memos (macOS).
- [ ] `short.m4a`: a **10-second** clip for the live render, so it finishes while students watch.
- [ ] `script.txt` and `short.txt` (optional): the words of each recording, for exact mouth shapes
      (add `--script script.txt` or `--script short.txt` to the commands below).
- [ ] `slide.png`: one slide exported as an image (or a short screen recording), for the overlay.

**Backup videos.** Render these now. If anything fails live, you play them and carry on.

```bash
python -m talkinghead.make --photo me.jpg --audio voice.m4a --out backup --size 720
python -m talkinghead.compose --run backup --background slide.png --out final.mp4 --corner br --diameter 260
python -m talkinghead.make --photo me.jpg --audio short.m4a --out live --preview
```

You now have `output/backup/talking_head.mp4`, `output/backup/final.mp4` and `output/live/keypoints.png`.
Watch both videos once from start to end.

**Screen and sharing**

- [ ] Open these and arrange them before the class:
  1. the terminal in the repo folder, with a large font (Ctrl/Cmd and +),
  2. the file explorer at the repo folder, showing `input/` and `output/`,
  3. a Chrome tab with `output/backup/final.mp4` playing (drag the file into Chrome),
  4. this repo's `README.md` and `docs/HOW-IT-WORKS.md`, open in the browser or VS Code,
  5. Claude Code, started in the repo folder (`claude`).
- [ ] **Google Meet with sound:** a video only plays its sound to students if you present a *Chrome tab*.
      Click **Present now → A tab**, pick the video tab, and make sure **Also share tab audio** is on.
      Sharing a window or the whole screen needs **Also share system audio** instead. On macOS Sequoia, Chrome
      also needs screen and system audio recording permission in System Settings.
      Do a test call with a second device the day before.
- [ ] Turn on Do Not Disturb so no notifications pop up.

---

## 2. Run of the demo (about 15 minutes)

| Time | Show | Say |
|---|---|---|
| 0:00 | The Chrome tab with `final.mp4`, with sound. | "This presenter is me. I never recorded this video, only my voice. It was made from one photo." |
| 1:00 | README: the photo → points → curves → warp → video diagram. | "No GPU, no paid avatar service, no training. It's geometry on one photo, and it runs on this laptop." |
| 3:00 | `output/live/keypoints.png` | "Step one: a small free model from Google, MediaPipe, finds the eyes, brows, lips and chin. That's the only machine-learning model in the pipeline." |
| 4:00 | Terminal: run the live render (below). Point at the frames-per-second counter. | "Step two: a speech recogniser that runs offline finds each sound in my voice, and every sound gets its own mouth shape: closed for m, round for oo, wide for ee. The loudness decides how far the jaw opens." |
| 6:00 | Play `output/live/talking_head.mp4`. | "It rendered in about real time on the CPU." |
| 7:00 | `docs/HOW-IT-WORKS.md`, section 4. | "Every movement is a small, smooth push on the pixels. The jaw drops below the lip line, the eyelids slide down like a curtain, and the head turns a few degrees using a rough depth map. Where the lips part, the inside of the mouth is painted." |
| 9:00 | Terminal: a preview with other settings (below). Open `output/live/preview.jpg`. | "Everything is a dial: mouth size, nods, smile, which side the presenter glances to. Another seed gives another take." |
| 10:00 | Claude Code: type the prompt below. | "This repo has a Claude Code skill. I just say what I want and Claude runs the steps, checks the preview and makes the overlay." |
| 13:00 | Explorer: `.gitignore` and `input/README.md`. | "My photo and voice never go to GitHub. Only animate yourself, or someone who said yes, and say clearly that the video is generated." |
| 14:00 | README, "Limits". | "Without the script the recogniser makes mistakes, it can't turn to profile, and the teeth are drawn, not mine. Those limits are the price of running on a laptop with no training." |

**Live render** (about 15 seconds for 10 seconds of voice):

```bash
python -m talkinghead.make --photo me.jpg --audio short.m4a --out live --keypoints keypoints.json
```

**Other settings** (preview only, a few seconds):

```bash
python -m talkinghead.make --photo me.jpg --audio short.m4a --out live --keypoints keypoints.json --preview --jaw 1.3 --nod 1.4 --seed 21
```

**Claude Code prompt:**

> Make a talking head from me.jpg and short.m4a in input, show me the preview first, then put it bottom-right on slide.png.

Claude Code asks before it runs each command; approve them as they come. This step depends on the network
and takes the longest, so if time is short, show the finished `output/backup/final.mp4` and describe what the
skill does (`.claude/skills/talking-head/SKILL.md`).

---

## 3. Questions students usually ask

| Question | Short answer |
|---|---|
| Is this a deepfake? | It's an animated photo of a person who agreed to it. No neural network invents the pixels; every pixel comes from the photo, moved by formulas. The same consent rules apply as for any synthetic video. |
| Where is the AI? | MediaPipe finds the face points and PocketSphinx finds the speech sounds. Claude Code wrote this repo with me and runs it through the skill. The animation itself is hand-written math. |
| Why don't the lips match each word? | Without a script the recogniser guesses the sounds and gets some wrong. With `--script` it aligns the real words, and the shapes land within a few hundredths of a second. |
| Whose teeth are those? | Nobody's. The photo has a closed mouth, so the tool draws teeth to fit: separate upper and lower teeth, lit to match the face. |
| Can the head turn fully? | No, a few degrees only. It bends one 2-D photo with a rough depth map. |
| Does it need the internet? | Only once, to install the packages and download the 4 MB face model. |
| How fast is it? | About real time at 512 × 512 on four cores. A larger size costs more: 720 × 720 takes about twice as long. |
| Can I use my own photo? | Yes: put it in `input/`. Face the camera, keep your mouth closed, and use even light. |
| How would you make it more realistic? | Neural talking-head models give real lip shapes and head turns, but they need a GPU or a paid service. This demo shows how far plain geometry goes first. |

---

## 4. If something goes wrong

| What you see | What to do |
|---|---|
| Students can't hear the video | You shared a window, not a tab. Stop presenting, then **Present now → A tab**, pick the video tab, and turn on **Also share tab audio**. |
| `No face found` | Use the photo you tested the day before (`me.jpg`). A face turned away, or hands or hair over the mouth, won't work. |
| `ffmpeg was not found` | Open a new terminal (the PATH updates after installing), or play the backup video. |
| `'me.jpg' was not found in input/ or examples/` | Check the file name and that the file is in `input/`. Give only the name, not a path. |
| The render is slow | Use `--size 384` or a shorter clip, or play `output/backup/talking_head.mp4`. |
| Claude Code is slow or asks many questions | Approve the commands, or switch to the backup video and show the skill file instead. |
| Anything else | Play `output/backup/final.mp4` and explain the pipeline from the README diagram. The backup exists for this. |

---

## 5. Afterwards

- On a shared or classroom computer, delete `input/` and `output/` contents when you finish.
- Don't share videos of other people without their agreement.
