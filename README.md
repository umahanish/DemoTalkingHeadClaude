# Demo: Talking Head with Claude

Turn **one still photo** and **one voice-over** into a talking presenter video: the jaw and lips follow
the voice, the eyes blink and glance, the brows lift at the start of phrases, and the head nods and turns
a little. It is plain geometry on the photo: no GPU, no paid avatar service, no model training, no upload.
It runs on an ordinary laptop CPU (about real time at 512 x 512).

![preview](examples/preview.jpg)

*The face above is drawn by code (`talkinghead/synthetic.py`); it is not a real person.
[`examples/example_output.mp4`](examples/example_output.mp4) is the matching video, voiced by a
wordless "babble" track made by the same file.*

Showing it to a class? [docs/DEMO-GUIDE.md](docs/DEMO-GUIDE.md) is a presenter's guide: what to prepare,
a 15-minute run with what to say, the usual student questions, and what to do if something fails.

---

## 1. Set up (once)

You need **Python 3.10–3.12** and **ffmpeg**.

### Windows (PowerShell)

```powershell
winget install Python.Python.3.12        # skip if you already have Python 3.10-3.12
winget install Gyan.FFmpeg               # then close and reopen PowerShell
git clone https://github.com/umahanish/DemoTalkingHeadClaude.git
cd DemoTalkingHeadClaude
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
.\.venv\Scripts\Activate.ps1
```

### macOS (Terminal)

```bash
brew install python@3.12 ffmpeg
git clone https://github.com/umahanish/DemoTalkingHeadClaude.git
cd DemoTalkingHeadClaude
PYTHON=python3.12 bash scripts/setup.sh
source .venv/bin/activate
```

(Linux: `sudo apt install ffmpeg libegl1 libgles2`, then `bash scripts/setup.sh`.)

The setup creates `.venv`, installs the packages in `requirements.txt`, downloads the MediaPipe face
model (about 4 MB) into `models/`, and runs `python -m talkinghead.selftest`, which must end with `PASS`
(its files go to `output/selftest/`).

## 2. Make your talking head

1. Copy your photo and voice-over into the `input/` folder, for example `input/me.jpg` and
   `input/voice.mp3`. That folder is ignored by git, so they never get pushed.
2. Run:

```powershell
# Windows
powershell -ExecutionPolicy Bypass -File scripts\make_talking_head.ps1 me.jpg voice.mp3
```

```bash
# macOS / Linux
bash scripts/make_talking_head.sh me.jpg voice.mp3
```

3. Look at the results in `output/`:
   - `keypoints.png`: the green dots should sit on the eyes, brows, nose, lips and chin.
   - `preview.jpg`: six frames (calm, widest mouth, a blink, a nod, two random).
   - `talking_head.mp4`: the square video with your voice.

The same thing step by step (useful when you want to change options):

```bash
python -m talkinghead.make --photo me.jpg --audio voice.mp3 --preview
python -m talkinghead.make --photo me.jpg --audio voice.mp3 --keypoints keypoints.json --size 720
```

**Where files go.** The tool only reads from `input/` (and the shipped `examples/`) and only writes to
`output/`. Give file names, not paths: `me.jpg`, `input/me.jpg` and `input\me.jpg` all mean the same file.
Add `--out NAME` to keep a run in its own folder, `output/NAME/`. Keeping to these folders means a
command can never read or overwrite files elsewhere on your computer.

### A good photo

- Facing the camera, head and shoulders, **mouth closed**, relaxed face.
- Even light; a plain background bends less when the head moves.
- The face at least ~300 px wide. Phone selfies are fine.
- Avoid big head turns, hands or hair over the mouth, and open-mouth smiles.

### The voice-over

Any audio file works: `voice.m4a` straight from Voice Recorder (Windows) or Voice Memos (macOS), mp3 or
wav. Your own recording sounds best.

**Mouth shapes per speech sound.** PocketSphinx (installed by the setup) recognises the speech sounds in
the voice-over offline, and each sound gets its own mouth: lips pressed for m, b, p; lower lip under the
teeth for f, v; rounded for oo, w; wide for ee; open for ah. For the most exact timing, put the text of
the voice-over in `input/script.txt` and add `--script script.txt`: the words are then aligned to the
audio (English; words not in its dictionary are skipped). `--lipsync loudness` switches back to the
simpler mouth that only follows the loudness. The sounds found are saved in `output/phonemes.json`.

**Teeth.** Your photo has a closed mouth, so the teeth are drawn: separate upper and lower teeth with
gaps and shading, lit to match your face. `--no-teeth` leaves a plain dark opening.

To make a voice-over from a script with the computer's built-in voices,
offline: To make one from a script with the computer's built-in voices,
offline:

```bash
pip install -r requirements-optional.txt
python -m talkinghead.tts --list-voices
python -m talkinghead.tts --text-file script.txt --out voice.wav   # both in input/
```

### Put it on your slides or a screen recording

```bash
python -m talkinghead.compose --background slides.mp4 --out final.mp4 --corner br --diameter 260
```

The background (a video or a png/jpg image) is read from `input/`; the head is `output/talking_head.mp4`
(use `--run NAME` for `output/NAME/`), and `final.mp4` is written next to it. The head sits in a round
window with a ring (`--ring-colour ffffff`, `--ring 0` for none).

## 3. Options

| Option | Default | What it does |
|---|---|---|
| `--size` | 512 | Output is size x size pixels. 720 or 1080 for a full-screen head. |
| `--zoom`, `--shift` | 1, `0,0` | Framing. `--zoom 1.3` is tighter; `--shift 0,0.2` moves the crop down 0.2 face widths. |
| `--jaw`, `--lips` | 1.0 | Mouth opening and lip-shape strength. 0.8 is subtle, 1.3 is wide. |
| `--nod`, `--sway` | 1.0 | Head nods; head turn and tilt between phrases. |
| `--smile` | 1.0 | Warm smile at the start and the end. 0 switches it off. |
| `--expressiveness` | 1.0 | Brow movement. |
| `--glance` | left | Side the presenter sometimes looks to (towards your slides): `left`, `right`, `none`. |
| `--lead`, `--tail` | 0.5, 0.7 | Calm seconds before and after the voice. |
| `--script` | none | Text of the voice-over (in `input/`), for exact per-sound mouth shapes. |
| `--lipsync` | auto | `phonemes` (a shape per speech sound), `loudness` (rhythm only), or `auto`. |
| `--no-teeth` | off | Plain dark mouth opening. |
| `--seed` | 7 | Another number gives another, equally natural, take. |
| `--preview` | off | Only write `preview.jpg`. |
| `--workers` | CPUs − 1 | Parallel processes. |
| `--out` | `output/` | Put this run in `output/NAME/`. |
| `--keypoints` | detect | Reuse a key point file from the output folder, `input/` or `examples/` (skips face detection). |

Feedback to options: "mouth too big" → `--jaw 0.8 --lips 0.8`; "more alive" → `--nod 1.3 --expressiveness 1.3`;
"too much head movement" → `--nod 0.6 --sway 0.5`; "different take" → `--seed 21`.

## 4. Use it with Claude Code

The skill [`.claude/skills/talking-head/SKILL.md`](.claude/skills/talking-head/SKILL.md) teaches Claude
how to run this repo. Open the repo folder in Claude Code and ask, for example:

> Make a talking head from me.jpg and voice.mp3 in input and put it bottom-right on slides.mp4.

Claude Code finds the skill automatically inside this folder. To use it from any folder, copy the
`talking-head` folder to `~/.claude/skills/` (Windows: `%USERPROFILE%\.claude\skills\`).

## 5. How it works

```
photo ─► landmarks.py ─► ~20 named points + face oval + inner lip lines (MediaPipe, CPU)
voice ─► audio.py ─────► loudness per video frame
voice ─► visemes.py ───► speech sounds (PocketSphinx) ─► a mouth shape per sound
                         │
                         ▼
          motion.py ─► 12 curves per frame: jaw, spread, round, upper lip, smile, brows,
                       blink, gaze x/y, yaw, pitch, roll
                         │
                         ▼
          face.py ───► displacement field (sum of smooth local terms) ─► inverse warp
                       ─► mouth opening painted (cavity, teeth, tongue)
                         │
                         ▼
          make.py ───► frames in parallel ─► ffmpeg ─► talking_head.mp4 (+ compose.py overlay)
```

The details, with the formulas, are in [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md). To present it live,
see [docs/DEMO-GUIDE.md](docs/DEMO-GUIDE.md).

| File | What it does |
|---|---|
| `talkinghead/paths.py` | The fixed folders the tool may read (`input/`, `examples/`) and write (`output/`). |
| `talkinghead/landmarks.py` | Finds the face with MediaPipe FaceLandmarker and keeps the points the warp needs. |
| `talkinghead/audio.py` | Decodes the audio with ffmpeg; loudness envelope per frame. |
| `talkinghead/visemes.py` | Speech sounds with PocketSphinx (with `--script`: word alignment) and the mouth shape for each. |
| `talkinghead/teeth.py` | Draws the open mouth: cavity, tongue, separate lower and upper teeth. |
| `talkinghead/motion.py` | Syllables, mouth shapes, blinks, nods, glances, smile as smooth curves. |
| `talkinghead/face.py` | The face model: displacement field, inverse warp, mouth interior. |
| `talkinghead/make.py` | Command line: photo + voice → video or preview. |
| `talkinghead/compose.py` | Round, ringed overlay on a background video or image. |
| `talkinghead/tts.py` | Optional offline text-to-speech with the computer's voices. |
| `talkinghead/synthetic.py` | The drawn test face and the wordless babble voice. |
| `talkinghead/selftest.py` | End-to-end check; prints `PASS`. |

## Limits

- It bends one photo; the head turns a few degrees, never to profile.
- Mouth shapes follow the recognised speech sounds, but recognition without a script makes mistakes,
  and the recogniser knows English only. With `--script` the timing is much closer.
- The inside of the mouth is painted, not taken from the person.
- Tested on Linux in the cloud and on Windows 11 with Python 3.12; macOS not yet.

## Using real people's faces

Only animate a photo of yourself, or of someone who has clearly agreed to it, and say in anything you
publish that the presenter video is generated. Keep photos and voices of real people in `input/`
(ignored by git) and don't commit them to a public repository.

## Credits

Inspired by [AkshayRDeshmukh/TalkingHeadWithClaude](https://github.com/AkshayRDeshmukh/TalkingHeadWithClaude),
which showed the idea of animating one photo with plain math on a CPU. That repository has no licence,
so no code was copied: this is an independent implementation written for this repo.
MediaPipe and its face landmarker model are by Google (Apache-2.0). PocketSphinx and its English models are
by Carnegie Mellon University (BSD-style licence).

No licence has been chosen for this repository yet.
