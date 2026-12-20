# Demo: Talking Head with Claude

Turn **one still photo** and **one voice-over** into a talking presenter video: the jaw and lips follow
the voice, the eyes blink and glance, the brows lift at the start of phrases, and the head nods and turns
a little. It is plain geometry on the photo: no GPU, no paid avatar service, no model training, no upload.
It runs on an ordinary laptop CPU (about real time at 512 x 512).

![preview](examples/preview.jpg)

*The face above is drawn by code (`talkinghead/synthetic.py`); it is not a real person.
[`examples/example_output.mp4`](examples/example_output.mp4) is the matching video, voiced by a
wordless "babble" track made by the same file.*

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
model (about 4 MB) into `models/`, and runs `python -m talkinghead.selftest`, which must end with `PASS`.

## 2. Make your talking head

1. Copy your photo and voice-over into the `input/` folder, for example `input/me.jpg` and
   `input/voice.mp3`. That folder is ignored by git, so they never get pushed.
2. Run:

```powershell
# Windows
powershell -ExecutionPolicy Bypass -File scripts\make_talking_head.ps1 input\me.jpg input\voice.mp3
```

```bash
# macOS / Linux
bash scripts/make_talking_head.sh input/me.jpg input/voice.mp3
```

3. Look at the results in `output/`:
   - `keypoints.png`: the green dots should sit on the eyes, brows, nose, lips and chin.
   - `preview.jpg`: six frames (calm, widest mouth, a blink, a nod, two random).
   - `talking_head.mp4`: the square video with your voice.

The same thing step by step (useful when you want to change options):

```bash
python -m talkinghead.make --photo input/me.jpg --audio input/voice.mp3 --out output --preview
python -m talkinghead.make --photo input/me.jpg --audio input/voice.mp3 --out output \
       --keypoints output/keypoints.json --size 720
```

### A good photo

- Facing the camera, head and shoulders, **mouth closed**, relaxed face.
- Even light; a plain background bends less when the head moves.
- The face at least ~300 px wide. Phone selfies are fine.
- Avoid big head turns, hands or hair over the mouth, and open-mouth smiles.

### The voice-over

Any audio file works: mp3, wav, m4a. Your own recording sounds best (Voice Recorder on Windows,
Voice Memos or QuickTime on macOS). To make one from a script with the computer's built-in voices,
offline:

```bash
pip install -r requirements-optional.txt
python -m talkinghead.tts --list-voices
python -m talkinghead.tts --text-file script.txt --out input/voice.wav
```

### Put it on your slides or a screen recording

```bash
python -m talkinghead.compose --head output/talking_head.mp4 --background slides.mp4 \
       --out output/final.mp4 --corner br --diameter 260 --ring-colour ffffff
```

The background can be a video or an image (png/jpg). The head sits in a round window with a ring.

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
| `--no-teeth` | off | Plain dark mouth opening. |
| `--seed` | 7 | Another number gives another, equally natural, take. |
| `--preview` | off | Only write `preview.jpg`. |
| `--workers` | CPUs − 1 | Parallel processes. |
| `--keypoints` | detect | Reuse a key point file (skips face detection). |

Feedback to options: "mouth too big" → `--jaw 0.8 --lips 0.8`; "more alive" → `--nod 1.3 --expressiveness 1.3`;
"too much head movement" → `--nod 0.6 --sway 0.5`; "different take" → `--seed 21`.

## 4. Use it with Claude Code

The skill [`.claude/skills/talking-head/SKILL.md`](.claude/skills/talking-head/SKILL.md) teaches Claude
how to run this repo. Open the repo folder in Claude Code and ask, for example:

> Make a talking head from input/me.jpg and input/voice.mp3 and put it bottom-right on slides.mp4.

Claude Code finds the skill automatically inside this folder. To use it from any folder, copy the
`talking-head` folder to `~/.claude/skills/` (Windows: `%USERPROFILE%\.claude\skills\`).

## 5. How it works

```
photo ─► landmarks.py ─► ~20 named points + face oval + inner lip lines (MediaPipe, CPU)
voice ─► audio.py ─────► loudness per video frame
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

The details, with the formulas, are in [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md).

| File | What it does |
|---|---|
| `talkinghead/landmarks.py` | Finds the face with MediaPipe FaceLandmarker and keeps the points the warp needs. |
| `talkinghead/audio.py` | Decodes the audio with ffmpeg; loudness envelope per frame. |
| `talkinghead/motion.py` | Syllables, mouth shapes, blinks, nods, glances, smile as smooth curves. |
| `talkinghead/face.py` | The face model: displacement field, inverse warp, mouth interior. |
| `talkinghead/make.py` | Command line: photo + voice → video or preview. |
| `talkinghead/compose.py` | Round, ringed overlay on a background video or image. |
| `talkinghead/tts.py` | Optional offline text-to-speech with the computer's voices. |
| `talkinghead/synthetic.py` | The drawn test face and the wordless babble voice. |
| `talkinghead/selftest.py` | End-to-end check; prints `PASS`. |

## Limits

- It bends one photo; the head turns a few degrees, never to profile.
- Mouth shapes follow the loudness and the syllable rhythm, not exact phonemes, so it reads as natural
  speech but is not lip-reading accurate.
- The inside of the mouth is painted, not taken from the person.
- Tested on Linux in the cloud. The Windows and macOS scripts follow the same steps but were not run on
  those systems yet.

## Using real people's faces

Only animate a photo of yourself, or of someone who has clearly agreed to it, and say in anything you
publish that the presenter video is generated. Keep photos and voices of real people in `input/`
(ignored by git) and don't commit them to a public repository.

## Credits

Inspired by [AkshayRDeshmukh/TalkingHeadWithClaude](https://github.com/AkshayRDeshmukh/TalkingHeadWithClaude),
which showed the idea of animating one photo with plain math on a CPU. That repository has no licence,
so no code was copied: this is an independent implementation written for this repo.
MediaPipe and its face landmarker model are by Google (Apache-2.0).

No licence has been chosen for this repository yet.
