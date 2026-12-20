#!/usr/bin/env bash
# One-time setup on macOS or Linux: ffmpeg check, Python virtual environment,
# Python packages, MediaPipe face model.   Run from the repo folder:  bash scripts/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v ffmpeg >/dev/null; then
  if command -v brew >/dev/null; then
    echo "installing ffmpeg with Homebrew ..."; brew install ffmpeg
  else
    echo "ffmpeg is missing. Install it (Ubuntu: sudo apt install ffmpeg libegl1 libgles2) and run this again."; exit 1
  fi
fi

PY="${PYTHON:-python3}"
"$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip -q
.venv/bin/python -m pip install -r requirements.txt -q
.venv/bin/python -c "from talkinghead.landmarks import ensure_model; print('face model:', ensure_model())"
.venv/bin/python -m talkinghead.selftest
echo
echo "Ready. Next:  source .venv/bin/activate"
