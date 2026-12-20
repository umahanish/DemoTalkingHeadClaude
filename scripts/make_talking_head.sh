#!/usr/bin/env bash
# Photo + voice-over -> output/talking_head.mp4 (preview first, then the full video).
#   bash scripts/make_talking_head.sh input/me.jpg input/voice.mp3 [output] [more options]
set -euo pipefail
cd "$(dirname "$0")/.."
PHOTO="$1"; AUDIO="$2"; shift 2
OUT=output
if [ $# -gt 0 ] && [[ "$1" != --* ]]; then OUT="$1"; shift; fi
PY=.venv/bin/python
"$PY" -m talkinghead.make --photo "$PHOTO" --audio "$AUDIO" --out "$OUT" --preview "$@"
echo "preview: $OUT/preview.jpg   key points: $OUT/keypoints.png"
"$PY" -m talkinghead.make --photo "$PHOTO" --audio "$AUDIO" --out "$OUT" --keypoints "$OUT/keypoints.json" "$@"
