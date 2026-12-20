#!/usr/bin/env bash
# Photo + voice-over -> talking_head.mp4 (preview first, then the full video).
# The photo and voice are read from input/ (or examples/); results go to output/.
#   bash scripts/make_talking_head.sh me.jpg voice.mp3 [RUN_NAME] [more options]
# With RUN_NAME the results go to output/RUN_NAME/ instead.
set -euo pipefail
cd "$(dirname "$0")/.."
PHOTO="$1"; AUDIO="$2"; shift 2
OUT=()
if [[ $# -gt 0 && "$1" != --* ]]; then OUT=(--out "$1"); shift; fi
PY=.venv/bin/python
"$PY" -m talkinghead.make --photo "$PHOTO" --audio "$AUDIO" "${OUT[@]}" --preview "$@"
echo "check preview.jpg and keypoints.png in output/${OUT[1]:-}"
"$PY" -m talkinghead.make --photo "$PHOTO" --audio "$AUDIO" "${OUT[@]}" --keypoints keypoints.json "$@"
