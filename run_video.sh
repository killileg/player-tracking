#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 6 || $# -gt 7 ]]; then
  echo "Usage: $0 VIDEO TEAM1 TEAM2 YYYY-MM-DD PNL_CALIB_DIR SV_KP SV_LINES [OUTPUT_ROOT]" >&2
  echo "Requires ROBOFLOW_API_KEY and ROBOFLOW_MODEL_ID in the environment." >&2
  exit 2
fi

video=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
team1=$2
team2=$3
match_date=$4
pnlcalib=$5
weights_kp=$6
weights_line=$7
output_root=${8:-output}

if [[ ! -f "$video" ]]; then
  echo "Video not found: $video" >&2
  exit 2
fi
if [[ -z "${ROBOFLOW_API_KEY:-}" || -z "${ROBOFLOW_MODEL_ID:-}" ]]; then
  echo "Set ROBOFLOW_API_KEY and ROBOFLOW_MODEL_ID first." >&2
  exit 2
fi

mkdir -p "$output_root"
output_root=$(cd "$output_root" && pwd)
game_name="${team1^^}_${team2^^}_$match_date"

.venv/bin/python src/video_to_frames.py "$video" "$output_root" \
  --team1 "$team1" --team2 "$team2" --date "$match_date"
game="$output_root/$game_name"

.venv/reid/bin/python src/calibration.py "$video" "$output_root/$game_name-calibration.jsonl" \
  --pnlcalib "$pnlcalib" --weights-kp "$weights_kp" --weights-line "$weights_line"

.venv/bin/python src/detect_players.py "$game" "$output_root/$game_name-calibration.jsonl" \
  --model-id "$ROBOFLOW_MODEL_ID"

echo "Frames, calibration, and detections are ready in $game"
echo "Review detections and confirm the selected player, then run ReID, preview, and heatmap as described in README.md."
