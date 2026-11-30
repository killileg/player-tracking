# From the project root, run: source box.sh
# The box shortcut sends commands to the revised Barcelona–Inter run.
# box review 83                  List boxes in frame 83.
# box reject 64 9                Reject box 9 in frame 64.
# box confirm 83 0 BAR 19        Label box 0 as Barcelona player 19.
box() {
  local run=outputs/football-player-detection_v3-1/barca_inter_30s
  .venv/reid/bin/python src/reidentify_players.py \
    "$run/light_BAR_INT_2026-11-29" "$run/detections.jsonl" \
    --players-dir "$run/tracking-revised" "$@"
}
