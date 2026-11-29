# player-tracking
Track a player's positioning on the pitch and produce a heat map

## Configure a run for each video

Each command below has its own inputs and options. Change the values in that
command for the video you are processing. The shell variables are just a way to
reuse the same video path and output folder across commands. They do not set
options for every script automatically. Run from the repository root and quote
paths that contain spaces.

### `video_to_frames.py`

Configure the video path, output root, team codes, date, and extraction mode on
this command. Team codes must be three letters. The default mode is `light`, which
samples about 4 fps and adds `light_` to the generated
match-folder name. Frame filenames retain source-video frame numbers.

```sh
VIDEO="/path/to/game.mp4"
OUT="outputs/game"

.venv/bin/python src/video_to_frames.py "$VIDEO" "$OUT" \
  --team1 BAR --team2 INT --date 2026-11-29 --mode light
```

The example creates `$OUT/light_BAR_INT_2026-11-29`. Replace the team codes and
date for your game. Use `--mode full` to extract every frame.

### `calibration.py`

Configure this command's video argument, calibration output filename, PnLCalib
checkout, keypoint weights, and line weights. Calibrate the same source video
used by `video_to_frames.py`.

```sh
.venv/reid/bin/python src/calibration.py "$VIDEO" "$OUT/calibration.jsonl" \
  --pnlcalib "/path/to/PnLCalib" \
  --weights-kp "/path/to/SV_kp" --weights-line "/path/to/SV_lines"
```

Optional calibration settings are `--grid-step` in metres (default `1`) and
`--device` (default `cpu`).

### `detect_players.py`

Configure this command's frame-folder argument, calibration JSONL, output path,
model ID, and player-class labels. The frame folder is the exact directory
created by the extraction command, including `light_` when using light mode.
The model ID defaults to `football-player-detection_v3/1` unless `ROBOFLOW_MODEL_ID` is set.

```sh
set -a
source .env
set +a

GAME="$OUT/light_BAR_INT_2026-11-29"
.venv/bin/python src/detect_players.py "$GAME" "$OUT/calibration.jsonl" \
  "$OUT/detections.jsonl" --model-id "${ROBOFLOW_MODEL_ID:-football-player-detection_v3/1}"
```

The `.env` file supplies `ROBOFLOW_API_KEY` and optionally
`ROBOFLOW_MODEL_ID`. It is ignored by Git. By default, detections labeled `player` or `goalkeeper` are kept.
Repeat `--player-class LABEL` to choose a different set of labels.
If no output path is given, detections go to `GAME/players/detections.jsonl`.

## Track one uninterrupted clip

Use the original, constant-frame-rate clip. The commands below start with light
extraction at about 4 fps. Each sampled PNG retains its source frame number.
Reuse an existing extraction when it came from the same video and sampling mode.
Otherwise choose a new output root.

```sh
VIDEO="/path/to/20-second-clip.mp4"
OUT="outputs/my-clip"
GAME="$OUT/light_BAR_INT_2026-11-29"
DETECTIONS="$OUT/detections-light.json"
CHECKPOINT=".venv/reid/prtreid-soccernet-baseline.pth.tar"

.venv/bin/python src/video_to_frames.py "$VIDEO" "$OUT" \
  --team1 BAR --team2 INT --date 2026-11-29 --mode light
```

Point `DETECTIONS` at a saved folder-detector JSON or calibrated JSONL for this
exact extraction and skip hosted detection. New folder JSON records the source
video SHA-256 and extraction mode. For older exports, verify the origin and spot
check the boxes against the review video. Matching frame numbers alone can also
occur in unrelated clips.

If there are no saved detections for the extraction, run the folder detector.
Set the hosted API key through the environment, for example by loading a local
`.env` with `set -a; source .env; set +a`. The command takes the frame folder and
output JSON path. `--model-id` overrides `ROBOFLOW_MODEL_ID` (fallback
`football-player-detection_v3/1`). Repeat `--player-class` to override the default `player` and `goalkeeper` labels.

```sh
.venv/bin/python src/detect_folder.py "$GAME" "$DETECTIONS" \
  --model-id "${ROBOFLOW_MODEL_ID:-football-player-detection_v3/1}"
```

After the PRTreID setup below, run tracking locally:

```sh
.venv/reid/bin/python src/reidentify_players.py "$GAME" "$DETECTIONS" track \
  --video "$VIDEO" --checkpoint "$CHECKPOINT" --max-distance 0.55 --margin 0.05 \
  --max-calibration-error-px 5
```

`--max-distance` caps the normalized appearance distance. `--margin` is the
minimum gap to the closest competing assignment in the combined appearance and
image-motion cost. Recovery after a missed sample uses stricter motion and
appearance gates. Automatic links are attempted within one second of the last
accepted observation. A player returning later can receive a new ID. The first
usable crop seeds each automatic identity. Subsequent automatic matches update
motion only. Manual confirmations supply trusted appearance references.

`$GAME/players/` contains:

- `trajectories.json` groups observations by ID and lists unresolved and rejected
  observations separately. Each position is a detected box and foot point.
  Timestamps equal source frame number divided by source video FPS. Missing
  observations leave gaps. Pitch positions are optional and require an in-bounds
  calibrated point with reprojection error at or below
  `--max-calibration-error-px` (default 5). Camera movement affects pixel
  trajectories, so pixel displacement alone cannot measure physical movement.
- `review.mp4` shows the source frame number, detection indices, player IDs,
  and short trails across consecutive accepted samples. Unresolved and rejected
  boxes are orange and carry their status as a label. In light mode the video
  holds each annotated sample until the next source frame that was analyzed.
- `matches.jsonl` contains the indexed per-frame tracking results used by the
  existing review command. Keep the original detection file for corrections.

Pause the review video to find the source frame and detection index. The numbers
below are examples. Use `CLIP` with an anonymous ID to confirm or correct a
detection. Use `reject` to keep a detection unresolved by the tracker. Each
correction is saved in `$GAME/players/review.json`. Rerun the same `track`
command to regenerate the exports and review video.

```sh
.venv/reid/bin/python src/reidentify_players.py "$GAME" "$DETECTIONS" review 26
.venv/reid/bin/python src/reidentify_players.py "$GAME" "$DETECTIONS" confirm 26 0 CLIP player_001
.venv/reid/bin/python src/reidentify_players.py "$GAME" "$DETECTIONS" reject 26 2
```

Inspect crossings, pans and reappearances in the review video before relying on
the IDs. Light mode provides roughly one observation every quarter second. Fast
motions and short overlaps can fall between samples. For full extraction use
`--mode full` and the folder without the `light_` prefix. Use detections from
that extraction and a separate output JSON path.

## Local player re-identification

PRTreID reads the numbered PNGs and saved detections for one match. It runs on CPU and uses manually confirmed reference detections to find the same player again. The ReID step works offline after setup. The existing Roboflow detector still uses hosted inference to generate detections.

### Setup

Use Python 3.13 and a C compiler (Apple Command Line Tools on macOS) to install the pinned upstream package in a separate environment. This leaves the detector and calibration environments independent.

```sh
python3.13 -m venv .venv/reid
.venv/reid/bin/python -m pip install -r requirements-reid.txt
.venv/reid/bin/python -m pip install --no-deps \
  'prtreid @ git+https://github.com/VlSomers/prtreid.git@30617a75967e84d5d516959c4b84cbeea6f56493'
curl -fL --retry 2 \
  'https://zenodo.org/records/10653453/files/prtreid-soccernet-baseline.pth.tar?download=1' \
  -o .venv/reid/prtreid-soccernet-baseline.pth.tar
shasum -a 256 .venv/reid/prtreid-soccernet-baseline.pth.tar
```

The expected SHA-256 is `1304562c4c930a4a54bbf2d44e221eb911fe31408f6875c5058b2d6ed621cf3b`. The script verifies it before loading. The complete checkpoint includes HRNet weights, so a separate backbone download is unnecessary. If the checkpoint or model dependencies are unavailable, the match command reports that ReID is unavailable and the saved detections remain usable.

The PRTreID source is by Mansourian, Somers, De Vleeschouwer and Kasaei and is distributed under the Hippocratic License 3.0 in the upstream repository. The SoccerNet baseline configuration and inference conventions are credited to SoccerNet Game State Reconstruction. The official checkpoint by Vladimir Somers and Amir M. Mansurian is available under CC BY 4.0. [PRTreID source and attribution](https://github.com/VlSomers/prtreid/tree/30617a75967e84d5d516959c4b84cbeea6f56493) · [Upstream code license](https://github.com/VlSomers/prtreid/blob/30617a75967e84d5d516959c4b84cbeea6f56493/LICENSE) · [SoccerNet integration](https://github.com/SoccerNet/sn-gamestate/blob/1c958345067218297d221e45e1a6405f975f83e0/sn_gamestate/reid/prtreid_api.py) · [Checkpoint and terms](https://zenodo.org/records/10653453)

### Review and match

Run `detect_players.py` on the extracted match folder. Its default output is `players/detections.jsonl` inside that folder. Regenerate earlier detection exports to include bounding boxes. Use a separate match folder per game and keep its original detection file, since review decisions identify detections by frame number and index.

```sh
GAME=output/BRA_GER_2014-07-08
DETECTIONS="$GAME/players/detections.jsonl"
.venv/reid/bin/python src/reidentify_players.py "$GAME" "$DETECTIONS" review 26
.venv/reid/bin/python src/reidentify_players.py "$GAME" "$DETECTIONS" confirm 26 0 BRA 17
.venv/reid/bin/python src/reidentify_players.py "$GAME" "$DETECTIONS" confirm 27 2 BRA 17
.venv/reid/bin/python src/reidentify_players.py "$GAME" "$DETECTIONS" match \
  --checkpoint .venv/reid/prtreid-soccernet-baseline.pth.tar \
  --max-distance 0.55 --margin 0.02
```

The frame and detection indices above are examples. Review the frame and its listed bounding boxes before confirming. Confirm the same player on several clear views. Add `--name` to a confirmation to set a manual display name. Confirm an observation under a different ID to correct it, or run `reject FRAME INDEX` to keep it unknown. Rerun `match` after review to refresh the generated files. Automatic matches never enter the gallery.

After matching, the game’s `players/` directory contains the match-wide `matches.jsonl`, the manual decisions in `review.json`, and one profile per enrolled player such as `BRA/17.json`. Profiles store the manually assigned identity, optional name, confirmed detection references, and up to five normalized reference embeddings and visibility vectors. Players with no confident match have a null identity. The match step keeps the source positions and bounding boxes in its output.

Use `match --stills` with unrelated images from one match. Supply numbered PNGs, corresponding detection records and the same team metadata format. When a detection already has a `team`, it restricts eligible profiles. If future detection records provide a `shot_id`, `track_id`, and pitch position, recent observations within that shot can constrain matching. The current detector supplies pitch positions when available. ReID runs with missing pitch coordinates.

### Small real-image evaluation

```sh
.venv/reid/bin/python -m tests.evaluate_prtreid .venv/reid/prtreid-soccernet-baseline.pth.tar
```

On macOS arm64 with PyTorch 2.8, CPU extraction took 1.70–1.89 seconds for 30 crops (16–18 crops/s). Model initialization took 40.39 seconds on the first project-environment run and 4.21 seconds in a separate, already-used test environment. PyTorch reported CUDA and MPS unavailable. The evaluation manually labeled six players across five Brazil–Germany World Cup 2014 stills from one shot, including teammates in identical kits. Two frames seeded the gallery, one tuned the thresholds, and two tested them. On the two test frames, the matcher returned **5 correct IDs, 1 wrong ID, and 6 unknowns**. Three unknowns were enrolled players and three were deliberately unenrolled. Same-player distances (0.332–0.574) overlapped with different-teammate distances (0.429–0.905).

The thresholds in the example are from that small evaluation and distance is a normalized embedding distance. Retune on labeled frames from the target footage before relying on automatic IDs. The test covers one continuous shot. Cross-cut, re-entry and whole-match accuracy remain unmeasured.

## Review a trajectory and generate a heatmap

Use a short, constant-frame-rate clip first. Extract its frames, then run the existing
calibration, detection, and ReID steps on that same clip. The heatmap requires
`calibration_error_px` in the detection and ReID exports. Regenerate older
calibration exports and detections before matching. Keep the original detections
and their review file together, since indices refer to that detection run.

Watch the source and mark its live camera shots in a JSON file. Each pair is a
zero-based frame range with an inclusive start and exclusive end. Split ranges
at every cut, even when both shots are live. Leave replays, transitions, and
unverified footage outside these ranges. For example, `[[0, 80], [80, 143],
[171, 240]]` marks a cut at frame 80 and omits frames 143 through 170.

```sh
python -m src.player_heatmap "$GAME" output/player-preview preview BRA/17 \
  --live-shots live-shots.json --end-frame 240
```

Open `output/player-preview/preview.mp4` and pause or scrub to compare the
indexed boxes with the top-down dot. Use the displayed source frame and
detection index with the existing `review`, `confirm`, and `reject` commands.
Generate a fresh preview in a new folder after making corrections. The preview
applies current manual decisions immediately. Rerun `match` first when you
want the updated reference gallery to affect automatic assignments. Check that
the pitch orientation is consistent between shots. Use `[start, end, 180]` for
a shot whose projection needs both pitch axes reversed. Exclude shots with
ambiguous orientation or unreliable calibration. The default maximum PnLCalib
reprojection error is 5 pixels and can be set using `--max-calibration-error-px`.

After reviewing the preview, generate the plot with the same preview folder.
Matplotlib is required, as in the calibration environment described in
[PLAN.md](PLAN.md).

```sh
python -m src.player_heatmap "$GAME" output/player-preview heatmap \
  --start-s 2 --end-s 8
```

Times are source video seconds. Omit the time bounds to use the whole preview
range. `positions.json` stores accepted frame timestamps, pitch coordinates,
identity status, appearance distance, and calibration error. The heatmap bins
elapsed seconds into 1 × 1 m pitch cells. It credits an interval to the first
observation only when the next scheduled sample also has a usable observation in the same
shot and the motion is plausible. Missing detections, frozen frames, replays, and
cuts break accumulation. A single observation contributes zero seconds. The
legend shows observed seconds per cell. Occupied cells use the yellow-to-red
`autumn_r` palette over a green pitch. The title reports the requested range and
usable observed duration.
