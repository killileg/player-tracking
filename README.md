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
samples about 8 fps and adds `light_` to the generated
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
extraction at about 8 fps. Each sampled PNG retains its source frame number.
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

After the PRTreID setup below, run tracking locally. Use a separate results
directory to compare runs. Omit `--players-dir` to use `$GAME/players`.

```sh
RESULTS="$OUT/tracking-revised"
.venv/reid/bin/python src/reidentify_players.py "$GAME" "$DETECTIONS" \
  --players-dir "$RESULTS" track --video "$VIDEO" --checkpoint "$CHECKPOINT" \
  --start-confidence 0.55 --continue-confidence 0.30 --confirm-hits 3 \
  --max-gap 1.75 --max-distance 0.55 --margin 0.05 --max-calibration-error-px 5
```

The listed values are defaults. The starting confidence is stricter than the
continuation confidence. A new track needs three consecutive analyzed samples
before it receives an ID. The published trajectory includes the supporting
observations before confirmation. Overlapping duplicate boxes and low-confidence
detections keep their original indexes in the raw results. A consistently
detected official can still receive an ID.

`--max-distance` limits normalized appearance distance. `--margin` requires a
clear winner in appearance and motion. After a missed sample the tracker uses
tighter gates and can reconnect for up to `--max-gap` seconds. Clear matches can
update a bounded appearance gallery. An established track can also use its
previous accepted crop for up to two adjacent samples when the gallery misses
its usual cutoff, camera motion is reliable, and the boxes overlap closely.
When both pitch positions are reliable, they must also be physically plausible.
These matches still compete under the same ambiguity margin and never update
the long-term gallery. Exports mark them `association_reference: previous_frame`
and include the separate `gallery_appearance_distance`.
Manual confirmations take priority, and
manual rejections are excluded from association.

Camera compensation estimates how the background moved between sampled images.
The tracker applies a validated pan, zoom and rotation fit to existing boxes
before matching them. An uncertain fit permits only conservative adjacent
matches. A suspected cut ends automatic tracks. Add
`--calibration "$OUT/calibration.jsonl"` to seed difficult camera fits from
an existing calibration for this exact clip. Background features must still
support the result. Image-space tracking also works without calibration.

Pitch calibration projects an observed foot point onto the pitch in metres.
Camera compensation changes the association prediction but leaves exported
boxes and foot points in their original image coordinates. Pitch positions
require a valid in-bounds projection and a reprojection error at or below
`--max-calibration-error-px` (default 5).

The results directory contains:

- `trajectories.json` groups timestamped observed boxes and foot points by ID.
  The unresolved list includes tentative, filtered, rejected and ambiguous
  observations. Missing samples stay gaps.
- `matches.jsonl` preserves box order with per-frame identities and association
  diagnostics. `camera-motion.json` contains per-frame status, fit support,
  residual and any accepted matrix. Find `uncertain` and `cut` there to locate
  frames to inspect in the review video.
- `review.mp4` shows track IDs, box indexes, tentative and unresolved states,
  and short trails. `review.json` stores manual corrections keyed by source
  frame and original box index.

Pause the video to find the frame and box index. Use the same detections file
and results directory to review, confirm or reject a box. To reuse earlier
corrections in a separate run, copy the prior `review.json` into the new results
directory before tracking. The command checks the detection file hash.
The frame and box numbers below are examples.

```sh
.venv/reid/bin/python src/reidentify_players.py "$GAME" "$DETECTIONS" \
  --players-dir "$RESULTS" review 26
.venv/reid/bin/python src/reidentify_players.py "$GAME" "$DETECTIONS" \
  --players-dir "$RESULTS" confirm 26 0 CLIP player_001
.venv/reid/bin/python src/reidentify_players.py "$GAME" "$DETECTIONS" \
  --players-dir "$RESULTS" reject 26 2
```

Rerun the same `track` command to regenerate the exports. Inspect crossings,
pans and reappearances before relying on automatic identities. Light mode
samples approximately every eighth of a second. To analyze every frame, extract
with `--mode full` and use detections from that extraction.

### Reproduce the Barcelona–Inter comparison

This comparison uses the saved 136-frame, 4 fps run of
`football-player-detection_v3/1`. It keeps the original detector outputs,
baseline tracking, and review files. The revised run makes no hosted calls.

```sh
RUN=outputs/football-player-detection_v3-1/barca_inter_30s
GAME="$RUN/light_BAR_INT_2026-11-29"
RESULTS="$RUN/tracking-revised"
.venv/reid/bin/python src/reidentify_players.py "$GAME" "$RUN/detections.jsonl" \
  --players-dir "$RESULTS" track --video "$RUN/analysis-4fps.mp4" \
  --checkpoint .venv/reid/prtreid-soccernet-baseline.pth.tar \
  --calibration "$RUN/calibration.jsonl"
.venv/reid/bin/python -m tests.evaluate_tracking "$GAME/players" "$RESULTS" \
  > "$RESULTS/evaluation.json"
```

| Measure | Baseline | Revised |
| --- | ---: | ---: |
| Track IDs over the clip | 323 | 105 |
| Single-observation IDs | 190 | 0 |
| Unresolved observations | 621 | 588 |
| Median track span | 0 s | 1.50 s |
| Mean track span | 0.91 s | 3.46 s |
| Longest track span | 13.50 s | 20.75 s |
| Labeled real-player observations with an ID | 36 / 58 | 40 / 58 |
| Adjacent labeled observations linked by the same ID | 21 | 31 |
| ID changes for the same labeled player, adjacent samples / after a gap | 4 / 2 | 0 / 0 |
| Labeled non-player or duplicate boxes given an ID | 16 / 19 | 13 / 19 |

A track span is the time from first to last observed position and can include
gaps. The hand-labeled sample covers a midfield crossing, a fast pan and
goalmouth overlap, including one visible player missed by the detector. The
revised run improved the pan from 14 to 21 labeled assignments out of 24.
The midfield crossing dropped from 5 to 3 assignments out of 16, and 5 real
observations there remained tentative or were filtered. Officials can still
hold IDs. An ID change for one player measures fragmentation, while an ID
shared by two labeled players would be evidence of a wrong association. None
were seen within these labeled windows. The sample leaves full-clip switch
rates and other clips unmeasured.

The fit passed its feature-quality checks on all 135 transitions, including
three calibration-seeded fits during the pan. This is a fit diagnostic.
Translation, zoom, stationary players under a moving camera, uncertain fits,
and cut handling were also tested on synthetic inputs. The camera estimator
assumes one dominant background motion, which may fail on fast zooms, little
visible pitch detail, or cuts between visually similar views.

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

For an alternate tracking run, pass `--players-dir "$RESULTS"` before both
the `preview` and `heatmap` subcommands. You can preview an exported
`player_###` track or a manually enrolled `TEAM/PLAYER` identity.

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

## Clip rosters from lineup images

Frame extraction initializes `roster.json` in the match folder after the first
frame is saved. The roster can also be created for an existing clip or
pre-filled before extraction. Set `GAME` to the exact folder extraction will
use, including the `light_` prefix for the default mode.

```sh
GAME=outputs/example/light_BAR_INT_2026-11-29
.venv/reid/bin/python -m src.roster "$GAME" init BAR INT
```

Generate a draft for one team. The importer runs Apple Vision locally on macOS
through Swift and requires the Xcode Command Line Tools. The supported layout
has an English `SUBSTITUTES` list above `HEAD COACH` on the left and shirt numbers
centered above starter names on the pitch at right. The shirt-number retry is
designed for yellow digits. There is no hosted OCR account or API fee.

```sh
.venv/reid/bin/python -m src.lineup_import data/test_clips/barca_lineup.png "$GAME" BAR \
  --team-name "FC Barcelona" --draft outputs/barcelona-roster-draft.json
```

Open the draft JSON and compare each number and display name against the image.
Check `unresolved` for ambiguous OCR or missing pairs. For an unresolved player,
add a record only after checking the image. You can copy another player record
as a template and give the new entry its own unique, non-numeric `player_id`.
Leave unknown name fields as `null` and preserve abbreviations in
`display_name`. Merge the reviewed draft explicitly, then use the same commands
for the second team.

```sh
.venv/reid/bin/python -m src.roster "$GAME" merge outputs/barcelona-roster-draft.json
.venv/reid/bin/python -m src.lineup_import data/test_clips/inter_lineup.png "$GAME" INT \
  --team-name "Inter" --draft outputs/inter-roster-draft.json
.venv/reid/bin/python -m src.roster "$GAME" merge outputs/inter-roster-draft.json
.venv/reid/bin/python -m src.roster "$GAME" validate
```

Reimporting preserves existing players and reviewed fields. Jersey uniqueness
is checked within each team. Use `review` to complete or correct an existing
entry atomically. Use the actual `player_id` from the roster and keep that ID
when the jersey number or name needs changing.

```sh
PLAYER_ID="<player_id from roster.json>"
.venv/reid/bin/python -m src.roster "$GAME" review BAR "$PLAYER_ID" \
  --first-name Frenkie --last-name "de Jong"
```

To link a track observation, pause the review video and verify the source
frame and box number. Use the existing confirmation command with `--roster`
and the roster player ID. The example uses frame 83 and box 0 as placeholders.

```sh
DETECTIONS=outputs/example/detections.jsonl
RESULTS="$GAME/players"
.venv/reid/bin/python src/reidentify_players.py "$GAME" "$DETECTIONS" \
  --players-dir "$RESULTS" confirm 83 0 BAR "$PLAYER_ID" --roster
```

The command validates the roster entry and stores an explicit confirmation.
Rerun the same tracking command to show the reviewed name and jersey number
on the selected observation and on subsequent matches to that identity. The
lineup provides no mapping from shirt positions or box order to detections.
Historical anonymous IDs and manual confirmations still work.

## Identify tracks from a reviewed roster

This is an offline pass over a finished tracking run. Use the same extracted
frames and original detections. Add and review both lineups in the match's
`roster.json` before using automatic jersey anchors. The example uses the
existing 8 fps Barcelona–Inter clip.

```sh
RUN=outputs/football-player-detection_v3-1/barca_inter_20s
GAME="$RUN/light_BAR_INT_2026-11-29"
TRACKS="$RUN/tracking-previous-frame/matches.jsonl"
ROSTER="$GAME/roster.json"
KITS="$RUN/kit-examples.json"
EVIDENCE="$RUN/jersey-evidence-reviewed.json"
REVIEW="$RUN/identity-review"
RESULT="$RUN/roster-identification-final"
```

Open the boxed review and choose several clear, non-overlapping torso examples
for each kit. In `kit-examples.json`, specify the exact source frame, box
index, role and team. Use separate examples for goalkeeper kits and
`"team": null` for officials. The groups are assigned by these explicit
examples. Several saturated and neutral color bins describe striped kits.
A close score between groups, poor color agreement, too few independent kit
observations or unreliable ownership leaves the team uncertain.

```json
{"examples": [
  {"frame": 20, "index": 2, "role": "player", "team": "INT"},
  {"frame": 64, "index": 9, "role": "player", "team": "BAR"},
  {"frame": 40, "index": 18, "role": "referee", "team": null}
]}
```

Extract the evidence once, using a fresh destination if the cache exists.
Apple Vision runs locally via the Swift toolchain. Each track gets at most one
OCR crop per six analyzed samples. The attempt uses a central upper-torso
region with size, blur, clipping and overlap checks. OCR alternatives and
partial candidates remain in the cache. Automatic anchors need two strong
readings from distinct crops and distinct source images, spaced apart in time,
and agreement from the kit evidence. The absence of a readable number leaves
that observation eligible for propagation.

```sh
.venv/reid/bin/python -m src.jersey_evidence "$GAME" "$TRACKS" "$ROSTER" "$KITS" "$EVIDENCE"
```

To add a manual anchor, work in a separate review directory and use a roster
`player_id` after inspecting the shirt and detection ownership. Copy the
previous review there on the first run to retain its decisions.

```sh
mkdir -p "$REVIEW"
cp -n "$RUN/tracking-previous-frame/review.json" "$REVIEW/review.json"
PLAYER_ID="<Inter number 2 player_id from roster.json>"
.venv/reid/bin/python src/reidentify_players.py "$GAME" "$RUN/detections.jsonl" \
  --players-dir "$REVIEW" review 128
.venv/reid/bin/python src/reidentify_players.py "$GAME" "$RUN/detections.jsonl" \
  --players-dir "$REVIEW" confirm 128 12 INT "$PLAYER_ID" --roster
# To exclude a wrong or mixed box, use reject FRAME BOX with the same command prefix.
```

Run identification using the cached evidence. Use a new result directory
after corrections. `--checkpoint` enables strict PRTReID checks for joining
compatible separate track segments across up to half a second.

```sh
.venv/reid/bin/python -m src.identify_roster "$GAME" "$TRACKS" "$ROSTER" "$EVIDENCE" "$RESULT" \
  --review "$REVIEW/review.json" --checkpoint .venv/reid/prtreid-soccernet-baseline.pth.tar
.venv/reid/bin/python -m tests.evaluate_roster_identity "$RESULT/identities.json"
```

Neighboring-frame similarity in the tracker already means the previous
accepted crop fallback. It requires a close camera-compensated box, a
compatible gallery score, plausible calibrated motion when available, and
the usual mutual ambiguity margin. Propagation reuses accepted associations
and their diagnostics instead of scoring a second version of that similarity.
It stops at cuts, doubtful links and conflicting evidence. Across separate
track segments it checks actual endpoint crops with PRTReID and requires
agreement in team, camera-compensated motion and both directions of the
matching margin. It records source frame and box references in
`identities.json` and uses `manual`, `read` and `linked` tags in the video.

In the reviewed 20-second example, Vision produced one number hypothesis in
486 sampled crops, insufficient for an automatic anchor. Three manually
verified boxes supported 238 propagated observations. On 16 held-out
observations of the two anchored players, eight were correct and eight
unresolved, with no wrong assignments or switches observed in that sample.
Kit checks on the 21 held-out observations yielded 13 correct and eight
unknown, with no incorrect calls. A supplemental 30-second clip check
classified four yellow Inter goalkeeper crops and left one green Barcelona
goalkeeper crop unknown when the detector called it `player`. Both ambiguous
overlapping crops in the holdout were rejected for OCR. Most jersey crops in
this broadcast are too small or blurred for reliable generic text OCR.
