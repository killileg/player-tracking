## PLAN

# Intro
The goal of this project is to learn how to build a simple agentic workflow. 
We will call computer vision agent to track a player during a football game and produce a heatmap of its recorded positioning.

1. Obtain videos of games (available on Roboflow)
2. ID all players, allow to track ID we want
3. Calibrate each frame with PnLCalib and map the chosen player's foot positions to the pitch grid.
4. Generate heatmap of chosen ID
5. Call LLM through API (use Langchain) to ask questions



# Tools
Packages & versions : 
Computer vision agent : 
    Open source computer vision datasets and API's. : ROBOFLOW
    https://visionagents.ai/integrations/vision/roboflow

## Pitch calibration

Clone [PnLCalib](https://github.com/mguti97/PnLCalib) as a sibling of this project and download its single-view `SV_kp` and `SV_lines` weights into `data/`. In an environment with `torch`, `torchvision`, `opencv-python`, `numpy`, `scipy`, `PyYAML`, `matplotlib`, `tqdm`, and `Pillow`, run:

```sh
python src/calibration.py data/match.mp4 output/calibration.jsonl \
  --pnlcalib ../PnLCalib --weights-kp data/SV_kp --weights-line data/SV_lines
```

The default is 1 m. Add `--grid-step 0.5` for 50 cm cells.

The first JSON line gives the video dimensions and grid edges in metres on PnLCalib's 105 × 68 m pitch model. The origin is the model corner at `(0, 0)`, with x along the length and y along the width. Each subsequent line gives the zero-based frame index and both homographies. Project the bottom centre of the player's bounding box through `image_to_pitch`, divide by the third coordinate, and bin the resulting position using the grid edges. Use `pitch_to_image` to draw the grid on a frame. Skip frames with null transforms and points outside the pitch.



## Player detection and projection

Extract PNGs with `src/video_to_frames.py` and calibrate the same video with `src/calibration.py`. Set `ROBOFLOW_API_KEY` in your environment and use the trained model ID from Roboflow's deploy instructions.

```sh
python src/detect_players.py output/GER_ARG_2014-07-13 output/calibration.jsonl \
  output/players.jsonl --model-id PROJECT/MODEL_VERSION
```

The script sends frames to Roboflow for inference and keeps detections labeled `player` by default. Use repeatable `--player-class` flags to match the model's labels. Output starts with the calibration grid and image size, followed by one record per frame. Each player record stores the foot pixel, continuous pitch coordinates in metres, and zero-based grid column and row. Failed calibrations yield null pitch coordinates and cells. Projections outside the pitch retain their coordinates and have a null cell.

# TO DO
- get the API keys for roboflow models (pitch calibration) (model for player detection, idk where it is from)11
- use /floorplan plugin to see map of our project
- add model that finds identity of teams and date automatically to configure the filename where the outputs get saved
- update the readme
- add lineup of teams with player name + number + picture (if possible)   (perhaps add descriptive of player features can help)
-have model that recognizes numbers over all frames then call our jerse ocr to indetify the player