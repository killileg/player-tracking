"""Detect players in extracted frames and map their feet onto the pitch."""

import argparse
import json
import os
import re
from tempfile import NamedTemporaryFile
from bisect import bisect_right
from pathlib import Path

import cv2
import numpy as np


def locate_player(box, image_to_pitch, grid):
    foot = [box["x"], box["y"] + box["height"] / 2]
    player = {
        "class": box["class"],
        "confidence": box["confidence"],
        "bbox_xywh": [box["x"], box["y"], box["width"], box["height"]],
        "foot_px": foot,
        "pitch_xy_m": None,
        "grid_cell": None,
    }
    if "track_id" in box:
        player["track_id"] = box["track_id"]
    if image_to_pitch is None:
        return player

    x, y, scale = image_to_pitch @ np.array([*foot, 1.0])
    if not np.isfinite([x, y, scale]).all() or scale == 0:
        return player

    x, y = float(x) / float(scale), float(y) / float(scale)
    if not np.isfinite([x, y]).all():
        return player
    player["pitch_xy_m"] = [x, y]

    x_edges, y_edges = grid["x_edges_m"], grid["y_edges_m"]
    if x_edges[0] <= x <= x_edges[-1] and y_edges[0] <= y <= y_edges[-1]:
        player["grid_cell"] = {
            "column": min(bisect_right(x_edges, x) - 1, len(x_edges) - 2),
            "row": min(bisect_right(y_edges, y) - 1, len(y_edges) - 2),
        }
    return player


def detect_frames(frames_dir, calibration_path, output_path, infer, classes):
    with calibration_path.open(encoding="utf-8") as calibration:
        metadata = json.loads(calibration.readline())
        transforms = {}
        quality = {}
        for line in calibration:
            record = json.loads(line)
            matrix = record["image_to_pitch"]
            transforms[record["frame"]] = None if matrix is None else np.asarray(matrix, dtype=float)
            quality[record["frame"]] = record.get("calibration_error_px")

    frames = sorted(
        (int(match[1]), path)
        for path in frames_dir.glob("frame_*.png")
        if (match := re.fullmatch(r"frame_([0-9]{8,})\.png", path.name))
    )
    if not frames:
        raise ValueError(f"No extracted PNG frames in {frames_dir}")
    for frame_index, path in frames:
        if frame_index not in transforms:
            raise ValueError(f"No calibration record for {path.name}. Use calibration from the same video.")

    with output_path.open("x", encoding="utf-8") as output:
        print(json.dumps(metadata), file=output)
        for frame_index, path in frames:
            image = cv2.imread(str(path))
            if image is None or list(image.shape[1::-1]) != metadata["image_size_px"]:
                raise ValueError(f"Cannot read {path.name} at the calibrated image size")
            result = infer(image)
            players = [
                locate_player(box, transforms[frame_index], metadata["grid"])
                for box in result["predictions"]
                if box["class"].casefold() in classes
            ]
            print(json.dumps({
                "frame": frame_index, "players": players,
                "calibration_error_px": quality[frame_index],
            }, allow_nan=False), file=output)


def detect_folder(frames_dir, output_path, infer, classes):
    """Save raw image-space player position vectors for every numbered frame."""
    frames = sorted(
        (int(match[1]), path)
        for path in frames_dir.glob("frame_*.png")
        if (match := re.fullmatch(r"frame_([0-9]{8,})\.png", path.name))
    )
    if not frames:
        raise ValueError(f"No extracted PNG frames in {frames_dir}")

    match_path = frames_dir / f"{frames_dir.name}.json"
    metadata = {}
    if match_path.is_file():
        video = json.loads(match_path.read_text(encoding="utf-8")).get("video", {})
        if "sha256" in video:
            metadata = {"video_sha256": video["sha256"], "extraction_mode": video["extraction_mode"]}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            records = []
            for frame_index, path in frames:
                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError(f"Cannot read {path}")
                boxes = infer(image)["predictions"]
                players = [
                    locate_player(box, None, None)
                    for box in boxes if box["class"].casefold() in classes
                ]
                records.append({"frame": frame_index, "players": players})
            document = {"frames": records}
            if metadata:
                document["metadata"] = metadata
            json.dump(document, stream, allow_nan=False)
            stream.write("\n")
            stream.close()
            temporary.replace(output_path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path, help="Match folder containing the extracted PNGs")
    parser.add_argument("calibration", type=Path, help="Calibration JSONL for the same video")
    parser.add_argument("output", nargs="?", type=Path, help="New JSONL file (default: FRAMES/players/detections.jsonl)")
    parser.add_argument("--model-id", default=os.environ.get("ROBOFLOW_MODEL_ID", "football-player-detection_v3/1"),
                        help="Roboflow model ID (default: ROBOFLOW_MODEL_ID or football-player-detection_v3/1)")
    parser.add_argument("--player-class", action="append", help="Player label to keep, repeatable (default: player and goalkeeper)")
    args = parser.parse_args()
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        parser.error("Set ROBOFLOW_API_KEY before running hosted inference")

    from inference_sdk import InferenceConfiguration, InferenceHTTPClient
    from inference_sdk.http.errors import HTTPClientError

    client = InferenceHTTPClient(api_url="https://serverless.roboflow.com", api_key=api_key).configure(
        InferenceConfiguration(api_key_transport="header")
    )
    classes = {label.casefold() for label in (args.player_class or ["player", "goalkeeper"])}
    output = args.output or args.frames / "players" / "detections.jsonl"
    try:
        if args.output is None and args.frames.is_dir():
            output.parent.mkdir(exist_ok=True)
        detect_frames(
            args.frames, args.calibration, output,
            lambda image: client.infer(image, model_id=args.model_id), classes,
        )
    except HTTPClientError:
        parser.exit(1, "Roboflow inference failed. Check the model ID, API key, and connection.\n")
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Saved player detections to {output}")


if __name__ == "__main__":
    main()
