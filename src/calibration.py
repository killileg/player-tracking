"""Export PnLCalib pitch calibration for each frame of a football video."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


PITCH_LENGTH = 105
PITCH_WIDTH = 68


def grid_edges(extent, step):
    ticks = np.arange(0, extent, step)
    return [*ticks[ticks < extent].tolist(), extent]


def frame_calibration(frame_index, projection):
    record = {"frame": frame_index, "pitch_to_image": None, "image_to_pitch": None}
    if projection is None:
        return record

    # PnLCalib centers its world coordinates at the center spot.
    corner_to_center = np.array([
        [1, 0, -PITCH_LENGTH / 2],
        [0, 1, -PITCH_WIDTH / 2],
        [0, 0, 1],
    ])
    pitch_to_image = projection[:, [0, 1, 3]] @ corner_to_center
    if not np.isfinite(pitch_to_image).all():
        return record
    try:
        image_to_pitch = np.linalg.inv(pitch_to_image)
    except np.linalg.LinAlgError:
        return record
    if np.isfinite(image_to_pitch).all():
        record.update(
            pitch_to_image=pitch_to_image.tolist(),
            image_to_pitch=image_to_pitch.tolist(),
        )
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path, help="New JSONL calibration file")
    parser.add_argument("--pnlcalib", required=True, type=Path, help="PnLCalib checkout")
    parser.add_argument("--weights-kp", required=True, type=Path)
    parser.add_argument("--weights-line", required=True, type=Path)
    parser.add_argument("--grid-step", type=float, default=1, help="Grid cell size in metres (default: 1)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not np.isfinite(args.grid_step) or args.grid_step <= 0:
        parser.error("--grid-step must be a positive finite number")

    if args.grid_step < PITCH_LENGTH / 100_000:
        parser.error("--grid-step would create more than 100,000 columns")

    for path in (args.video, args.weights_kp, args.weights_line, args.pnlcalib / "inference.py"):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    sys.path.insert(0, str(args.pnlcalib.resolve()))
    import inference as pnl

    pnl.device = args.device
    pnl.transform2 = pnl.T.Resize((540, 960))
    models = []
    for builder, config, weights in (
        (pnl.get_cls_net, "hrnetv2_w48.yaml", args.weights_kp),
        (pnl.get_cls_net_l, "hrnetv2_w48_l.yaml", args.weights_line),
    ):
        model = builder(pnl.yaml.safe_load((args.pnlcalib / "config" / config).read_text()))
        model.load_state_dict(pnl.torch.load(weights, map_location="cpu", weights_only=True))
        models.append(model.to(args.device).eval())

    cap = cv2.VideoCapture(str(args.video))
    try:
        ok, frame = cap.read()
        if not ok:
            parser.error(f"Cannot read video: {args.video}")
        height, width = frame.shape[:2]
        camera = pnl.FramebyFrameCalib(iwidth=width, iheight=height, denormalize=True)
        grid = {
            "x_edges_m": grid_edges(PITCH_LENGTH, args.grid_step),
            "y_edges_m": grid_edges(PITCH_WIDTH, args.grid_step),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            metadata = {"image_size_px": [width, height], "grid": grid}
            print(json.dumps(metadata), file=output)
            frame_index = 0
            while ok:
                params = pnl.inference(camera, frame, *models, 0.3434, 0.7867, True)
                projection = None if params is None else pnl.projection_from_cam_params(params)
                record = frame_calibration(frame_index, projection)
                error = None if params is None else params.get("rep_err")
                record["calibration_error_px"] = (
                    float(error) if record["image_to_pitch"] is not None
                    and error is not None and np.isfinite(error) else None
                )
                print(json.dumps(record, allow_nan=False), file=output)
                frame_index += 1
                ok, frame = cap.read()
    finally:
        cap.release()


if __name__ == "__main__":
    main()
