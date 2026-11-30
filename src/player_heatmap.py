"""Review a player's projected trajectory and plot time spent in observed pitch cells."""

import argparse
import hashlib
import json
import math
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np

from .calibration import PITCH_LENGTH, PITCH_WIDTH, grid_edges
from .reidentify_players import write_json


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def accepted_position(record, identity, assignments, image_size, max_error, reid):
    error = record.get("calibration_error_px")
    if error is None or not 0 <= error <= max_error:
        return None

    candidates = []
    for index, player in enumerate(record["players"]):
        key = f"{record['frame']}:{index}"
        if key in assignments:
            if assignments[key] == identity:
                candidates.append((index, player, "confirmed", None))
        elif (player.get("identity") == identity and player.get("identity_status") == "seeded"
              and "confirm_hits" in reid):
            candidates.append((index, player, "seeded", None))
        elif player.get("identity") == identity and player.get("identity_status") == "matched":
            distance = player.get("appearance_distance")
            if distance is not None and 0 <= distance <= reid["max_distance"] and reid["margin"] > 0:
                candidates.append((index, player, "matched", distance))
    confirmed = [candidate for candidate in candidates if candidate[2] == "confirmed"]
    candidates = confirmed or candidates
    if len(candidates) != 1:
        return None

    index, player, status, distance = candidates[0]
    point, foot = player.get("pitch_xy_m"), player.get("foot_px")
    if point is None or foot is None:
        return None
    x, y = point
    u, v = foot
    width, height = image_size
    box_width = player["bbox_xywh"][2]
    if not (0 <= x <= PITCH_LENGTH and 0 <= y <= PITCH_WIDTH
            and 0 < u - box_width / 2 < u + box_width / 2 < width - 1 and 0 < v < height - 1):
        return None
    return {
        "detection_index": index, "identity": identity, "identity_status": status,
        "appearance_distance": distance, "detection_confidence": player["confidence"],
        "calibration_error_px": error, "pitch_xy_m": point, "foot_px": foot,
        "track_id": player.get("track_id"),
    }


def plausible_step(left, right):
    elapsed = right["timestamp_s"] - left["timestamp_s"]
    return math.dist(left["pitch_xy_m"], right["pitch_xy_m"]) <= 0.75 + 12 * elapsed


def dwell(positions, fps, start_s, end_s, analysis_fps=None):
    sample_rate = fps if analysis_fps is None else min(analysis_fps, fps)
    # Ties in the extraction rounding can add a source frame even at an integral ratio.
    max_interval = (1 if sample_rate == fps else math.floor(fps / sample_rate) + 1) / fps
    for left, right in zip(positions, positions[1:]):
        elapsed = right["timestamp_s"] - left["timestamp_s"]
        left_sample = round(left["frame"] * sample_rate / fps)
        right_sample = round(right["frame"] * sample_rate / fps)
        if (right_sample != left_sample + 1 or right["shot"] != left["shot"]
                or not 0 < elapsed <= 1.01 * max_interval):
            continue
        left_track, right_track = left["track_id"], right["track_id"]
        if left_track is not None and right_track is not None and left_track != right_track:
            continue
        if not plausible_step(left, right):
            continue
        duration = min(end_s, right["timestamp_s"]) - max(start_s, left["timestamp_s"])
        if duration > 0:
            yield left["pitch_xy_m"], duration


def pitch_lines():
    yield [(0, 0), (105, 0), (105, 68), (0, 68), (0, 0)]
    yield [(52.5, 0), (52.5, 68)]
    yield [(52.5 + 9.15 * math.cos(a), 34 + 9.15 * math.sin(a)) for a in np.linspace(0, 2 * np.pi, 65)]
    for goal, direction in [(0, 1), (105, -1)]:
        for depth, half_width in [(16.5, 20.16), (5.5, 9.16)]:
            inside = goal + depth * direction
            low, high = 34 - half_width, 34 + half_width
            yield [(goal, low), (inside, low), (inside, high), (goal, high)]


def render_frame(image, record, position, pitch, frame, fps, identity, size):
    canvas = pitch.copy()
    width, height = size
    if image is not None:
        canvas[:, :width] = cv2.resize(image, size)
    if image is not None and record is not None:
        scale_x, scale_y = width / image.shape[1], height / image.shape[0]
        for index, player in enumerate(record["players"]):
            x, y, w, h = player["bbox_xywh"]
            left, top = round((x - w / 2) * scale_x), round((y - h / 2) * scale_y)
            right, bottom = round((x + w / 2) * scale_x), round((y + h / 2) * scale_y)
            selected = position is not None and position["detection_index"] == index
            color = (35, 230, 255) if selected else (200, 200, 200)
            cv2.rectangle(canvas, (left, top), (right, bottom), color, 2 if selected else 1)
            cv2.putText(canvas, str(index), (left, max(top - 4, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            if selected:
                cv2.circle(canvas, (round(x * scale_x), bottom), 4, color, -1)
    if position is not None:
        x, y = position["pitch_xy_m"]
        cv2.circle(canvas, (width + 12 + round(3 * x), height // 2 - 102 + round(3 * y)),
                   5, (35, 230, 255), -1)
    status = position["identity_status"] if position else "No usable position"
    cv2.putText(canvas, f"{identity} | {status}", (width + 12, height // 2 - 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(canvas, f"Frame {frame} | {frame / fps:.3f}s", (width + 12, height // 2 + 129),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return canvas


def preview(game, output, identity, shots_path, first, end, max_error, *, players_dir=None):
    video = json.loads((game / f"{game.name}.json").read_text())["video"]
    fps, frame_count = video["fps"], video["frame_count"]
    if fps is None or not math.isfinite(fps) or fps <= 0:
        raise ValueError("A constant frame rate is required")
    sample_rate = min(video["analysis_fps"], fps) if video.get("extraction_mode") == "light" else fps
    end = frame_count if end is None else end
    if not 0 <= first < end <= frame_count or not 0 < max_error < math.inf:
        raise ValueError("Invalid preview frame range or calibration error limit")

    shots = json.loads(shots_path.read_text())
    if not isinstance(shots, list) or not shots:
        raise ValueError("Supply reviewed live-shot ranges to exclude cuts and replays")
    last_end = 0
    for shot in shots:
        if (not isinstance(shot, list) or len(shot) not in (2, 3)
                or any(type(value) is not int for value in shot)
                or not last_end <= shot[0] < shot[1] <= frame_count
                or (len(shot) == 3 and shot[2] != 180)):
            raise ValueError("Use sorted, non-overlapping [start, end] or [start, end, 180] live shots")
        last_end = shot[1]

    players_dir = players_dir or game / "players"
    matches = players_dir / "matches.jsonl"
    review_path = players_dir / "review.json"
    review_hash = digest(review_path)
    review = json.loads(review_path.read_text())
    if identity not in review["players"]:
        trajectories = players_dir / "trajectories.json"
        if not trajectories.is_file() or identity not in json.loads(trajectories.read_text())["players"]:
            raise ValueError(f"Unknown player {identity}. Use an exported track ID or a manually enrolled player.")
    matches_hash = digest(matches)
    with matches.open(encoding="utf-8") as source:
        metadata = json.loads(source.readline())
        reid = metadata["reid"]
        if reid["detections_sha256"] != review["detections_sha256"]:
            raise ValueError("Matches and corrections refer to different detections")
        image_size = metadata["image_size_px"]
        if image_size != [video["width_px"], video["height_px"]]:
            raise ValueError("Matches and video dimensions differ")
        width = 720
        height = max(300, 2 * round(width * image_size[1] / image_size[0] / 2))
        pitch = np.full((height, width + 340, 3), (35, 71, 40), dtype=np.uint8)
        for line in pitch_lines():
            pixels = [(width + 12 + round(3 * x), height // 2 - 102 + round(3 * y)) for x, y in line]
            cv2.polylines(pitch, [np.array(pixels, dtype=np.int32)], False, (210, 225, 210), 1, cv2.LINE_AA)

        output.mkdir(parents=True, exist_ok=False)
        writer = cv2.VideoWriter(str(output / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (pitch.shape[1], height))
        positions = []
        try:
            if not writer.isOpened():
                raise ValueError("OpenCV could not create the preview video")
            groups = groupby(map(json.loads, source), key=lambda record: record["frame"])

            def unique_frames():
                previous_frame = -1
                for frame, group in groups:
                    if frame <= previous_frame:
                        raise ValueError("Match records must be in frame order")
                    previous_frame = frame
                    record = next(group)
                    yield frame, record if next(group, None) is None else None

            records = unique_frames()
            pending = next(records, (None, None))
            shot_index = 0
            last_canvas = None
            previous_path = game / f"frame_{first - 1:08d}.png"
            previous_image = cv2.imread(str(previous_path)) if previous_path.is_file() else None
            for frame in range(first, end):
                while pending[0] is not None and pending[0] < frame:
                    pending = next(records, (None, None))
                record = pending[1] if pending[0] == frame else None
                while shot_index < len(shots) and frame >= shots[shot_index][1]:
                    shot_index += 1
                live = shot_index < len(shots) and frame >= shots[shot_index][0]
                if frame > first and round(frame * sample_rate / fps) == round((frame - 1) * sample_rate / fps):
                    if any(frame in shot[:2] for shot in shots):
                        last_canvas = render_frame(None, None, None, pitch, frame, fps, identity, (width, height))
                    writer.write(last_canvas)
                    continue
                path = game / f"frame_{frame:08d}.png"
                image = cv2.imread(str(path)) if path.is_file() else None
                if image is not None and list(image.shape[1::-1]) != image_size:
                    raise ValueError(f"Unexpected frame dimensions in {path}")
                duplicate = image is not None and np.array_equal(image, previous_image)
                previous_image = image
                position = None
                if record is not None and live and image is not None and not duplicate and not record.get("replay"):
                    position = accepted_position(record, identity, review["assignments"], image_size, max_error, reid)
                if position is not None:
                    if len(shots[shot_index]) == 3:
                        x, y = position["pitch_xy_m"]
                        position["pitch_xy_m"] = [PITCH_LENGTH - x, PITCH_WIDTH - y]
                    position.update(frame=frame, timestamp_s=frame / fps, shot=[shot_index, record.get("tracking_shot", record.get("shot_id"))])
                    previous = positions[-1] if positions else None
                    if (previous is not None and previous["shot"] == position["shot"]
                            and position["timestamp_s"] - previous["timestamp_s"] <= 0.25
                            and not plausible_step(previous, position)):
                        position = None
                    else:
                        positions.append(position)
                last_canvas = render_frame(image, record, position, pitch, frame, fps, identity, (width, height))
                writer.write(last_canvas)
        finally:
            writer.release()
    if digest(review_path) != review_hash or digest(matches) != matches_hash:
        raise ValueError("Matches or corrections changed during preview generation. Generate a fresh preview.")
    write_json(output / "positions.json", {
        "identity": identity, "fps": fps, "analysis_fps": sample_rate, "first_frame": first, "end_frame": end,
        "review_sha256": review_hash, "matches_sha256": matches_hash,
        "reid": {"max_distance": reid["max_distance"], "margin": reid["margin"]},
        "max_calibration_error_px": max_error, "live_shots": shots, "positions": positions,
    })


def heatmap(game, output, start_s, end_s, *, players_dir=None):
    from matplotlib.figure import Figure

    data = json.loads((output / "positions.json").read_text())
    players_dir = players_dir or game / "players"
    if (digest(players_dir / "review.json") != data["review_sha256"]
            or digest(players_dir / "matches.jsonl") != data["matches_sha256"]):
        raise ValueError("Matches or corrections changed. Generate and review a fresh preview first.")
    fps = data["fps"]
    preview_start, preview_end = data["first_frame"] / fps, data["end_frame"] / fps
    start_s = preview_start if start_s is None else start_s
    end_s = preview_end if end_s is None else end_s
    if not preview_start <= start_s < end_s <= preview_end:
        raise ValueError("Select a nonempty time range within the reviewed preview")
    weighted = list(dwell(data["positions"], fps, start_s, end_s, data.get("analysis_fps")))
    points = np.asarray([point for point, _ in weighted]).reshape(-1, 2)
    x, y = grid_edges(PITCH_LENGTH, 1), grid_edges(PITCH_WIDTH, 1)
    weights = [seconds for _, seconds in weighted]
    cells, _, _ = np.histogram2d(*points.T, bins=(x, y), weights=weights)
    figure = Figure(figsize=(10, 6), layout="constrained")
    axes = figure.subplots()
    axes.set_facecolor("#28633b")
    occupied = np.ma.masked_equal(cells.T, 0)
    image = axes.pcolormesh(x, y, occupied, cmap="autumn_r", vmin=0, vmax=cells.max() or 1)
    figure.colorbar(image, ax=axes, label="Observed seconds per cell")
    for line in pitch_lines():
        axes.plot(*zip(*line), color="white", linewidth=0.8)
    axes.set(xlim=(0, PITCH_LENGTH), ylim=(PITCH_WIDTH, 0), aspect="equal",
             xlabel="Pitch length (m)", ylabel="Pitch width (m)",
             title=f"{data['identity']} — Observed coverage\n"
                   f"Video {start_s:.2f}–{end_s:.2f} s | Usable observed duration {math.fsum(weights):.3f} s")
    figure.savefig(output / "heatmap.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path, help="Extracted constant-frame-rate match folder")
    parser.add_argument("output", type=Path, help="Preview folder")
    parser.add_argument("--players-dir", type=Path, help="Alternate tracking results directory")
    commands = parser.add_subparsers(dest="command", required=True)
    review = commands.add_parser("preview", help="Save review video and timestamped positions")
    review.add_argument("identity", help="Exported track ID or enrolled TEAM/PLAYER")
    review.add_argument("--live-shots", required=True, type=Path, help="JSON with reviewed [start, end) frame ranges")
    review.add_argument("--first-frame", type=int, default=0)
    review.add_argument("--end-frame", type=int)
    review.add_argument("--max-calibration-error-px", type=float, default=5)
    plot = commands.add_parser("heatmap", help="Plot the reviewed trajectory")
    plot.add_argument("--start-s", type=float)
    plot.add_argument("--end-s", type=float)
    args = parser.parse_args()
    try:
        if args.command == "preview":
            preview(args.game, args.output, args.identity, args.live_shots,
                    args.first_frame, args.end_frame, args.max_calibration_error_px, players_dir=args.players_dir)
            print(f"Review {args.output / 'preview.mp4'} before generating the heatmap")
        else:
            heatmap(args.game, args.output, args.start_s, args.end_s, players_dir=args.players_dir)
            print(f"Saved {args.output / 'heatmap.png'}")
    except (OSError, ValueError, KeyError, cv2.error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
