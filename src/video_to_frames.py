"""Save sampled or full video frames as numbered PNGs."""

import argparse
import hashlib
import json
import math
import re
from datetime import date
from pathlib import Path

import cv2

if __package__:
    from .roster import initialize, load_roster
else:
    from roster import initialize, load_roster


LIGHT_FPS = 8


def file_sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def extract_frames(video, output_root, team1, team2, match_date, mode="light"):
    if not video.is_file():
        raise ValueError(f"Video file not found: {video}")
    if any(re.fullmatch(r"[A-Za-z]{3}", team) is None for team in (team1, team2)):
        raise ValueError("Team codes must each contain exactly three letters")
    if mode not in ("full", "light"):
        raise ValueError("Mode must be 'full' or 'light'")
    teams = [team1.upper(), team2.upper()]
    if teams[0] == teams[1]:
        raise ValueError("A clip needs two distinct team codes")
    match_name = f"{teams[0]}_{teams[1]}_{match_date.isoformat()}"
    if mode == "light":
        match_name = f"light_{match_name}"
    output_dir = output_root / match_name

    capture = cv2.VideoCapture(str(video))
    marker = None
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Cannot read any frames from {video}")

        roster_file = output_dir / "roster.json"
        if output_dir.exists():
            if any(path.name not in ("roster.json", ".roster.json.lock") for path in output_dir.iterdir()):
                raise FileExistsError(f"Match folder already contains extraction data: {output_dir}")
            if roster_file.exists() and set(load_roster(roster_file)["teams"]) != set(teams):
                raise ValueError("Existing roster team codes do not match the clip")
        else:
            output_dir.mkdir(parents=True)
        extracting = output_dir / ".extracting"
        with extracting.open("x"):
            marker = extracting
        height, width = frame.shape[:2]
        fps = capture.get(cv2.CAP_PROP_FPS)
        source_index = 0
        saved_count = 0
        last_sample = -1
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video has no valid frame rate")
        while ok:
            sample_index = round(source_index * LIGHT_FPS / fps)
            if mode == "full" or sample_index > last_sample:
                destination = output_dir / f"frame_{source_index:08d}.png"
                if not cv2.imwrite(str(destination), frame):
                    raise OSError(f"Could not write {destination}")
                last_sample = sample_index
                if saved_count == 0:
                    initialize(roster_file, teams)
                saved_count += 1
            source_index += 1
            ok, frame = capture.read()
        metadata = {
            "teams": teams,
            "date": match_date.isoformat(),
            "video": {
                "filename": video.name,
                "sha256": file_sha256(video),
                "width_px": width,
                "height_px": height,
                "fps": fps if math.isfinite(fps) and fps > 0 else None,
                "frame_count": source_index,
                "extracted_frame_count": saved_count,
                "analysis_fps": min(LIGHT_FPS, fps) if mode == "light" else fps,
                "extraction_mode": mode,
            },
        }
        with (output_dir / f"{match_name}.json").open("x", encoding="utf-8") as output:
            json.dump(metadata, output, indent=2)
            output.write("\n")
        return saved_count, output_dir
    finally:
        capture.release()
        if marker is not None:
            marker.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Input video file")
    parser.add_argument("output_root", type=Path, help="Parent directory for match folders")
    parser.add_argument("--team1", required=True, help="First team's three-letter code")
    parser.add_argument("--team2", required=True, help="Second team's three-letter code")
    parser.add_argument("--date", required=True, type=date.fromisoformat, help="Match date (YYYY-MM-DD)")
    parser.add_argument("--mode", choices=("full", "light"), default="light",
                        help=f"light samples about {LIGHT_FPS} fps (default), full saves every frame")
    args = parser.parse_args()
    try:
        count, output_dir = extract_frames(args.video, args.output_root, args.team1, args.team2,
                                           args.date, args.mode)
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Saved {count} frames and match metadata to {output_dir}")


if __name__ == "__main__":
    main()
