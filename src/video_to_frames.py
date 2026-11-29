"""Save each decoded video frame as a numbered PNG."""

import argparse
import json
import math
import re
from datetime import date
from pathlib import Path

import cv2


def extract_frames(video, output_root, team1, team2, match_date):
    if not video.is_file():
        raise ValueError(f"Video file not found: {video}")
    if any(re.fullmatch(r"[A-Za-z]{3}", team) is None for team in (team1, team2)):
        raise ValueError("Team codes must each contain exactly three letters")
    teams = [team1.upper(), team2.upper()]
    match_name = f"{teams[0]}_{teams[1]}_{match_date.isoformat()}"
    output_dir = output_root / match_name

    capture = cv2.VideoCapture(str(video))
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Cannot read any frames from {video}")

        output_dir.mkdir(parents=True)
        height, width = frame.shape[:2]
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_index = 0
        while ok:
            destination = output_dir / f"frame_{frame_index:08d}.png"
            if not cv2.imwrite(str(destination), frame):
                raise OSError(f"Could not write {destination}")
            frame_index += 1
            ok, frame = capture.read()
        metadata = {
            "teams": teams,
            "date": match_date.isoformat(),
            "video": {
                "filename": video.name,
                "width_px": width,
                "height_px": height,
                "fps": fps if math.isfinite(fps) and fps > 0 else None,
                "frame_count": frame_index,
            },
        }
        with (output_dir / f"{match_name}.json").open("x", encoding="utf-8") as output:
            json.dump(metadata, output, indent=2)
            output.write("\n")
        return frame_index, output_dir
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Input video file")
    parser.add_argument("output_root", type=Path, help="Parent directory for match folders")
    parser.add_argument("--team1", required=True, help="First team's three-letter code")
    parser.add_argument("--team2", required=True, help="Second team's three-letter code")
    parser.add_argument("--date", required=True, type=date.fromisoformat, help="Match date (YYYY-MM-DD)")
    args = parser.parse_args()
    try:
        count, output_dir = extract_frames(args.video, args.output_root, args.team1, args.team2, args.date)
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Saved {count} frames and match metadata to {output_dir}")


if __name__ == "__main__":
    main()
