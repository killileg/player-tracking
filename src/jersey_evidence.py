"""Measure torso kits and cache local OCR hypotheses for tracked observations."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .json_io import write_json
from .reidentify_players import detection_records
from .roster import load_roster
from .video_to_frames import file_sha256


def frame_image(game, frame):
    image = cv2.imread(str(game / f"frame_{frame:08d}.png"))
    if image is None:
        raise ValueError(f"Missing image for frame {frame}")
    return image


def verify_clip(game, header):
    video = json.loads((game / f"{game.name}.json").read_text())["video"]
    if video.get("sha256") != header.get("video_sha256") or video["fps"] != header.get("source_fps"):
        raise ValueError("Tracking results do not match the extracted clip")
    return video


def region(image, box, half_width, top, bottom):
    x, y, w, h = box
    bounds = (round(x-half_width*w), round(y+top*h), round(x+half_width*w), round(y+bottom*h))
    left, first, right, last = bounds
    if not (0 <= left < right <= image.shape[1] and 0 <= first < last <= image.shape[0]):
        return None, bounds
    return image[first:last, left:right], bounds


def torso_signature(image, box, keep_green=False):
    torso, _ = region(image, box, .29, -.28, .04)
    if torso is None or min(torso.shape[:2]) < 6:
        return None
    h, s, v = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV).reshape(-1, 3).T
    # Keep several hue bins so stripes and mixed-color shirts remain visible.
    green = (h >= 34) & (h <= 81) & (s >= 55)
    skin = (h >= 5) & (h <= 23) & (s >= 35) & (s <= 180) & (v >= 110)
    keep = ~skin if keep_green else ~(green | skin)
    if keep.sum() < max(20, len(h) * .35):
        return None
    h, s, v = h[keep], s[keep], v[keep]
    bins = np.where(v < 65, 12, np.where(s < 62, np.where(v >= 155, 13, 14), (h // 15) % 12))
    count = np.bincount(bins, minlength=15)
    return np.sqrt(count / count.sum())


def ownership(bounds, players, index):
    left, top, right, bottom = bounds
    area = (right-left)*(bottom-top)
    if area <= 0:
        return False
    for other, player in enumerate(players):
        if index == other:
            continue
        x, y, w, h = player["bbox_xywh"]
        overlap = max(0, min(right, x+w/2)-max(left, x-w/2)) * max(0, min(bottom, y+h/2)-max(top, y-h/2))
        if overlap / area >= .15:
            return False
    return True


def jersey_crop(image, players, index):
    box = players[index]["bbox_xywh"]
    crop, bounds = region(image, box, .36, -.28, .14)
    if crop is None or box[3] < 38 or min(crop.shape[:2]) < 9:
        return None, "small_or_clipped"
    if not ownership(bounds, players, index):
        return None, "overlap"
    if cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < 28:
        return None, "blur"
    return crop, None


def classify(signature, examples):
    if signature is None:
        return {"team": None, "role": "unknown", "confidence": 0.}
    scores = sorted((min(float(np.linalg.norm(signature - example)) for example in signatures),
                     role, team or "") for (role, team), signatures in examples.items())
    distance, role, team = scores[0]
    margin = scores[1][0] - distance if len(scores) >= 2 else 0
    confidence = min(1., max(0., margin / .30))
    if distance > .52 or margin < .10:
        role, team = "unknown", ""
    return {"team": team or None, "role": role, "confidence": round(confidence, 3),
            "distance": round(distance, 3), "margin": round(margin, 3)}


def number_hypotheses(rows):
    results = {}
    for row in rows:
        number = row["text"].strip()
        x, y, w, h = row["box"]
        if not re.fullmatch(r"[1-9][0-9]?", number):
            continue
        # Digits at the crop boundary may be fragments of a different number.
        partial = (x < .06 or x+w > .94 or y < .06 or y+h > .94 or w < .10
                   or abs(x+w/2-.5) > .27)
        value = {"number": int(number), "score": row["confidence"], "partial": partial,
                 "rank": row["rank"], "box": row["box"]}
        if int(number) not in results or value["score"] > results[int(number)]["score"]:
            results[int(number)] = value
    return sorted(results.values(), key=lambda r: (-r["score"], r["rank"], r["number"]))


def run_ocr(paths, directory):
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps([str(path) for path in paths]))
    script = Path(__file__).with_name("lineup_ocr.swift")
    result = subprocess.run(["swift", "-module-cache-path", str(directory), str(script), "--batch", str(manifest)],
                            capture_output=True, text=True, check=False)
    if result.returncode:
        raise ValueError(f"Local macOS Vision OCR failed: {result.stderr.strip()}")
    return [number_hypotheses(rows) for rows in json.loads(result.stdout)]


def collect(game, matches, roster_path, config_path):
    roster = load_roster(roster_path)
    config = json.loads(config_path.read_text())
    header = {}
    records = list(detection_records(matches, header))
    verify_clip(game, header)
    by_frame = {row["frame"]: row for row in records}
    examples = defaultdict(list)
    for example in config["examples"]:
        role, team = example["role"], example.get("team")
        if ((role in ("player", "goalkeeper") and team not in roster["teams"])
                or (role == "referee" and team is not None)
                or role not in ("player", "goalkeeper", "referee")):
            raise ValueError("Kit examples need an explicit valid team and role")
        frame, index = example["frame"], example["index"]
        row = by_frame.get(frame)
        if row is None or type(index) is not int or not 0 <= index < len(row["players"]):
            raise ValueError(f"Unknown kit example {frame}:{index}")
        signature = torso_signature(frame_image(game, frame), row["players"][index]["bbox_xywh"], role == "goalkeeper")
        if signature is None:
            raise ValueError(f"Kit example {frame}:{index} has no usable torso")
        examples[role, team].append(signature)
    if len(examples) < 2:
        raise ValueError("Review at least two distinct kit groups before extracting evidence")

    evidence, ocr_paths, sampled = {}, {}, set()
    with TemporaryDirectory(prefix="jersey-ocr-") as temp:
        directory = Path(temp)
        for sample, record in enumerate(records):
            frame = record["frame"]
            image = frame_image(game, frame)
            image_digest = hashlib.sha256(image.tobytes()).hexdigest()
            for index, player in enumerate(record["players"]):
                key = f"{frame}:{index}"
                _, torso_bounds = region(image, player["bbox_xywh"], .29, -.28, .04)
                sig = torso_signature(image, player["bbox_xywh"], player.get("class") == "goalkeeper") if ownership(
                    torso_bounds, record["players"], index) else None
                kit = classify(sig, examples)
                evidence[key] = {"kit": kit, "jersey_hypotheses": [], "crop_sha256": None,
                                 "image_sha256": image_digest}
                if not player.get("identity") or kit["role"] == "referee":
                    evidence[key]["ocr_status"] = "untracked_or_referee"
                    continue
                crop, reason = jersey_crop(image, record["players"], index)
                if reason:
                    evidence[key]["ocr_status"] = reason
                    continue
                slot = player["identity"], sample // 6
                if slot in sampled:
                    evidence[key]["ocr_status"] = "not_sampled"
                    continue
                sampled.add(slot)
                digest = hashlib.sha256(str(crop.shape).encode() + crop.tobytes()).hexdigest()
                evidence[key]["crop_sha256"] = digest
                evidence[key]["ocr_status"] = "read"
                if digest not in ocr_paths:
                    path = directory / f"{digest}.png"
                    if not cv2.imwrite(str(path), cv2.resize(crop, None, fx=8, fy=8, interpolation=cv2.INTER_CUBIC)):
                        raise OSError("Could not save an OCR crop")
                    ocr_paths[digest] = path
        results = dict(zip(ocr_paths, run_ocr(list(ocr_paths.values()), directory), strict=True)) if ocr_paths else {}
        for item in evidence.values():
            if item["crop_sha256"] is not None:
                item["jersey_hypotheses"] = results[item["crop_sha256"]]
    return {"schema_version": 1, "matches_sha256": file_sha256(matches),
            "kit_config_sha256": file_sha256(config_path), "observations": evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("game", "matches", "roster", "kits", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError(args.output)
        result = collect(args.game, args.matches, args.roster, args.kits)
        write_json(args.output, result, exclusive=True)
        print(f"Saved evidence for {len(result['observations'])} observations to {args.output}")
    except (OSError, ValueError, KeyError, cv2.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
