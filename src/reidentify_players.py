"""Review and match player appearances within one extracted game."""

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import chain, pairwise
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2

if __package__:
    from .calibration import PITCH_LENGTH, PITCH_WIDTH
    from .prtreid_features import PRTReID, appearance_distance
    from .video_to_frames import file_sha256
else:
    from calibration import PITCH_LENGTH, PITCH_WIDTH
    from prtreid_features import PRTReID, appearance_distance
    from video_to_frames import file_sha256


def assign_identities(scores, confirmed, max_distance, margin):
    """Accept a clear best match in both directions, without reusing a player ID."""
    assigned = dict(confirmed)
    reserved = set(confirmed.values())
    for index, row in scores.items():
        ranked = sorted((distance, player) for player, distance in row.items() if math.isfinite(distance))
        if not ranked:
            continue
        distance, player = ranked[0]
        runner_up = ranked[1][0] if len(ranked) > 1 else math.inf
        competitor = min(
            (other.get(player, math.inf) for key, other in scores.items() if key != index),
            default=math.inf,
        )
        if (player not in reserved and distance <= max_distance
                and min(runner_up, competitor) - distance >= margin):
            assigned[index] = player
    return assigned


def compatible(player, identity, frame, shot, previous, fps):
    team = player.get("team")
    if team and team.upper() != identity.split("/")[0]:
        return False
    if not previous or shot is None or fps is None:
        return True
    last_frame, last_shot, last_player = previous
    elapsed = (frame - last_frame) / fps
    if shot != last_shot or not 0 < elapsed <= 1:
        return True
    track, last_track = player.get("track_id"), last_player.get("track_id")
    if track is not None and last_track is not None and track != last_track:
        return False
    pos, last_pos = player.get("pitch_xy_m"), last_player.get("pitch_xy_m")
    if pos is not None and last_pos is not None:
        return math.dist(pos, last_pos) <= 3 + 12 * elapsed
    return True


def load_crops(game, record, image=None):
    if image is None:
        path = game / f"frame_{record['frame']:08d}.png"
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read {path}")
    height, width = image.shape[:2]
    crops = {}
    for index, player in enumerate(record["players"]):
        box = player.get("bbox_xywh")
        if (not box or len(box) != 4 or any(value is None or not math.isfinite(value) for value in box)
                or min(box[2:]) <= 0):
            raise ValueError("Detections need finite bbox_xywh with positive width and height")
        x, y, w, h = box
        left, top = max(0, math.floor(x - w / 2)), max(0, math.floor(y - h / 2))
        right, bottom = min(width, math.ceil(x + w / 2)), min(height, math.ceil(y + h / 2))
        if right - left >= 8 and bottom - top >= 16:
            crops[index] = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2RGB)
    return crops


def detection_records(path, metadata=None):
    with path.open(encoding="utf-8") as source:
        if path.suffix.lower() == ".json":
            document = json.load(source)
            if metadata is not None:
                metadata.update(document.get("metadata", {}))
            yield from document["frames"]
            return
        header = json.loads(source.readline())
        if metadata is not None:
            metadata.update(header)
        for line in source:
            yield json.loads(line)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def correct(game, detections, review, args):
    record = next((record for record in detection_records(detections) if record["frame"] == args.frame), None)
    if record is None or not 0 <= args.index < len(record["players"]):
        raise ValueError("That detection does not exist")
    key = f"{args.frame}:{args.index}"
    assignments = review["assignments"]
    if args.command == "reject":
        assignments[key] = None
        return None
    if args.team == "CLIP" and re.fullmatch(r"player_[0-9]+", args.player):
        identity = args.player
    elif args.team in game["teams"] and re.fullmatch(r"[A-Za-z0-9_-]+", args.player):
        identity = f"{args.team}/{args.player}"
    else:
        raise ValueError("Use CLIP player_001 for an anonymous ID, or a team code and a valid player ID")
    if any(other != key and other.split(":")[0] == str(args.frame) and player == identity
           for other, player in assignments.items()):
        raise ValueError(f"{identity} is already confirmed on another detection in that frame")
    assignments[key] = identity
    profile = review["players"].setdefault(identity, {"team": args.team, "player_id": args.player, "name": None})
    if args.name is not None:
        profile["name"] = args.name
    return identity


def build_gallery(game, detections, review, extract):
    gallery = defaultdict(list)
    pending = defaultdict(list)
    confirmed = {key: value for key, value in review["assignments"].items() if value is not None}
    reference_frames = {int(key.split(":")[0]) for key in confirmed}
    found = set()
    for record in detection_records(detections):
        frame = record["frame"]
        if frame not in reference_frames:
            continue
        crops = load_crops(game, record)
        for index, player in enumerate(record["players"]):
            key = f"{frame}:{index}"
            if key not in confirmed:
                continue
            found.add(key)
            crop = crops.get(index)
            if crop is not None:
                priority = crop.shape[0] * crop.shape[1] * player["confidence"]
                candidates = pending[confirmed[key]]
                candidates.append((priority, key, crop))
                candidates.sort(key=lambda candidate: candidate[0], reverse=True)
                del candidates[5:]
    if found != confirmed.keys():
        raise ValueError("A confirmed detection is missing. Use the original detections for this match.")
    for identity, candidates in pending.items():
        features = extract([crop for _, _, crop in candidates])
        gallery[identity] = [(candidate[1], feature) for candidate, feature in zip(candidates, features)]
    return gallery


def match(game, detections, players_dir, review, extract, max_distance, margin, fps):
    gallery = build_gallery(game, detections, review, extract)
    if not gallery:
        print("No usable confirmed reference crops. Review and confirm players to enable automatic matching.")
    history = {}
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=players_dir, delete=False) as output:
        temporary = Path(output.name)
        try:
            metadata = {}
            records = detection_records(detections, metadata)
            first = next(records, None)
            metadata["reid"] = {
                "max_distance": max_distance, "margin": margin, "device": extract.device,
                "detections_sha256": review["detections_sha256"],
            }
            print(json.dumps(metadata), file=output)
            for record in chain(() if first is None else (first,), records):
                frame, players = record["frame"], record["players"]
                shot = record.get("shot_id")
                manual = {
                    index: review["assignments"][key]
                    for index in range(len(players))
                    if (key := f"{frame}:{index}") in review["assignments"]
                }
                crops = load_crops(game, record) if players and gallery else {}
                queries = {index: crop for index, crop in crops.items() if index not in manual}
                scores = {}
                for index, query in zip(queries, extract(list(queries.values())) if queries else []):
                    scores[index] = {
                        identity: min(appearance_distance(query, feature) for _, feature in references)
                        for identity, references in gallery.items()
                        if compatible(players[index], identity, frame, shot, history.get(identity), fps)
                    }
                assignments = assign_identities(scores, manual, max_distance, margin)
                for index, player in enumerate(players):
                    identity = assignments.get(index)
                    player["identity"] = identity
                    player["identity_status"] = (
                        "unknown" if identity is None else "confirmed" if index in manual else "matched"
                    )
                    player["appearance_distance"] = scores.get(index, {}).get(identity)
                    if identity is not None:
                        history[identity] = (frame, shot, player)
                print(json.dumps(record, allow_nan=False), file=output)
            output.close()
            temporary.replace(players_dir / "matches.jsonl")
        finally:
            temporary.unlink(missing_ok=True)

    for identity, profile in review["players"].items():
        team, player_id = profile["team"], profile["player_id"]
        write_json(players_dir / team / f"{player_id}.json", {
            **profile,
            "confirmed_detections": [key for key, value in review["assignments"].items() if value == identity],
            "references": [
                {"detection": key, "embedding": feature.tolist(), "visibility": visibility.tolist()}
                for key, (feature, visibility) in gallery.get(identity, [])
            ],
        })


@dataclass
class Track:
    frame: int
    sample: int
    box: list
    velocity: tuple
    anchor: object


def box_overlap(left, right):
    x, y, w, h = left
    u, v, a, b = right
    width = max(0, min(x + w / 2, u + a / 2) - max(x - w / 2, u - a / 2))
    height = max(0, min(y + h / 2, v + b / 2) - max(y - h / 2, v - b / 2))
    intersection = width * height
    return intersection / (w * h + a * b - intersection)


def track_frame(record, sample, offset, features, manual, tracks, gallery, fps, max_distance, margin):
    frame, players = record["frame"], record["players"]
    confirmed = [identity for identity in manual.values() if identity is not None]
    if len(confirmed) != len(set(confirmed)):
        raise ValueError(f"Frame {frame} has duplicate manual confirmations for the same player")
    candidates, details = defaultdict(dict), {}
    blocked = set()
    recent = {identity: track for identity, track in tracks.items() if 0 < (frame - track.frame) / fps <= 1}
    for index, query in features.items():
        if index in manual:
            continue
        box = players[index]["bbox_xywh"]
        for identity, track in recent.items():
            elapsed = (frame - track.frame) / fps
            x, y, w, h = track.box
            vx, vy = track.velocity
            predicted = [x + vx * elapsed, y + vy * elapsed, w, h]
            displacement = math.dist(box[:2], predicted[:2]) / max(h, box[3])
            overlap = box_overlap(box, predicted)
            if displacement > 0.6 + elapsed or not 0.5 <= box[3] / h <= 2:
                continue
            blocked.add(index)
            references = [feature for _, feature in gallery.get(identity, ())]
            if not references and track.anchor is not None:
                references.append(track.anchor)
            distance = min((appearance_distance(query, ref) for ref in references), default=math.inf)
            missed = sample - track.sample > 1 or elapsed > 0.35
            if distance > max_distance * (0.8 if missed else 1) or (missed and displacement > 0.65):
                continue
            score = 0.6 * distance + 0.4 * (displacement + 0.25 * (1 - overlap))
            candidates[index][identity] = score
            details[index, identity] = {
                "appearance_distance": distance, "motion_distance_box_heights": displacement,
                "predicted_iou": overlap, "association_cost": score,
            }

    assigned = assign_identities(candidates, manual, math.inf, margin)
    occupied_boxes = [players[index]["bbox_xywh"] for index, identity in assigned.items() if identity]
    for index in sorted(features, key=lambda i: (-players[i]["confidence"], i)):
        box = players[index]["bbox_xywh"]
        if index in assigned or index in blocked or any(box_overlap(box, other) >= 0.75 for other in occupied_boxes):
            continue
        identity = f"player_{offset + index + 1:03d}"
        if identity not in tracks and identity not in assigned.values():
            assigned[index] = identity
            occupied_boxes.append(box)

    for index, player in enumerate(players):
        identity = assigned.get(index)
        status = ("rejected" if index in manual else "unresolved") if identity is None else (
            "confirmed" if index in manual else "matched" if (index, identity) in details else "seeded"
        )
        player.update(identity=identity, identity_status=status, appearance_distance=None)
        if identity is None:
            if candidates.get(index):
                best = min(candidates[index], key=candidates[index].get)
                player.update(details[index, best], candidate_identity=best)
            continue
        player.update(details.get((index, identity), {}))
        previous = tracks.get(identity)
        box = player["bbox_xywh"]
        velocity = (0., 0.)
        if previous and (elapsed := (frame - previous.frame) / fps) <= 1:
            velocity = tuple((value - last) / elapsed for value, last in zip(box[:2], previous.box[:2]))
        # Use accepted matches for motion only. Appearance comes from the seed or manual gallery.
        anchor = features.get(index) if previous is None else previous.anchor
        tracks[identity] = Track(frame, sample, box, velocity, anchor)


def observation(record, index, fps, max_calibration_error, image_size):
    player = record["players"][index]
    result = {
        **{key: player[key] for key in (
            "bbox_xywh", "foot_px", "identity_status", "appearance_distance",
            "motion_distance_box_heights", "predicted_iou", "association_cost", "candidate_identity",
        ) if key in player},
        "player_id": player["identity"], "detection_index": index,
        "detection_confidence": player["confidence"],
        "source_frame": record["frame"], "timestamp_s": record["frame"] / fps,
    }
    error, point = record.get("calibration_error_px"), player.get("pitch_xy_m")
    u, v = player["foot_px"]
    width, height = image_size
    half_box = player["bbox_xywh"][2] / 2
    if (error is not None and 0 <= error <= max_calibration_error and point is not None
            and 0 <= point[0] <= PITCH_LENGTH and 0 <= point[1] <= PITCH_WIDTH
            and 0 < u - half_box < u + half_box < width - 1 and 0 < v < height - 1):
        result.update(pitch_xy_m=point, calibration_error_px=error)
    return result


def draw_review(image, record, trails):
    cv2.putText(image, f"Source frame {record['frame']}", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    current = {}
    for index, player in enumerate(record["players"]):
        identity = player["identity"]
        x, y, w, h = player["bbox_xywh"]
        left, top = round(x - w / 2), round(y - h / 2)
        foot = tuple(map(round, player["foot_px"]))
        label = identity or player["identity_status"]
        color = (0, 165, 255)
        if identity is not None:
            digest = hashlib.sha256(identity.encode()).digest()
            color = tuple(80 + channel % 176 for channel in digest[:3])
            trail = current[identity] = [*trails.get(identity, []), foot][-8:]
            for start, end in pairwise(trail):
                cv2.line(image, start, end, color, 2)
        cv2.rectangle(image, (left, top), (round(x + w / 2), round(y + h / 2)), color, 2)
        cv2.putText(image, f"{index} {label}", (max(0, left), max(16, top - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(image, f"{index} {label}", (max(0, left), max(16, top - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return current


def clip_records(game, detections, video_path, video):
    metadata = {}
    records = list(detection_records(detections, metadata))
    frames = sorted(int(match[1]) for path in game.glob("frame_*.png")
                    if (match := re.fullmatch(r"frame_([0-9]{8,})\.png", path.name)))
    if (not frames or frames[0] != 0 or frames != [record["frame"] for record in records]
            or len(frames) != video.get("extracted_frame_count", len(frames)) or frames[-1] >= video["frame_count"]):
        raise ValueError("Detections must cover the extracted source frames in order, including empty frames")
    source_digest = file_sha256(video_path)
    if video.get("sha256", source_digest) != source_digest or metadata.get("video_sha256", source_digest) != source_digest:
        raise ValueError("Video, extraction and detections must come from the same source clip")
    if metadata.get("extraction_mode", video["extraction_mode"]) != video["extraction_mode"]:
        raise ValueError("Detections and frames use different extraction modes")
    if "sha256" not in video:
        capture = cv2.VideoCapture(str(video_path))
        try:
            if (not capture.isOpened() or video_path.name != video["filename"]
                    or any(round(capture.get(prop)) != video[key] for prop, key in (
                        (cv2.CAP_PROP_FRAME_COUNT, "frame_count"), (cv2.CAP_PROP_FRAME_WIDTH, "width_px"),
                        (cv2.CAP_PROP_FRAME_HEIGHT, "height_px"),
                    )) or not math.isclose(capture.get(cv2.CAP_PROP_FPS), video["fps"], abs_tol=0.01)):
                raise ValueError("Source video does not match the legacy extraction metadata")
        finally:
            capture.release()
    if "video_sha256" not in metadata:
        print("Using legacy detections without a source hash. Verify their origin and boxes in the review video.")
    return records, metadata, source_digest


def track_clip(game, detections, players_dir, review, extract, args, video, prepared):
    records, metadata, source_digest = prepared
    fps = video["fps"]
    size = (video["width_px"], video["height_px"])
    gallery = build_gallery(game, detections, review, extract)
    tracks, trajectories, unresolved, trails = {}, defaultdict(list), [], {}
    offset = 0
    with NamedTemporaryFile(dir=players_dir, suffix=".mp4", delete=False) as handle:
        temporary = Path(handle.name)
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    try:
        if not writer.isOpened():
            raise OSError("Could not open MP4 review writer")
        for sample, record in enumerate(records):
            frame = record["frame"]
            path = game / f"frame_{frame:08d}.png"
            image = cv2.imread(str(path))
            if image is None or image.shape[1::-1] != size:
                raise ValueError(f"Cannot read {path} at the expected video size")
            crops = load_crops(game, record, image)
            features = dict(zip(crops, extract(list(crops.values())))) if crops else {}
            manual = {i: review["assignments"][key] for i in range(len(record["players"]))
                      if (key := f"{frame}:{i}") in review["assignments"]}
            track_frame(record, sample, offset, features, manual, tracks, gallery, fps,
                        args.max_distance, args.margin)
            offset += len(record["players"])
            for index in range(len(record["players"])):
                position = observation(record, index, fps, args.max_calibration_error_px, size)
                if (identity := position["player_id"]) is None:
                    unresolved.append(position)
                else:
                    trajectories[identity].append(position)
            trails = draw_review(image, record, trails)
            end = records[sample + 1]["frame"] if sample + 1 < len(records) else video["frame_count"]
            for _ in range(end - frame):
                writer.write(image)
        writer.release()
        temporary.replace(players_dir / "review.mp4")
    finally:
        writer.release()
        temporary.unlink(missing_ok=True)

    header = {
        **metadata, "video_sha256": source_digest, "source_fps": fps,
        "reid": {
            "detections_sha256": review["detections_sha256"], "device": extract.device,
            "max_distance": args.max_distance, "margin": args.margin,
        },
    }
    matches = players_dir / "matches.jsonl"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=players_dir, delete=False) as output:
        temporary = Path(output.name)
        try:
            for row in chain((header,), records):
                print(json.dumps(row, allow_nan=False), file=output)
            output.close()
            temporary.replace(matches)
        finally:
            temporary.unlink(missing_ok=True)
    write_json(players_dir / "trajectories.json", {
        **header, "players": dict(trajectories), "unresolved": unresolved,
        "max_calibration_error_px": args.max_calibration_error_px,
    })
    print(f"Saved {len(trajectories)} player trajectories and {len(unresolved)} unassigned observations "
          f"to {players_dir / 'trajectories.json'} and {players_dir / 'review.mp4'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path, help="Match folder with numbered PNGs and match metadata")
    parser.add_argument("detections", type=Path, help="Folder detector JSON or calibrated detections JSONL")
    commands = parser.add_subparsers(dest="command", required=True)
    review_frame = commands.add_parser("review", help="List the indexed detections for a frame")
    review_frame.add_argument("frame", type=int)
    confirmation = commands.add_parser("confirm", help="Confirm or correct a detection")
    confirmation.add_argument("frame", type=int)
    confirmation.add_argument("index", type=int)
    confirmation.add_argument("team", type=str.upper, help="Team code, or CLIP for anonymous player IDs")
    confirmation.add_argument("player", help="Match-local player ID")
    confirmation.add_argument("--name", help="Optional manually supplied name")
    rejection = commands.add_parser("reject", help="Mark a detection as unknown")
    rejection.add_argument("frame", type=int)
    rejection.add_argument("index", type=int)
    matching = commands.add_parser("match", help="Run local appearance matching")
    matching.add_argument("--checkpoint", type=Path, required=True)
    matching.add_argument("--max-distance", type=float, required=True)
    matching.add_argument("--margin", type=float, required=True)
    matching.add_argument("--stills", action="store_true", help="Disable tracking and motion gates")
    tracking = commands.add_parser("track", help="Track anonymous players within one uninterrupted shot")
    tracking.add_argument("--video", type=Path, required=True, help="Original source video")
    tracking.add_argument("--checkpoint", type=Path, required=True)
    tracking.add_argument("--max-distance", type=float, default=0.55)
    tracking.add_argument("--margin", type=float, default=0.05, help="Minimum association cost separation")
    tracking.add_argument("--max-calibration-error-px", type=float, default=5)
    args = parser.parse_args()

    players_dir = args.game / "players"
    review_path = players_dir / "review.json"
    try:
        game = json.loads((args.game / f"{args.game.name}.json").read_text(encoding="utf-8"))
        if len(game["teams"]) != 2 or not all(re.fullmatch(r"[A-Z]{3}", team) for team in game["teams"]):
            raise ValueError("Match metadata needs two three-letter uppercase team codes")
        with args.detections.open("rb") as source:
            detection_digest = hashlib.file_digest(source, "sha256").hexdigest()
        review = (json.loads(review_path.read_text(encoding="utf-8")) if review_path.exists()
                  else {"players": {}, "assignments": {}, "detections_sha256": detection_digest})
        if review["detections_sha256"] != detection_digest:
            raise ValueError("This match's corrections refer to a different detection file")
        if args.command == "review":
            results_path = players_dir / "matches.jsonl"
            result = None
            if results_path.exists():
                with results_path.open(encoding="utf-8") as results:
                    metadata = json.loads(results.readline())
                    if metadata.get("reid", {}).get("detections_sha256") == detection_digest:
                        result = next(
                            (record for line in results
                             if (record := json.loads(line))["frame"] == args.frame),
                            None,
                        )
            for frame in detection_records(args.detections):
                if frame["frame"] == args.frame:
                    for index, player in enumerate(frame["players"]):
                        key = f"{args.frame}:{index}"
                        identity = review["assignments"].get(key)
                        last_run = result["players"][index] if result else {}
                        print(json.dumps({
                            "index": index, **player, "confirmed_identity": identity,
                            "manually_reviewed": key in review["assignments"], "last_run_identity": last_run.get("identity"),
                            **{key: last_run[key] for key in (
                                "identity_status", "appearance_distance", "association_cost", "candidate_identity",
                            ) if key in last_run},
                        }))
                    return
            raise ValueError("Frame not found in detections")
        if args.command in ("confirm", "reject"):
            identity = correct(game, args.detections, review, args)
            for team in game["teams"]:
                (players_dir / team).mkdir(parents=True, exist_ok=True)
            write_json(review_path, review)
            print(f"Saved {args.frame}:{args.index} as {identity or 'unknown'}")
            return
        if not (0 < args.max_distance <= 2 and 0 < args.margin <= 2):
            raise ValueError("Distance and ambiguity margin must be in (0, 2]")
        if args.command == "track":
            video = game["video"]
            if not math.isfinite(video["fps"]) or video["fps"] <= 0:
                raise ValueError("Tracking requires a valid source video FPS")
            if not math.isfinite(args.max_calibration_error_px) or args.max_calibration_error_px < 0:
                raise ValueError("Maximum calibration error must be finite and non-negative")
            prepared = clip_records(args.game, args.detections, args.video, video)
        try:
            extract = PRTReID(args.checkpoint)
        except (OSError, ImportError, ValueError, RuntimeError, AttributeError) as error:
            parser.exit(1, f"ReID unavailable: {error}. Existing detections are still usable.\n")
        if args.command == "track":
            players_dir.mkdir(parents=True, exist_ok=True)
            print(f"Running local PRTReID tracking on {extract.device}")
            track_clip(args.game, args.detections, players_dir, review, extract, args, video, prepared)
            return
        fps = None if args.stills else game["video"].get("fps")
        if fps is not None and (not math.isfinite(fps) or fps <= 0):
            fps = None
        for team in game["teams"]:
            (players_dir / team).mkdir(parents=True, exist_ok=True)
        print(f"Running local PRTReID on {extract.device}")
        match(args.game, args.detections, players_dir, review, extract, args.max_distance, args.margin, fps)
        print(f"Saved {players_dir / 'matches.jsonl'}")
    except (OSError, ValueError, KeyError, cv2.error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
