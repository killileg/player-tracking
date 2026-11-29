"""Review and match player appearances within one extracted game."""

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2

if __package__:
    from .prtreid_features import PRTReID, appearance_distance
else:
    from prtreid_features import PRTReID, appearance_distance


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


def load_crops(game, record):
    path = game / f"frame_{record['frame']:08d}.png"
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read {path}")
    height, width = image.shape[:2]
    crops = {}
    for index, player in enumerate(record["players"]):
        box = player.get("bbox_xywh")
        if not box or any(value is None or not math.isfinite(value) for value in box):
            raise ValueError("Detections need bbox_xywh. Regenerate older detections with detect_players.py.")
        x, y, w, h = box
        left, top = max(0, math.floor(x - w / 2)), max(0, math.floor(y - h / 2))
        right, bottom = min(width, math.ceil(x + w / 2)), min(height, math.ceil(y + h / 2))
        if right - left >= 8 and bottom - top >= 16:
            crops[index] = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2RGB)
    return crops


def detection_records(path):
    with path.open(encoding="utf-8") as source:
        json.loads(source.readline())  # detect_players.py metadata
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
    if args.team not in game["teams"] or not re.fullmatch(r"[A-Za-z0-9_-]+", args.player):
        raise ValueError("Use a team from the game metadata and a player ID made of letters, digits, _ or -")
    identity = f"{args.team}/{args.player}"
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
            with detections.open(encoding="utf-8") as source:
                metadata = json.loads(source.readline())
            metadata["reid"] = {
                "max_distance": max_distance, "margin": margin, "device": extract.device,
                "detections_sha256": review["detections_sha256"],
            }
            print(json.dumps(metadata), file=output)
            for record in detection_records(detections):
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
        team, player_id = identity.split("/")
        write_json(players_dir / team / f"{player_id}.json", {
            **profile,
            "confirmed_detections": [key for key, value in review["assignments"].items() if value == identity],
            "references": [
                {"detection": key, "embedding": feature.tolist(), "visibility": visibility.tolist()}
                for key, (feature, visibility) in gallery.get(identity, [])
            ],
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path, help="Match folder with numbered PNGs and match metadata")
    parser.add_argument("detections", type=Path, help="Player detections JSONL")
    commands = parser.add_subparsers(dest="command", required=True)
    review_frame = commands.add_parser("review", help="List the indexed detections for a frame")
    review_frame.add_argument("frame", type=int)
    confirmation = commands.add_parser("confirm", help="Confirm or correct a detection")
    confirmation.add_argument("frame", type=int)
    confirmation.add_argument("index", type=int)
    confirmation.add_argument("team", type=str.upper)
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
                        suggestion = result["players"][index]["identity"] if result else None
                        print(json.dumps({
                            "index": index, **player, "confirmed_identity": identity,
                            "manually_reviewed": key in review["assignments"], "last_run_identity": suggestion,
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
        try:
            extract = PRTReID(args.checkpoint)
        except (OSError, ImportError, ValueError, RuntimeError, AttributeError) as error:
            parser.exit(1, f"ReID unavailable: {error}. Existing detections are still usable.\n")
        fps = None if args.stills else game["video"].get("fps")
        if fps is not None and (not math.isfinite(fps) or fps <= 0):
            fps = None
        for team in game["teams"]:
            (players_dir / team).mkdir(parents=True, exist_ok=True)
        print(f"Running local PRTReID on {extract.device}")
        match(args.game, args.detections, players_dir, review, extract, args.max_distance, args.margin, fps)
        print(f"Saved {players_dir / 'matches.jsonl'}")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
