"""Resolve cached kit and jersey evidence, then propagate it through compatible tracks."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from .jersey_evidence import frame_image, verify_clip
from .json_io import write_json
from .prtreid_features import PRTReID, appearance_distance
from .reidentify_players import box_overlap, draw_review, load_crops
from .roster import load_roster
from .video_to_frames import file_sha256


def frame_index(key):
    return int(key.split(":")[0])


def confident_kit(item):
    kit = item["kit"]
    return (kit["role"], kit["team"]) if kit["role"] != "unknown" and kit["confidence"] >= .55 else None


def strong_number(item):
    hypotheses = item["jersey_hypotheses"]
    if not hypotheses:
        return None
    best, *other = hypotheses
    if (best["partial"] or best["score"] < .90 or not item["crop_sha256"]
            or any(alternative["score"] >= best["score"] - .15 for alternative in other)):
        return None
    return best["number"]


def verified_motion(records, frame_order, start, end):
    return (records[start].get("tracking_shot") == records[end].get("tracking_shot")
            and all(records[frame_order[i]].get("camera_motion", {}).get("status") == "reliable"
                    for i in range(frame_order.index(start)+1, frame_order.index(end)+1)))


def known_pitch(record, player):
    error = record.get("calibration_error_px")
    point = player.get("pitch_xy_m")
    return point if (error is not None and 0 <= error <= 5 and point is not None
                     and 0 <= point[0] <= 105 and 0 <= point[1] <= 68) else None


def plausible_pitch(left, right, elapsed):
    return left is None or right is None or math.dist(left, right) <= .75 + 12 * elapsed


def track_segments(records, frame_order, players, evidence, assignments, fps, limits):
    histories = defaultdict(list)
    for key, player in players.items():
        if player.get("identity"):
            histories[player["identity"]].append(key)
    segments = []
    for history in histories.values():
        segment, previous_kit = [], None
        for key in history:
            if key in assignments and assignments[key] is None:
                if segment:
                    segments.append(segment)
                segment, previous_kit = [], None
                continue
            kit = confident_kit(evidence[key])
            if segment:
                left, right = frame_index(segment[-1]), frame_index(key)
                player = players[key]
                elapsed = (right-left)/fps
                gap = frame_order.index(right) - frame_order.index(left) > 1
                distance = player.get("appearance_distance")
                motion_distance = player.get("motion_distance_box_heights")
                threshold = limits["max_distance"] * (.8 if gap else 1.)
                valid = (0 < elapsed <= .5 and verified_motion(records, frame_order, left, right)
                         and not player.get("motion_uncertain")
                         and (distance is not None and 0 <= distance <= threshold
                              and motion_distance is not None
                              and 0 <= motion_distance <= (.5 if gap else .65 + elapsed)
                              and (not gap or player.get("recovered")))
                         and plausible_pitch(known_pitch(records[left], players[segment[-1]]),
                                             known_pitch(records[right], player), elapsed))
                if not valid or (kit and previous_kit and kit != previous_kit):
                    segments.append(segment)
                    segment, previous_kit = [], None
            segment.append(key)
            previous_kit = kit or previous_kit
        if segment:
            segments.append(segment)
    # A manually corrected box can itself be the only observation of this identity.
    tracked = {key for segment in segments for key in segment}
    segments.extend([key] for key, identity in assignments.items() if identity and key not in tracked)
    return segments


def team_vote(segment, evidence, fps):
    groups = defaultdict(list)
    for key in segment:
        kit = confident_kit(evidence[key])
        if kit:
            groups[kit].append(key)
    if len(groups) != 1:
        return None, []
    kit, support = next(iter(groups.items()))
    frames = {frame_index(key) for key in support}
    images = {evidence[key].get("image_sha256", key) for key in support}
    if len(images) < 3 or (max(frames)-min(frames))/fps < .25:
        return None, []
    return kit, support


def direct_anchors(segment, evidence, jersey_lookup, manual, fps):
    kit, support = team_vote(segment, evidence, fps)
    if kit is None or kit[1] is None:
        return {}, support
    reads = [(key, strong_number(evidence[key])) for key in segment]
    numbers = {number for _, number in reads if number is not None}
    if len(numbers) != 1:
        return {}, support
    number = next(iter(numbers))
    identity = jersey_lookup.get((kit[1], number))
    if identity is None or any(manual[key] != identity for key in segment if key in manual):
        return {}, support
    keys = [key for key, value in reads if value == number and
            confident_kit(evidence[key]) in (None, kit)]
    distinct = {evidence[key]["crop_sha256"] for key in keys}
    frames = {frame_index(key) for key in keys}
    images = {evidence[key].get("image_sha256", key) for key in keys}
    if min(len(distinct), len(images)) < 2 or (max(frames)-min(frames))/fps < .25:
        return {}, support
    return {key: identity for key in keys}, support


def endpoint_candidates(segments, anchors, records, frames, players, evidence, fps):
    for i, left in enumerate(segments):
        end_key = left[-1]
        end = frame_index(end_key)
        left_kit, _ = team_vote(left, evidence, fps)
        if left_kit is None or left_kit[1] is None:
            continue
        for j, right in enumerate(segments):
            start_key = right[0]
            start = frame_index(start_key)
            elapsed = (start-end)/fps
            if (not 0 < elapsed <= .5 or not (anchors[i] or anchors[j])
                    or players[end_key].get("identity") == players[start_key].get("identity")):
                continue
            if anchors[i] and anchors[j] and anchors[i] != anchors[j]:
                continue
            right_kit, _ = team_vote(right, evidence, fps)
            if (right_kit != left_kit or not verified_motion(records, frames, end, start)
                    or players[end_key].get("motion_uncertain") or players[start_key].get("motion_uncertain")):
                continue
            x, y, w, h = players[end_key]["bbox_xywh"]
            for frame in frames[frames.index(end)+1:frames.index(start)+1]:
                matrix = records[frame]["camera_motion"].get("matrix")
                if matrix is None:
                    break
                (a, b, tx), (c, d, ty) = matrix
                x, y = a*x + b*y + tx, c*x + d*y + ty
                scale = math.hypot(a, c)
                w, h = w*scale, h*scale
            else:
                target = players[start_key]["bbox_xywh"]
                predicted = [x, y, w, h]
                if (max(h, target[3]) > 0 and math.dist(predicted[:2], target[:2]) <= .45 * max(h, target[3])
                        and box_overlap(predicted, target) >= .20
                        and plausible_pitch(known_pitch(records[end], players[end_key]),
                                            known_pitch(records[start], players[start_key]), elapsed)):
                    yield i, j, end_key, start_key


def joined_segments(segments, anchors, records, frames, players, evidence, fps, limits, features):
    if features is None:
        return segments
    pairs = list(endpoint_candidates(segments, anchors, records, frames, players, evidence, fps))
    if not pairs:
        return segments
    embeddings = features({key for _, _, left, right in pairs for key in (left, right)})
    scores = {}
    cutoff = min(.42, .8 * limits["max_distance"])
    for i, j, left, right in pairs:
        if left in embeddings and right in embeddings:
            score = appearance_distance(embeddings[left], embeddings[right])
            if score <= cutoff:
                scores[i, j] = score
    links = {}
    for (i, j), score in scores.items():
        competitor = min((value for (a, b), value in scores.items() if (a, b) != (i, j) and (a == i or b == j)),
                         default=math.inf)
        if competitor - score >= max(.08, limits["margin"]):
            links[i] = j
    result = []
    for index in range(len(segments)):
        if index in links.values():
            continue
        chain = list(segments[index])
        while index in links:
            index = links[index]
            chain.extend(segments[index])
        result.append(chain)
    return result


def identify(rows, header, evidence, roster, review, features=None):
    records = {row["frame"]: row for row in rows}
    frames = list(records)
    fps, limits = header["source_fps"], header["reid"]
    players = {f"{frame}:{i}": player for frame, row in records.items()
               for i, player in enumerate(row["players"])}
    if players.keys() != evidence.keys():
        raise ValueError("Evidence observations do not match tracking results")
    jersey_lookup, names = {}, {}
    for team, roster_team in roster["teams"].items():
        for player in roster_team["players"]:
            identity = f'{team}/{player["player_id"]}'
            names[identity] = team, player
            if player["review_status"] == "reviewed":
                jersey_lookup[team, player["jersey_number"]] = identity

    assignments = review["assignments"]
    if not assignments.keys() <= players.keys():
        raise ValueError("Manual corrections refer to missing detections")
    manual = {}
    for key, value in assignments.items():
        if value in names:
            manual[key] = value
        elif value and "/" in value:
            team, number = value.split("/", 1)
            if number.isdecimal() and (team, int(number)) in jersey_lookup:
                manual[key] = jersey_lookup[team, int(number)]
    segments = track_segments(records, frames, players, evidence, assignments, fps, limits)
    automatic, support, conflicts = {}, {}, set()
    for segment in segments:
        found, kit_support = direct_anchors(segment, evidence, jersey_lookup, manual, fps)
        if len({strong_number(evidence[key]) for key in segment} - {None}) > 1:
            conflicts.update(segment)
        automatic.update({key: value for key, value in found.items() if key not in assignments})
        support.update({key: kit_support for key in segment})
    anchors = [set(manual.get(key) or automatic.get(key) for key in segment) - {None} for segment in segments]
    segments = joined_segments(segments, anchors, records, frames, players, evidence, fps, limits, features)

    output = {}
    for key, player in players.items():
        original = player.get("identity")
        kit = evidence[key]["kit"]
        output[key] = {
            "frame": frame_index(key), "detection_index": int(key.split(":")[1]),
            "tracking_id": original,
            "tracking_shot": records[frame_index(key)].get("tracking_shot"),
            "camera_motion_status": records[frame_index(key)].get("camera_motion", {}).get("status"),
            "anonymous_track_id": original if original and re.fullmatch(r"player_\d+", original) else None,
            "team_hypothesis": kit["team"], "team_confidence": kit["confidence"], "kit_role": kit["role"],
            "kit_support": support.get(key, []),
            "jersey_hypotheses": evidence[key]["jersey_hypotheses"],
            "ocr_status": evidence[key]["ocr_status"],
            "identity_source": "unresolved", "roster_player_id": None, "roster_team": None,
            "supporting_detections": [], **{field: player[field] for field in (
                "appearance_distance", "gallery_appearance_distance", "association_reference",
                "motion_distance_box_heights", "association_cost", "predicted_iou",
                "recovered", "camera_compensated", "motion_uncertain",
                "candidate_identity", "filter_reason",
            ) if field in player},
        }
        if key in assignments:
            output[key]["manual_decision"] = assignments[key]

    def assign(key, identity, source, sources):
        team, player = names[identity]
        output[key].update(roster_team=team, roster_player_id=player["player_id"],
                           jersey_number=player["jersey_number"], roster_name=player["display_name"],
                           identity_source=source, supporting_detections=sources)

    for key in conflicts:
        output[key]["identity_issue"] = "conflicting_jersey_readings"
    for key, identity in manual.items():
        assign(key, identity, "manual", [key])
    for segment in segments:
        sources = {key: manual.get(key) or automatic[key] for key in segment if key in manual or key in automatic}
        identities = set(sources.values())
        if any(key in conflicts for key in segment):
            continue
        if len(identities) != 1:
            if len(identities) > 1:
                for key in segment:
                    output[key]["identity_issue"] = "conflicting_anchors"
            continue
        identity = next(iter(identities))
        team, player = names[identity]
        number = player["jersey_number"]
        if any((confident_kit(evidence[key]) is not None and confident_kit(evidence[key])[1] != team)
               or strong_number(evidence[key]) not in (None, number) for key in segment):
            for key in segment:
                output[key]["identity_issue"] = "contradictory_kit_or_jersey"
            continue
        for key in segment:
            if key in assignments:
                continue
            closest = min(sources, key=lambda anchor: abs(frame_index(anchor)-frame_index(key)))
            source = "directly_observed" if key in automatic else "propagated"
            supporting = [anchor for anchor in segment if anchor in automatic] if key in automatic else [closest]
            assign(key, identity, source, supporting)

    occupied = defaultdict(list)
    for key, observation in output.items():
        if observation["roster_player_id"]:
            occupied[observation["frame"], observation["roster_team"], observation["roster_player_id"]].append(key)
    invalidated = set()
    for keys in occupied.values():
        if len(keys) > 1:
            for key in keys:
                if key not in manual:
                    invalidated.add(key)
    for key, observation in output.items():
        if key in invalidated or any(anchor in invalidated for anchor in observation["supporting_detections"]):
            observation.update(identity_source="unresolved", roster_player_id=None, roster_team=None,
                               supporting_detections=[], identity_issue="competing_detections")
            for field in ("jersey_number", "roster_name"):
                observation.pop(field, None)
    if any(len([key for key in keys if key in manual]) > 1 for keys in occupied.values()):
        raise ValueError("Conflicting manual roster confirmations in one frame")
    return output


def extract_endpoints(game, records, keys, checkpoint):
    extract = PRTReID(checkpoint)
    by_frame = defaultdict(set)
    for key in keys:
        frame, index = map(int, key.split(":"))
        by_frame[frame].add(index)
    chosen = {}
    for frame, wanted in by_frame.items():
        record = records[frame]
        crops = load_crops(game, record)
        chosen.update({f"{frame}:{i}": crops[i] for i in sorted(wanted) if i in crops})
    return dict(zip(chosen, extract(list(chosen.values())), strict=True)) if chosen else {}


def render(game, rows, header, observations, target):
    meta = verify_clip(game, header)
    size = (meta["width_px"], meta["height_px"])
    fps = header["source_fps"]
    with NamedTemporaryFile(dir=target.parent, suffix=".mp4", delete=False) as handle:
        temporary = Path(handle.name)
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"avc1"), fps, size)
    if not writer.isOpened():
        writer.release()
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    trails = {}
    try:
        if not writer.isOpened():
            raise OSError("Could not encode review video")
        for sample, row in enumerate(rows):
            frame = row["frame"]
            image = frame_image(game, frame)
            if row.get("camera_motion", {}).get("status") == "cut":
                trails.clear()
            players = []
            for index, original in enumerate(row["players"]):
                observation = observations[f"{frame}:{index}"]
                player = {k: v for k, v in original.items() if k not in ("roster_name", "jersey_number")}
                if observation["roster_player_id"]:
                    player.update(identity=f'{observation["roster_team"]}/{observation["roster_player_id"]}',
                                  roster_name=observation["roster_name"], jersey_number=observation["jersey_number"],
                                  roster_identity_source=observation["identity_source"])
                elif observation.get("manual_decision", True) is None:
                    player.update(identity=None, identity_status="rejected")
                players.append(player)
            trails = draw_review(image, {**row, "players": players}, trails)
            end = rows[sample+1]["frame"] if sample+1 < len(rows) else meta["frame_count"]
            for _ in range(end-frame):
                writer.write(image)
        writer.release()
        temporary.replace(target)
    finally:
        writer.release()
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("game", "matches", "roster", "evidence", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--review", type=Path, help="Manual review JSON, defaults to the tracking folder")
    parser.add_argument("--checkpoint", type=Path, help="Enable PRTReID checks for short links between track segments")
    args = parser.parse_args()
    try:
        with args.matches.open() as source:
            header = json.loads(next(source))
            rows = list(map(json.loads, source))
        verify_clip(args.game, header)
        cache = json.loads(args.evidence.read_text())
        if cache.get("schema_version") != 1 or cache["matches_sha256"] != file_sha256(args.matches):
            raise ValueError("OCR cache belongs to a different tracking run")
        review_path = args.review or args.matches.with_name("review.json")
        review = json.loads(review_path.read_text())
        if review["detections_sha256"] != header["reid"]["detections_sha256"]:
            raise ValueError("Manual review belongs to a different detection file")
        roster = load_roster(args.roster)
        records = {row["frame"]: row for row in rows}
        features = None
        if args.checkpoint:
            def features(keys):
                return extract_endpoints(args.game, records, keys, args.checkpoint)
        observations = identify(rows, header, cache["observations"], roster, review, features)
        args.output.mkdir(parents=True, exist_ok=False)
        render(args.game, rows, header, observations, args.output / "review.mp4")
        counts = dict(Counter(r["identity_source"] for r in observations.values()))
        write_json(args.output / "identities.json", {
            "schema_version": 1, "matches_sha256": cache["matches_sha256"],
            "roster_sha256": file_sha256(args.roster), "evidence_sha256": file_sha256(args.evidence),
            "review_sha256": file_sha256(review_path), "counts": counts, "observations": observations,
        }, exclusive=True)
        print(counts)
    except (OSError, ValueError, KeyError, cv2.error, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
