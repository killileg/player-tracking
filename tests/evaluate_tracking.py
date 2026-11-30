"""Compare two saved runs on manually labeled observations from the same detections."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median


def evaluate(directory, sequences):
    trajectories = json.loads((directory / "trajectories.json").read_text())
    with (directory / "matches.jsonl").open() as source:
        header = json.loads(next(source))
        records = {record["frame"]: record["players"] for record in map(json.loads, source)}

    durations = [track[-1]["timestamp_s"] - track[0]["timestamp_s"]
                 for track in trajectories["players"].values()]
    summary = {
        "tracks": len(durations), "single_observation_tracks": durations.count(0),
        "unresolved_observations": len(trajectories["unresolved"]),
        "median_track_span_s": median(durations) if durations else 0,
        "mean_track_span_s": mean(durations) if durations else 0,
        "longest_track_span_s": max(durations, default=0),
    }
    labeled, details = Counter(), {}
    for sequence in sequences:
        counts, used = Counter(), {}
        for player, boxes in sequence["players"].items():
            last_id = None
            in_gap = False
            for frame, index in enumerate(boxes, sequence["first"]):
                counts["labeled_player_observations"] += 1
                if index is None:
                    counts["detector_misses"] += 1
                    in_gap = last_id is not None
                    continue
                observation = records[frame][index]
                identity = observation["identity"]
                if identity is None:
                    counts["detected_without_id"] += 1
                    if observation.get("identity_status") == "tentative" or observation.get("filter_reason"):
                        counts["detected_but_filtered_or_tentative"] += 1
                    in_gap = last_id is not None
                    continue
                counts["assigned_player_observations"] += 1
                if last_id is not None:
                    if identity != last_id:
                        counts["id_changes_after_gap" if in_gap else "id_changes_on_adjacent_samples"] += 1
                    else:
                        counts["same_id_across_gap" if in_gap else "same_id_on_adjacent_samples"] += 1
                if in_gap:
                    counts["gaps_followed_by_reassignment"] += 1
                used.setdefault(identity, set()).add(player)
                last_id, in_gap = identity, False
        false_ids = set()
        for frame, index in sequence["false_boxes"]:
            counts["labeled_false_boxes"] += 1
            if identity := records[frame][index]["identity"]:
                counts["false_boxes_with_id"] += 1
                false_ids.add(identity)
        counts["ids_shared_by_labeled_players"] = sum(len(people) > 1 for people in used.values())
        counts["ids_on_both_labeled_players_and_false_boxes"] = len(false_ids & used.keys())
        details[sequence["name"]] = dict(counts)
        labeled.update(counts)
    motion_path = directory / "camera-motion.json"
    if motion_path.is_file():
        events = json.loads(motion_path.read_text())["frames"]
        summary["camera_motion"] = dict(Counter(event["status"] for event in events))
    return header["reid"]["detections_sha256"], {
        "clip": summary, "labeled": dict(labeled), "sequences": details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("revised", type=Path)
    parser.add_argument("--labels", type=Path, default=Path(__file__).with_name("fixtures") / "barca_inter_tracking.json")
    args = parser.parse_args()
    labels = json.loads(args.labels.read_text())["sequences"]
    baseline_digest, baseline = evaluate(args.baseline, labels)
    revised_digest, revised = evaluate(args.revised, labels)
    if baseline_digest != revised_digest:
        parser.error("runs must use the same detection file")
    print(json.dumps({"baseline": baseline, "revised": revised}, indent=2))


if __name__ == "__main__":
    main()
