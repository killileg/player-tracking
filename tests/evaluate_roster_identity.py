"""Score roster output on the visually labeled 8 fps clip observations."""

import argparse
from collections import Counter
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("identities", type=Path)
    parser.add_argument("--labels", type=Path, default=Path(__file__).with_name("fixtures") / "barca_inter_20s_identity.json")
    args = parser.parse_args()
    observed = json.loads(args.identities.read_text())
    rows = json.loads(args.labels.read_text())["observations"]
    scores = Counter()
    last_identity = {}
    for label in sorted(rows, key=lambda row: tuple(map(int, row["key"].split(":")))):
        result = observed["observations"][label["key"]]
        if result["identity_source"] == "manual":
            raise ValueError(f'Holdout overlaps a manual anchor: {label["key"]}')
        expected_kit = label["role"], label["team"]
        actual_kit = result["kit_role"], result["team_hypothesis"]
        scores["kit_correct" if actual_kit == expected_kit else
               "kit_unresolved" if actual_kit[0] == "unknown" else "kit_wrong"] += 1
        jersey = label["jersey"]
        if label["readable"]:
            scores["readable_numbers"] += 1
            if result["ocr_status"] == "read":
                scores["readable_numbers_sampled"] += 1
            if result["jersey_hypotheses"]:
                top = result["jersey_hypotheses"][0]
                scores["ocr_correct" if top["number"] == jersey else "ocr_wrong"] += 1
            else:
                scores["ocr_no_hypothesis"] += 1
        if label.get("overlap"):
            scores["overlapping_crops_rejected"] += result["ocr_status"] == "overlap"
        if jersey is not None:
            actual = result["roster_team"], result.get("jersey_number")
            expected = label["team"], jersey
            if actual == expected:
                scores["identity_correct"] += 1
            elif result["roster_player_id"] is None:
                scores["identity_unresolved"] += 1
            else:
                scores["identity_wrong"] += 1
            if result["roster_player_id"] is not None:
                if expected in last_identity and last_identity[expected] != actual:
                    scores["observed_identity_switches"] += 1
                last_identity[expected] = actual
        else:
            excluded = label.get("exclude_identity")
            forbidden = (f'{result["roster_team"]}/{result.get("jersey_number")}' == excluded
                         if excluded else result["roster_player_id"] is not None)
            scores["forbidden_assignments"] += forbidden
    for field in ("kit_wrong", "identity_wrong", "observed_identity_switches", "ocr_wrong", "forbidden_assignments"):
        scores[field] += 0
    print(json.dumps({"holdout_observations": len(rows), "run_counts": observed["counts"],
                      "metrics": dict(scores)}, indent=2))


if __name__ == "__main__":
    main()
