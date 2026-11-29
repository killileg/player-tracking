"""Small CPU evaluation on hand-labeled World Cup 2014 test stills (26–30)."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from src.prtreid_features import PRTReID, appearance_distance
from src.reidentify_players import assign_identities


# XYXY boxes at 1000 px display width. The columns follow six players by
# visual continuity through the same shot. BRA/4 and GER/2 stay unenrolled.
PLAYERS = ["BRA/1", "BRA/2", "BRA/3", "BRA/4", "GER/1", "GER/2"]
ENROLLED = {"BRA/1", "BRA/2", "BRA/3", "GER/1"}
BOXES = {
    26: [(31, 376, 84, 456), (708, 264, 736, 317), (318, 246, 347, 293),
         (14, 259, 39, 317), (230, 175, 258, 219), (389, 192, 422, 244)],
    27: [(62, 388, 117, 463), (592, 298, 626, 347), (258, 263, 292, 315),
         (74, 278, 105, 328), (222, 190, 242, 235), (380, 205, 404, 263)],
    28: [(112, 381, 178, 458), (567, 307, 608, 360), (242, 258, 282, 315),
         (69, 280, 105, 343), (191, 187, 219, 232), (359, 210, 385, 264)],
    29: [(193, 378, 237, 460), (602, 317, 646, 381), (249, 241, 292, 305),
         (69, 276, 118, 344), (176, 172, 202, 222), (333, 193, 366, 252)],
    30: [(209, 380, 246, 465), (613, 322, 654, 385), (238, 236, 284, 302),
         (68, 274, 113, 340), (153, 166, 183, 217), (308, 187, 340, 250)],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--images", type=Path, default=Path("data/WC-2014/raw/test"))
    args = parser.parse_args()
    start = perf_counter()
    extract = PRTReID(args.checkpoint)
    print(f"Loaded on {extract.device} in {perf_counter() - start:.2f}s")
    features = {}
    start = perf_counter()
    for frame, boxes in BOXES.items():
        image = cv2.imread(str(args.images / f"{frame}.jpg"))
        if image is None:
            parser.error(f"Missing evaluation image {frame}.jpg")
        scale = image.shape[1] / 1000
        crops = []
        for box in boxes:
            left, top, right, bottom = [round(value * scale) for value in box]
            crops.append(cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2RGB))
        features[frame] = extract(crops)
    elapsed = perf_counter() - start
    print(f"30 crops in {elapsed:.2f}s ({30 / elapsed:.1f} crops/s)")
    gallery = {
        player: [features[frame][index] for frame in (26, 27)]
        for index, player in enumerate(PLAYERS) if player in ENROLLED
    }
    scores = {
        frame: {
            index: {player: min(appearance_distance(query, ref) for ref in refs)
                    for player, refs in gallery.items()}
            for index, query in enumerate(features[frame])
        }
        for frame in (28, 29, 30)
    }

    def correct(accepted):
        return sum(player == PLAYERS[index] for index, player in accepted.items())

    tuning = []
    for threshold in np.arange(5, 151, 5) / 100:
        for margin in np.arange(2, 31, 2) / 100:
            accepted = assign_identities(scores[28], {}, threshold, margin)
            if len(accepted) == correct(accepted):
                tuning.append((len(accepted), -threshold, -margin))
    _, negative_threshold, negative_margin = max(tuning)
    threshold, margin = -negative_threshold, -negative_margin
    print(f"Tuned on image 28: max_distance={threshold:.2f}, margin={margin:.2f}")
    same, teammates, opponents = [], [], []
    for frame, rows in scores.items():
        accepted = assign_identities(rows, {}, threshold, margin)
        print(f"Image {frame}: {correct(accepted)} correct, {len(accepted) - correct(accepted)} wrong, "
              f"{sum(index not in accepted and player in ENROLLED for index, player in enumerate(PLAYERS))} "
              f"enrolled rejected, {sum(index not in accepted and player not in ENROLLED for index, player in enumerate(PLAYERS))} "
              f"unenrolled rejected")
        if frame == 28:
            continue
        for index, row in rows.items():
            truth = PLAYERS[index]
            for player, distance in row.items():
                if player == truth:
                    same.append(distance)
                elif player[:3] == truth[:3]:
                    teammates.append(distance)
                else:
                    opponents.append(distance)
    for label, distances in [("Same player", same), ("Different teammate", teammates), ("Opponent", opponents)]:
        print(f"{label}: {len(distances)} pairs, {min(distances):.3f}–{max(distances):.3f}")


if __name__ == "__main__":
    main()
