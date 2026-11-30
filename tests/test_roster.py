import json
from argparse import Namespace
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from src.json_io import write_json
from src.lineup_import import Text, draft_roster
from src.reidentify_players import correct, draw_review, reviewed_roster_labels
from src.roster import initialize, load_roster, merge_draft, new_player, review_player, validate
from src.video_to_frames import extract_frames


def lineup():
    return [
        Text("SUBSTITUTES", .09, .12, .13, .03),
        Text("13", .05, .18, .026, .035),
        Text("IÑAKI PEÑA GK", .089, .18, .13, .035),
        Text("6 GAVI", .055, .24, .08, .035),
        Text("HEAD COACH", .09, .84, .13, .03),
        Text("HANSI FLICK", .09, .90, .13, .03),
        Text("FC BARCELONA", .55, .045, .18, .035),
        Text("8", .50, .53, .014, .03),
        Text("21", .77, .53, .025, .03),
        Text("F.DE JONG", .735, .62, .095, .03),
        Text("C", .81, .59, .018, .03),
        Text("PEDRI", .48, .62, .054, .03),
    ]


class RosterTest(unittest.TestCase):
    def test_pairs_spatially_and_preserves_labels_without_inferring_names(self):
        draft = draft_roster(lineup(), "BAR", Path("lineup.png"), "Barcelona")
        players = draft["teams"]["BAR"]["players"]
        self.assertEqual([(p["jersey_number"], p["display_name"], p["lineup_status"]) for p in players],
                         [(13, "IÑAKI PEÑA", "substitute"), (6, "GAVI", "substitute"),
                          (8, "PEDRI", "starter"), (21, "F.DE JONG", "starter")])
        self.assertTrue(all(p["first_name"] is None and p["last_name"] is None and p["nickname"] is None
                            for p in players))
        self.assertEqual(draft["unresolved"], [])

    def test_retains_unpaired_numbers_ambiguous_names_and_duplicate_numbers(self):
        tokens = lineup() + [Text("8 EXTRA", .055, .30, .1, .03),
                             Text("OTHER", .758, .63, .05, .03),
                             Text("23", .90, .71, .02, .03)]
        draft = draft_roster(tokens, "BAR", Path("lineup.png"))
        self.assertEqual([p["jersey_number"] for p in draft["teams"]["BAR"]["players"]], [13, 6])
        reasons = [issue["reason"] for issue in draft["unresolved"]]
        self.assertIn("Duplicate jersey number 8", reasons)
        self.assertIn("Missing or ambiguous name", reasons)
        self.assertIn("Missing or ambiguous number", reasons)

    def test_initialize_and_merge_preserve_opposition_and_manual_edits(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "roster.json"
            initialize(path, ["BAR", "INT"])
            bar = draft_roster(lineup(), "BAR", Path("bar.png"))
            self.assertEqual(merge_draft(path, bar), 4)
            roster = load_roster(path)
            player = roster["teams"]["BAR"]["players"][0]
            review_player(path, "BAR", player["player_id"], {"first_name": "Iñaki", "last_name": "Peña"})
            player = load_roster(path)["teams"]["BAR"]["players"][0]
            self.assertEqual((player["first_name"], player["last_name"]), ("Iñaki", "Peña"))
            original = path.read_bytes()
            initialize(path, ["BAR", "INT"])
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(merge_draft(path, bar), 0)
            inter = draft_roster(lineup(), "INT", Path("inter.png"))
            self.assertEqual(merge_draft(path, inter), 4)
            after = load_roster(path)
            self.assertEqual(after["teams"]["BAR"]["players"][0], player)
            same_number = after["teams"]["INT"]["players"][0]
            self.assertEqual(same_number["jersey_number"], player["jersey_number"])
            self.assertNotEqual(same_number["player_id"], player["player_id"])
            original = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "duplicate jersey"):
                review_player(path, "BAR", player["player_id"], {"jersey_number": 6})
            self.assertEqual(path.read_bytes(), original)
            bar["teams"]["BAR"]["players"].append(new_player("BAR", 13, "DUPLICATE", "unknown"))
            with self.assertRaisesRegex(ValueError, "duplicate jersey"):
                merge_draft(path, bar)
            self.assertEqual(path.read_bytes(), original)

    def test_first_frame_initializes_or_keeps_the_preimported_roster(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "clip.mp4"
            out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 8, (64, 48))
            self.assertTrue(out.isOpened())
            out.write(np.zeros((48, 64, 3), dtype=np.uint8))
            out.release()
            _, fresh = extract_frames(video, root / "fresh", "BAR", "INT", date(2026, 11, 30))
            self.assertEqual(set(load_roster(fresh / "roster.json")["teams"]), {"BAR", "INT"})
            pre = root / "pre" / fresh.name / "roster.json"
            initialize(pre, ["BAR", "INT"])
            merge_draft(pre, draft_roster(lineup(), "BAR", Path("bar.png")))
            previous = pre.read_bytes()
            extract_frames(video, root / "pre", "BAR", "INT", date(2026, 11, 30))
            self.assertEqual(pre.read_bytes(), previous)
            with self.assertRaises(FileExistsError):
                extract_frames(video, root / "pre", "BAR", "INT", date(2026, 11, 30))

    def test_validated_manual_link_and_unicode_review_label(self):
        with TemporaryDirectory() as directory:
            game = Path(directory)
            path = game / "roster.json"
            initialize(path, ["BAR", "INT"])
            roster = load_roster(path)
            player = new_player("BAR", 25, "SZCZĘSNY", "starter")
            player.update(first_name="Wojciech", last_name="Szczęsny", review_status="reviewed")
            roster["teams"]["BAR"]["players"].append(player)
            write_json(path, validate(roster))
            detections = game / "detections.json"
            write_json(detections, {"frames": [{"frame": 0, "players": [{}]}]})
            review = {"players": {}, "assignments": {}}
            args = Namespace(command="confirm", frame=0, index=0, team="BAR",
                             player="missing", name=None, roster=True)
            with self.assertRaisesRegex(ValueError, "Unknown roster player"):
                correct({"teams": ["BAR", "INT"]}, detections, review, args, roster=roster)
            self.assertEqual(review["assignments"], {})
            args.player = player["player_id"]
            identity = correct({"teams": ["BAR", "INT"]}, detections, review, args, roster=roster)
            labels = reviewed_roster_labels(game, review)
            self.assertEqual(labels[identity]["roster_name"], "Wojciech Szczęsny")
            image = np.zeros((80, 320, 3), np.uint8)
            draw_review(image, {"frame": 0, "players": [{
                "identity": identity, "bbox_xywh": [100, 50, 20, 20], "foot_px": [100, 60],
                "identity_status": "confirmed", **labels[identity],
            }]}, {})
            self.assertTrue(image.any())
