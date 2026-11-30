import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.identify_roster import identify
from src.jersey_evidence import classify, jersey_crop, number_hypotheses, torso_signature
from src.roster import initialize, load_roster, new_player


class RosterIdentificationTest(unittest.TestCase):
    def setUp(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "roster.json"
            initialize(path, ("BAR", "INT"))
            self.roster = load_roster(path)
        self.ids = {}
        for team in ("BAR", "INT"):
            for number in (2, 5):
                player = new_player(team, number, f"{team} {number}", "starter")
                player["review_status"] = "reviewed"
                self.roster["teams"][team]["players"].append(player)
                self.ids[team, number] = f'{team}/{player["player_id"]}'
        self.header = {"source_fps": 8, "reid": {"max_distance": .55, "margin": .05}}

    def input(self, count=7, tracks=None):
        rows, evidence = [], {}
        for frame in range(count):
            ids = tracks[frame] if tracks is not None else ["player_001"]
            players = []
            for index, ident in enumerate(ids):
                players.append({"identity": ident, "appearance_distance": .22,
                                "motion_distance_box_heights": .11,
                                "bbox_xywh": [100+100*index, 100, 25, 55]})
                key = f"{frame}:{index}"
                evidence[key] = {"kit": {"team": "INT", "role": "player", "confidence": .9},
                                 "jersey_hypotheses": [], "crop_sha256": key, "ocr_status": "read"}
            rows.append({"frame": frame, "players": players, "tracking_shot": 0,
                         "camera_motion": {"status": "reliable", "matrix": [[1, 0, 0], [0, 1, 0]]}})
        return rows, evidence

    @staticmethod
    def read(evidence, key, number, alternate=None):
        evidence[key]["jersey_hypotheses"] = [{"number": number, "score": .98, "partial": False}]
        if alternate is not None:
            evidence[key]["jersey_hypotheses"].append({"number": alternate, "score": .97, "partial": False})

    def test_backward_and_forward_from_two_distinct_readings(self):
        rows, cache = self.input()
        for key in ("3:0", "5:0"):
            self.read(cache, key, 2)
        result = identify(rows, self.header, cache, self.roster, {"assignments": {}})
        self.assertEqual(result["0:0"]["supporting_detections"], ["3:0"])
        self.assertEqual(result["6:0"]["supporting_detections"], ["5:0"])
        self.assertEqual(result["3:0"]["identity_source"], "directly_observed")
        self.assertEqual(result["0:0"]["roster_team"], "INT")
        self.assertEqual(result["0:0"]["roster_player_id"], self.ids["INT", 2].split("/")[1])
        self.assertEqual(result["0:0"]["anonymous_track_id"], "player_001")

    def test_duplicate_crops_and_partial_numbers_cannot_anchor(self):
        rows, cache = self.input()
        for key in ("3:0", "5:0"):
            self.read(cache, key, 2)
            cache[key]["crop_sha256"] = "duplicate"
        self.assertTrue(all(v["identity_source"] == "unresolved" for v in identify(
            rows, self.header, cache, self.roster, {"assignments": {}}).values()))
        cache["5:0"]["crop_sha256"] = "independent"
        self.read(cache, "5:0", 2, alternate=12)
        self.assertTrue(all(v["identity_source"] == "unresolved" for v in identify(
            rows, self.header, cache, self.roster, {"assignments": {}}).values()))

    def test_identical_source_images_are_not_independent_reads(self):
        rows, cache = self.input()
        for key in ("3:0", "5:0"):
            self.read(cache, key, 2)
            cache[key]["image_sha256"] = "same-original-image"
        result = identify(rows, self.header, cache, self.roster, {"assignments": {}})
        self.assertTrue(all(v["identity_source"] == "unresolved" for v in result.values()))

    def test_conflicting_manual_anchors_stay_explicit_and_do_not_spread(self):
        rows, cache = self.input()
        result = identify(rows, self.header, cache, self.roster, {"assignments": {
            "1:0": self.ids["INT", 2], "5:0": self.ids["INT", 5],
        }})
        self.assertEqual(result["1:0"]["jersey_number"], 2)
        self.assertEqual(result["5:0"]["jersey_number"], 5)
        self.assertEqual(result["3:0"]["identity_issue"], "conflicting_anchors")
        self.assertEqual(result["3:0"]["identity_source"], "unresolved")

    def test_conflicting_readings_require_review_and_manual_anchor_wins(self):
        rows, cache = self.input()
        self.read(cache, "0:0", 2)
        self.read(cache, "4:0", 5)
        result = identify(rows, self.header, cache, self.roster, {"assignments": {"4:0": self.ids["INT", 2]}})
        self.assertEqual(result["4:0"]["identity_source"], "manual")
        self.assertEqual(result["0:0"]["identity_issue"], "conflicting_jersey_readings")
        self.assertEqual(result["0:0"]["identity_source"], "unresolved")

    def test_crossing_cut_and_rejection_stop_propagation(self):
        rows, cache = self.input()
        rows[2]["players"][0].update(motion_uncertain=True)
        rows[5]["camera_motion"]["status"] = "cut"
        result = identify(rows, self.header, cache, self.roster, {"assignments": {
            "1:0": None, "4:0": self.ids["INT", 2],
        }})
        self.assertEqual(result["1:0"]["identity_source"], "unresolved")
        self.assertIsNone(result["1:0"]["manual_decision"])
        self.assertEqual(result["0:0"]["identity_source"], "unresolved")
        self.assertEqual(result["3:0"]["identity_source"], "propagated")
        self.assertEqual(result["5:0"]["identity_source"], "unresolved")

    def test_short_gap_requires_team_motion_and_strict_appearance(self):
        rows, cache = self.input(tracks=[["player_001"]]*3+[[]]+[["player_002"]]*3)
        review = {"assignments": {"5:0": self.ids["INT", 2]}}
        def same(keys):
            return {key: (np.array([[1., 0.]]), np.array([True])) for key in keys}
        result = identify(rows, self.header, cache, self.roster, review, same)
        self.assertNotIn("3:0", result)
        self.assertEqual(result["0:0"]["supporting_detections"], ["5:0"])
        self.assertEqual(identify(rows, self.header, cache, self.roster, review)["0:0"]["identity_source"], "unresolved")
        cache["2:0"]["kit"]["team"] = "BAR"
        self.assertEqual(identify(rows, self.header, cache, self.roster, review, same)["0:0"]["identity_source"], "unresolved")

    def test_competing_tracks_never_publish_the_same_player_in_a_frame(self):
        rows, cache = self.input(tracks=[["player_001", "player_002"]]*7)
        for key in ("2:1", "4:1"):
            self.read(cache, key, 2)
        result = identify(rows, self.header, cache, self.roster, {"assignments": {"4:0": self.ids["INT", 2]}})
        self.assertEqual(result["4:0"]["identity_source"], "manual")
        self.assertTrue(all(result[f"{frame}:1"]["roster_player_id"] is None for frame in range(7)))


class EvidenceTest(unittest.TestCase):
    def test_stripes_are_distinguishable_and_roles_remain_explicit(self):
        im = np.zeros((80,80,3), np.uint8)
        im[:, :40] = (240, 40, 30)
        im[:, 40:] = (25, 25, 230)
        box = [40,40,50,65]
        stripes = torso_signature(im, box)
        white = torso_signature(np.full_like(im, 240), box)
        referee = torso_signature(np.full_like(im, (255,195,30)), box)
        self.assertGreater(np.count_nonzero(stripes), 1)
        examples = {("player","BAR"):[stripes], ("player","INT"):[white],
                    ("referee",None):[referee], ("goalkeeper","INT"):[np.eye(15)[3]]}
        self.assertEqual(classify(stripes, examples)["team"], "BAR")
        self.assertEqual(classify(referee, examples)["role"], "referee")
        self.assertEqual(classify(np.eye(15)[3], examples)["role"], "goalkeeper")
        self.assertEqual(classify(None, examples)["role"], "unknown")

    def test_rejects_small_and_overlapping_number_crops(self):
        im = np.zeros((120,120,3), np.uint8)
        small = {"bbox_xywh": [50,50,10,20]}
        full = {"bbox_xywh": [50,50,30,65]}
        self.assertEqual(jersey_crop(im, [small], 0)[1], "small_or_clipped")
        self.assertEqual(jersey_crop(im, [full, copy.deepcopy(full)], 0)[1], "overlap")
        items = number_hypotheses([
            {"text":"1","confidence":.97,"rank":0,"box":[.02,.2,.11,.4]},
            {"text":"11","confidence":.94,"rank":1,"box":[.1,.2,.3,.4]},
        ])
        self.assertEqual([x["number"] for x in items], [1,11])
        self.assertTrue(items[0]["partial"])


if __name__ == "__main__":
    unittest.main()
