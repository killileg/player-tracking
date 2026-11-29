import json
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.prtreid_features import appearance_distance
from src.reidentify_players import assign_identities, compatible, correct


class ReidentificationTest(unittest.TestCase):
    def test_assigns_clear_match_and_preserves_manual_correction(self):
        scores = {0: {"BRA/1": 0.21, "BRA/2": 0.67}, 1: {"BRA/2": 0.13}}
        self.assertEqual(assign_identities(scores, {2: "BRA/2"}, 0.5, 0.1),
                         {0: "BRA/1", 2: "BRA/2"})

    def test_rejects_ambiguous_and_distant_matches(self):
        scores = {0: {"A": 0.20, "B": 0.23}, 1: {"C": 0.51}}
        self.assertEqual(assign_identities(scores, {}, 0.5, 0.1), {})

    def test_prevents_duplicate_identity_and_leaves_close_conflict_unknown(self):
        self.assertEqual(assign_identities({0: {"A": 0.2}, 1: {"A": 0.4}}, {}, 0.5, 0.1), {0: "A"})
        self.assertEqual(assign_identities({0: {"A": 0.2}, 1: {"A": 0.23}}, {}, 0.5, 0.1), {})

    def test_filters_by_team_and_uses_motion_only_within_a_known_shot(self):
        before = 10, "shot-a", {"track_id": 1, "pitch_xy_m": [10, 10]}
        player = {"team": "BRA", "track_id": 1, "pitch_xy_m": [30, 10]}
        self.assertFalse(compatible(player, "GER/1", 11, "shot-b", before, 25))
        self.assertFalse(compatible(player, "BRA/1", 11, "shot-a", before, 25))
        self.assertTrue(compatible(player, "BRA/1", 11, "shot-b", before, 25))
        self.assertTrue(compatible(player, "BRA/1", 11, "shot-a", before, None))

    def test_distance_uses_mutually_visible_embeddings(self):
        query = (np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([True, False]))
        reference = (np.array([[1.0, 0.0], [1.0, 0.0]]), np.array([True, True]))
        self.assertEqual(appearance_distance(query, reference), 0)
        self.assertTrue(np.isinf(appearance_distance(query, (reference[0], [False, True]))))

    def test_manual_reviews_preserve_names_and_allow_correction_or_rejection(self):
        game = {"teams": ["BRA", "GER"]}
        review = {"players": {}, "assignments": {}}
        with TemporaryDirectory() as directory:
            detections = Path(directory) / "detections.jsonl"
            detections.write_text("{}\n" + json.dumps({"frame": 29, "players": [{}, {}]}) + "\n")
            args = Namespace(command="confirm", frame=29, index=0, team="BRA", player="10", name="Manual")
            correct(game, detections, review, args)
            args.name = None
            correct(game, detections, review, args)
            self.assertEqual(review["players"]["BRA/10"]["name"], "Manual")
            args.index = 1
            with self.assertRaisesRegex(ValueError, "already confirmed"):
                correct(game, detections, review, args)
            args.index, args.player = 0, "11"
            correct(game, detections, review, args)
            self.assertEqual(review["assignments"]["29:0"], "BRA/11")
            args.command = "reject"
            correct(game, detections, review, args)
            self.assertIsNone(review["assignments"]["29:0"])
