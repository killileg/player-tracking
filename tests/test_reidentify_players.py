import json
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from src.prtreid_features import appearance_distance
from src.reidentify_players import (
    assign_identities, compatible, correct, detection_records, observation, track_clip, track_frame,
)


class ClipTrackingTest(unittest.TestCase):
    def setUp(self):
        self.tracks = {}
        self.sample = self.offset = 0

    def step(self, frame, *detections, manual=None, **settings):
        record = {"frame": frame, "players": [
            {"bbox_xywh": [x, 40, 12, 40], "foot_px": [x, 60], "confidence": 0.9}
            for x, _ in detections
        ]}
        features = {index: (np.array([embedding]), np.array([True]))
                    for index, (_, embedding) in enumerate(detections)}
        settings.setdefault("confirm_hits", 1)
        track_frame(record, self.sample, self.offset, features, manual or {}, self.tracks, {},
                    24, 0.55, 0.05, **settings)
        self.sample += 1
        self.offset += len(detections)
        return [player["identity"] for player in record["players"]], record

    def test_motion_keeps_identities_when_similar_players_cross(self):
        same_kit = [1, 0]
        self.assertEqual(self.step(0, (20, same_kit), (80, same_kit))[0], ["player_001", "player_002"])
        self.assertEqual(self.step(6, (65, same_kit), (35, same_kit))[0], ["player_002", "player_001"])
        self.assertEqual(self.step(12, (51, same_kit), (49, same_kit))[0], [None, None])
        # At the overlap the mutual margin blocks both matches. Motion predicts the exit sides.
        self.assertEqual(self.step(18, (65, same_kit), (35, same_kit))[0], ["player_001", "player_002"])

    def test_appearance_distinguishes_crossing_tracks(self):
        left, right = [1, 0], [0, 1]
        self.step(0, (30, left), (60, right))
        self.assertEqual(self.step(6, (47, right), (43, left))[0], ["player_002", "player_001"])
        anchor = self.tracks["player_001"].references[0]
        self.step(12, (60, [0.98, 0.2]), (30, right))
        self.assertIs(self.tracks["player_001"].references[0], anchor)

    def test_previous_crop_bridges_two_adjacent_matches_without_teaching_gallery(self):
        motion = {"status": "reliable", "matrix": [[1, 0, 0], [0, 1, 0]]}
        self.step(0, (30, [1, 0]))
        self.step(6, (30, [1, .4]), motion=motion)
        for frame in (12, 18):
            ids, row = self.step(frame, (30, [1, .6]), motion=motion)
            self.assertEqual(ids, ["player_001"])
            self.assertEqual(row["players"][0]["association_reference"], "previous_frame")
            self.assertAlmostEqual(row["players"][0]["gallery_appearance_distance"], .6)
        self.assertEqual(len(self.tracks["player_001"].references), 1)
        self.assertEqual(self.step(24, (30, [1, .6]), motion=motion)[0], [None])

    def test_previous_crop_cannot_override_a_gap_or_large_motion(self):
        motion = {"status": "reliable", "matrix": [[1, 0, 0], [0, 1, 0]]}
        self.step(0, (30, [1, 0]))
        self.step(6, (30, [1, .4]), motion=motion)
        self.assertEqual(self.step(12, (48, [1, .6]), motion=motion)[0], [None])
        self.assertEqual(self.step(18, (30, [1, .6]), motion=motion)[0], [None])

    def test_duplicate_assignment_is_blocked_and_manual_rejection_wins(self):
        appearance = [1, 0]
        self.assertEqual(self.step(0, (30, appearance), (31, appearance))[0], ["player_001", None])
        ids, record = self.step(6, (30, appearance), (31, appearance),
                                manual={0: None, 1: "player_001"})
        self.assertEqual(ids, [None, "player_001"])
        self.assertEqual([p["identity_status"] for p in record["players"]], ["rejected", "confirmed"])

    def test_disappearance_leaves_a_gap_and_reconnects_with_strong_evidence(self):
        appearance = [1, 0]
        self.step(0, (30, appearance))
        self.assertEqual(self.step(6)[0], [])
        ids, record = self.step(12, (34, appearance))
        self.assertEqual(ids, ["player_001"])
        point = observation(record, 0, 24, 5, (100, 100))
        self.assertEqual((point["source_frame"], point["timestamp_s"]), (12, 0.5))
        self.assertNotIn("pitch_xy_m", point)

    def test_ambiguous_reentry_stays_unresolved(self):
        appearance = [1, 0]
        self.step(0, (30, appearance), (60, appearance))
        self.step(6)
        self.assertEqual(self.step(12, (45, appearance))[0], [None])

    def test_singleton_stays_tentative_and_consistent_track_is_backfilled(self):
        appearance = [1, 0]
        _, first = self.step(0, (30, appearance), (80, appearance), confirm_hits=3)
        self.assertTrue(all(p["identity_status"] == "tentative" for p in first["players"]))
        self.step(6, (31, appearance), confirm_hits=3)
        ids, _ = self.step(12, (32, appearance), confirm_hits=3)
        self.assertEqual(ids, ["player_001"])
        self.assertEqual([p["identity"] for p in first["players"]], ["player_001", None])

    def test_stationary_players_keep_ids_under_pan_and_zoom(self):
        appearance = [1, 0]
        self.step(0, (20, appearance), (65, appearance))
        motion = {"status": "reliable", "matrix": [[1.1, 0, 100], [0, 1.1, -4]]}
        ids, row = self.step(6, (122, appearance), (171.5, appearance), motion=motion)
        self.assertEqual(ids, ["player_001", "player_002"])
        self.assertTrue(all(p["camera_compensated"] for p in row["players"]))
        self.assertAlmostEqual(self.tracks["player_001"].velocity[0], 0)
        self.assertEqual(row["players"][0]["bbox_xywh"][0], 122)

    def test_failed_motion_is_flagged_and_cut_ends_track(self):
        appearance = [1, 0]
        self.step(0, (30, appearance))
        ids, row = self.step(6, (31, appearance), motion={"status": "uncertain"})
        self.assertEqual(ids, ["player_001"])
        self.assertTrue(row["players"][0]["motion_uncertain"])
        self.assertFalse(row["players"][0]["camera_compensated"])
        ids, _ = self.step(12, (31, appearance), motion={"status": "cut"})
        self.assertEqual(ids, ["player_003"])

    def test_cautious_recovery_after_more_than_one_second(self):
        appearance = [1, 0]
        self.step(0, (30, appearance))
        for frame in (6, 12, 18, 24):
            self.step(frame)
        ids, row = self.step(30, (33, appearance))
        self.assertEqual(ids, ["player_001"])
        self.assertTrue(row["players"][0]["recovered"])

    def test_reference_gallery_only_learns_from_clear_observations(self):
        appearance = [1, 0]
        self.step(0, (30, appearance))
        track = self.tracks["player_001"]
        for frame in range(6, 43, 6):
            self.step(frame, (30, appearance))
        self.assertEqual(len(track.references), 5)
        references = list(track.references)
        self.step(48, (30, appearance), motion={"status": "uncertain"})
        self.assertTrue(all(old is new for old, new in zip(references, track.references, strict=True)))

    def test_distinct_confidence_thresholds(self):
        appearance = [1, 0]
        self.step(0, (30, appearance))
        ids, row = self.step(6, (31, appearance), (80, appearance),
                             start_confidence=.95, continue_confidence=.8)
        self.assertEqual(ids, ["player_001", None])
        ids, row = self.step(12, (31, appearance), continue_confidence=.95)
        self.assertEqual(ids, [None])
        self.assertEqual(row["players"][0]["filter_reason"], "low_confidence")

    def test_reads_folder_json_and_legacy_jsonl(self):
        records = [{"frame": 0, "players": []}, {"frame": 6, "players": [{}]}]
        with TemporaryDirectory() as directory:
            folder = Path(directory) / "detections.json"
            legacy = folder.with_suffix(".jsonl")
            header = {"video_sha256": "digest"}
            folder.write_text(json.dumps({"metadata": header, "frames": records}))
            legacy.write_text("\n".join(json.dumps(row) for row in [header, *records]))
            for path in (folder, legacy):
                metadata = {}
                self.assertEqual(list(detection_records(path, metadata)), records)
                self.assertEqual(metadata, header)

    def test_exports_only_observed_positions_and_writes_review_video(self):
        class Extract:
            device = "test"

            def __call__(self, crops):
                return [(np.array([[1, 0]]), np.array([True])) for _ in crops]

        with TemporaryDirectory() as directory:
            game = Path(directory)
            players_dir = game / "players"
            players_dir.mkdir()
            detections = game / "detections.json"
            player = {"bbox_xywh": [30, 40, 12, 40], "foot_px": [30, 60], "confidence": 0.9}
            records = [{"frame": frame, "players": [dict(player)] if frame != 6 else []} for frame in (0, 6, 12)]
            detections.write_text(json.dumps({"frames": records}))
            texture = np.random.default_rng(12).integers(0, 256, (96, 96, 3), dtype=np.uint8)
            for record in records:
                cv2.imwrite(str(game / f"frame_{record['frame']:08d}.png"), texture)
            video = {"fps": 24, "width_px": 96, "height_px": 96, "frame_count": 18}
            args = Namespace(max_distance=0.55, margin=0.05, max_calibration_error_px=5, confirm_hits=1)
            review = {"assignments": {}, "detections_sha256": "test"}
            track_clip(game, detections, players_dir, review, Extract(), args, video, (records, {}, "test"))
            result = json.loads((players_dir / "trajectories.json").read_text())
            observations = result["players"]["player_001"]
            self.assertEqual([p["timestamp_s"] for p in observations], [0, 0.5])
            self.assertEqual([r["frame"] for r in detection_records(players_dir / "matches.jsonl")], [0, 6, 12])
            self.assertNotIn("identity", next(detection_records(detections))["players"][0])
            motion = json.loads((players_dir / "camera-motion.json").read_text())["frames"]
            self.assertEqual([row["timestamp_s"] for row in motion], [0, .25, .5])
            self.assertEqual([row["status"] for row in motion], ["initial", "reliable", "reliable"])
            capture = cv2.VideoCapture(str(players_dir / "review.mp4"))
            try:
                self.assertTrue(capture.read()[0])
                self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_COUNT), 18)
            finally:
                capture.release()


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
