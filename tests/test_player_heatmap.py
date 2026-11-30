import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from src.detect_players import locate_player
from src.player_heatmap import dwell, heatmap, preview


class PlayerHeatmapTest(unittest.TestCase):
    def test_camera_motion_changes_pixel_but_not_projected_position(self):
        grid = {"x_edges_m": [0, 105], "y_edges_m": [0, 68]}
        box = {"x": 30, "y": 32, "height": 16, "width": 8, "class": "player", "confidence": 0.9}
        before = locate_player(box, np.eye(3), grid)
        transform = np.array([[0.5, 0, -5], [0, 0.5, -5], [0, 0, 1]])
        after = locate_player({**box, "x": 70, "y": 82}, transform, grid)
        self.assertEqual(before["pitch_xy_m"], [30, 40])
        self.assertEqual(after["pitch_xy_m"], before["pitch_xy_m"])

    def test_dwell_clips_range_and_breaks_on_gap_cut_track_change_and_jump(self):
        sequence = [
            (0, 0, 1, [10, 20]), (1, 0, 1, [11, 20]), (3, 0, 1, [11, 20]),
            (4, 1, 1, [11, 20]), (5, 1, 2, [11, 20]), (6, 1, 2, [50, 20]),
            (7, 1, 2, [51, 20]),
        ]
        positions = [
            {"frame": frame, "timestamp_s": frame / 10, "shot": shot,
             "track_id": track, "pitch_xy_m": point}
            for frame, shot, track, point in sequence
        ]
        weighted = list(dwell(positions, 10, 0.05, 0.65))
        self.assertEqual([point for point, _ in weighted], [[10, 20], [50, 20]])
        self.assertAlmostEqual(sum(seconds for _, seconds in weighted), 0.1)

    def test_light_dwell_counts_adjacent_samples_and_skips_missing_samples(self):
        positions = [
            {"frame": frame, "timestamp_s": frame / 8, "shot": 0,
             "track_id": 1, "pitch_xy_m": [frame, 20]}
            for frame in (0, 2, 3, 6, 10)
        ]
        self.assertEqual(list(dwell(positions, 8, 0, 2, analysis_fps=4)), [
            ([0, 20], 0.25), ([2, 20], 0.125), ([3, 20], 0.375),
        ])

    def test_preview_filters_frames_and_uses_current_manual_assignments(self):
        with TemporaryDirectory() as directory:
            game = Path(directory)
            players = game / "players"
            players.mkdir()
            review_path = players / "review.json"
            review = {"players": {"BRA/17": {}}, "assignments": {"1:0": "BRA/17", "3:0": None},
                      "detections_sha256": "original"}
            review_path.write_text(json.dumps(review))
            (game / f"{game.name}.json").write_text(json.dumps({
                "video": {"fps": 10, "frame_count": 13, "width_px": 64, "height_px": 48},
            }))
            shots = game / "shots.json"
            shots.write_text("[[0, 6], [6, 8, 180], [9, 13]]")
            detection = {"identity": "BRA/17", "identity_status": "matched", "appearance_distance": 0.2,
                         "pitch_xy_m": [10, 20], "foot_px": [30, 30], "bbox_xywh": [30, 20, 10, 20],
                         "confidence": 0.9}
            records = [{"image_size_px": [64, 48], "reid": {
                "max_distance": 0.55, "margin": 0.02, "detections_sha256": "original",
            }}]
            for frame in range(13):
                if frame != 4:
                    pixels = np.full((48, 64, 3), frame if frame != 7 else 6, dtype=np.uint8)
                    self.assertTrue(cv2.imwrite(str(game / f"frame_{frame:08d}.png"), pixels))
                player = dict(detection)
                if frame == 1:
                    player["identity_status"] = "unknown"
                if frame == 10:
                    player["pitch_xy_m"] = [120, 10]
                record = {"frame": frame, "players": [player], "calibration_error_px": 2}
                if frame == 2:
                    record["calibration_error_px"] = 20
                if frame == 11:
                    record["replay"] = True
                if frame == 12:
                    records.append(record)
                records.append(record)
            (players / "matches.jsonl").write_text("\n".join(map(json.dumps, records)))

            output = game / "preview"
            preview(game, output, "BRA/17", shots, 0, None, 5)
            data = json.loads((output / "positions.json").read_text())
            self.assertEqual([p["frame"] for p in data["positions"]], [0, 1, 5, 6, 9])
            self.assertEqual(data["positions"][1]["identity_status"], "confirmed")
            self.assertEqual(data["positions"][1]["timestamp_s"], 0.1)
            self.assertEqual(data["positions"][3]["pitch_xy_m"], [95, 48])
            self.assertEqual(list(dwell(data["positions"], 10, 0, 1.3)), [([10, 20], 0.1)])
            capture = cv2.VideoCapture(str(output / "preview.mp4"))
            try:
                self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_COUNT), 13)
            finally:
                capture.release()
            heatmap(game, output, 0, 1.3)
            self.assertTrue((output / "heatmap.png").is_file())
            review_path.write_text(json.dumps({**review, "assignments": {"0:0": None}}))
            with self.assertRaisesRegex(ValueError, "fresh preview"):
                heatmap(game, output, 0, 1.3)
