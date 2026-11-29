import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from src.detect_players import detect_frames


class PlayerDetectionTest(unittest.TestCase):
    def test_projects_boxes_using_matching_frame_and_keeps_uncalibrated_detections(self):
        grid = {"x_edges_m": list(range(0, 106, 2)), "y_edges_m": list(range(0, 69, 2))}
        metadata = {"image_size_px": [64, 48], "grid": grid}
        box = {"x": 24.8, "y": 30.2, "width": 5, "height": 8, "class": "Player",
               "confidence": 0.9, "track_id": 4}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for index in (0, 1):
                self.assertTrue(cv2.imwrite(str(root / f"frame_{index:08d}.png"), np.zeros((48, 64, 3), np.uint8)))
            calibration = root / "calibration.jsonl"
            calibration.write_text("\n".join(map(json.dumps, [
                metadata,
                {"frame": 1, "image_to_pitch": None},
                {"frame": 0, "image_to_pitch": [[1, 0, 0], [0, 1, 20], [0, 0, 2]], "calibration_error_px": 1.5},
            ])))
            output = root / "players.jsonl"
            detect_frames(
                root, calibration, output,
                lambda image: {"predictions": [box, {**box, "class": "ball"}]},
                {"player"},
            )
            header, first, second = map(json.loads, output.read_text().splitlines())
            self.assertEqual(header, metadata)
            self.assertEqual([first["frame"], second["frame"]], [0, 1])
            self.assertEqual(first["calibration_error_px"], 1.5)
            self.assertIsNone(second["calibration_error_px"])
            player, = first["players"]
            self.assertEqual(player["bbox_xywh"], [24.8, 30.2, 5, 8])
            self.assertEqual(player["foot_px"], [24.8, 34.2])
            self.assertEqual(player["track_id"], 4)
            self.assertEqual(player["pitch_xy_m"], [12.4, 27.1])
            self.assertEqual(player["grid_cell"], {"column": 6, "row": 13})
            self.assertIsNone(second["players"][0]["pitch_xy_m"])
            self.assertIsNone(second["players"][0]["grid_cell"])
