import unittest

import numpy as np

from src.calibration import frame_calibration, grid_edges


class CalibrationTest(unittest.TestCase):
    def test_grid_ends_at_pitch_boundary(self):
        self.assertEqual(grid_edges(5, 2), [0, 2, 4, 5])
        self.assertEqual(grid_edges(2, 0.5), [0, 0.5, 1, 1.5, 2])

    def test_maps_pitch_center_and_round_trips(self):
        projection = np.array([[8, 0, 0, 320], [0, 6, 0, 240], [0.01, 0, 0, 1]])
        record = frame_calibration(3, projection)
        center = np.array([52.5, 34, 1])
        pixel = np.asarray(record["pitch_to_image"]) @ center
        np.testing.assert_allclose(pixel, [320, 240, 1])
        np.testing.assert_allclose(np.asarray(record["image_to_pitch"]) @ pixel, center)
        self.assertEqual(record["frame"], 3)

    def test_unsolved_frames_preserve_index(self):
        for projection in (None, np.zeros((3, 4)), np.full((3, 4), np.nan)):
            self.assertEqual(
                frame_calibration(4, projection),
                {"frame": 4, "pitch_to_image": None, "image_to_pitch": None},
            )
