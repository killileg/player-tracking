import unittest

import cv2
import numpy as np

from src.camera_motion import background, estimate_motion


class CameraMotionTest(unittest.TestCase):
    def test_background_recovers_translation_and_zoom(self):
        rng = np.random.default_rng(23)
        image = np.zeros((320, 480, 3), dtype=np.uint8)
        for x, y in rng.integers([40, 95], [430, 260], size=(230, 2)):
            cv2.circle(image, (x, y), 3, (220, 230, 240), -1)
        matrix = np.array([[1.06, 0, 28], [0, 1.06, -13]])
        changed = cv2.warpAffine(image, matrix, (480, 320))
        cv2.rectangle(changed, (150, 125), (200, 200), (210, 0, 0), -1)
        result = estimate_motion(background(image, []), background(changed, [
            {"bbox_xywh": [175, 162, 50, 75]},
        ]))
        self.assertEqual(result["status"], "reliable")
        self.assertGreater(result["inliers"], 12)
        np.testing.assert_allclose(result["matrix"], matrix, atol=1)

    def test_blank_frames_are_uncertain_and_large_discontinuity_is_a_cut(self):
        black = np.zeros((240, 400, 3), dtype=np.uint8)
        old = background(black, [])
        self.assertEqual(estimate_motion(old, old)["status"], "uncertain")
        self.assertEqual(estimate_motion(old, background(255 - black, []))["status"], "cut")
