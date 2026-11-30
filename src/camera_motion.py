"""Estimate image-to-image camera motion from background features."""

import math

import cv2
import numpy as np


def background(image, players):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.full(gray.shape, 255, np.uint8)
    height, width = gray.shape
    # Keep stationary broadcast graphics and the stands out of the fit.
    mask[:height // 4] = 0
    mask[height * 9 // 10:] = 0
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (27, 45, 35), (95, 255, 255))
    if cv2.countNonZero(grass) >= .20 * height * width:
        # Nearby non-green pixels include the painted lines that provide useful corners.
        grass = cv2.dilate(grass, np.ones((9, 9), np.uint8))
        mask &= grass
    # Broadcast score banners commonly cover the lower center of the picture.
    mask[height * 79 // 100:, width // 8:width * 7 // 8] = 0
    for player in players:
        x, y, w, h = player["bbox_xywh"]
        cv2.rectangle(mask, (round(x - .65 * w), round(y - .65 * h)),
                      (round(x + .65 * w), round(y + .65 * h)), 0, -1)
    return gray, mask


def estimate_motion(previous, current, initial_projection=None):
    old, old_mask = previous
    new, new_mask = current
    height, width = old.shape
    quality = {"status": "uncertain", "tracks": 0, "inliers": 0, "inlier_ratio": 0.0,
               "median_error_px": None, "matrix": None}
    small_old = cv2.resize(old, (48, 27), interpolation=cv2.INTER_AREA)
    small_new = cv2.resize(new, (48, 27), interpolation=cv2.INTER_AREA)
    change = float(cv2.absdiff(small_old, small_new).mean())
    quality["mean_image_change"] = change
    points = cv2.goodFeaturesToTrack(old, 450, .008, 8, mask=old_mask)
    if points is not None and len(points) >= 12:
        options = {"winSize": (31, 31), "maxLevel": 4}
        if initial_projection is None:
            seed = reverse_seed = None
        else:
            seed = cv2.perspectiveTransform(points, initial_projection)
            reverse_seed = points.copy()
            if not np.isfinite(seed).all():
                return quality
            options["maxLevel"] = 1
            options["flags"] = cv2.OPTFLOW_USE_INITIAL_FLOW
        forward, ok, _ = cv2.calcOpticalFlowPyrLK(old, new, points, seed, **options)
        backward, back_ok, _ = cv2.calcOpticalFlowPyrLK(new, old, forward, reverse_seed, **options)
        start, end = points[:, 0], forward[:, 0]
        finite = np.isfinite(end).all(axis=1)
        sx, sy = np.clip(np.rint(np.where(finite[:, None], end, 0)),
                         [0, 0], [width - 1, height - 1]).astype(int).T
        valid = (finite & ok[:, 0].astype(bool) & back_ok[:, 0].astype(bool) & (new_mask[sy, sx] != 0)
                 & (np.linalg.norm(points[:, 0] - backward[:, 0], axis=1) <= 1.5))
        start, end = start[valid], end[valid]
        quality["tracks"] = len(start)
        if len(start) >= 12:
            matrix, fit = cv2.estimateAffinePartial2D(start, end, method=cv2.RANSAC,
                                                      ransacReprojThreshold=3)
            if matrix is not None:
                inliers = fit.ravel().astype(bool)
                count = int(inliers.sum())
                ratio = count / len(start)
                if count:
                    residual = end[inliers] - cv2.transform(start[inliers][None], matrix)[0]
                    error = float(np.median(np.linalg.norm(residual, axis=1)))
                    quality.update(inliers=count, inlier_ratio=ratio, median_error_px=error)
                    spread = np.ptp(start[inliers], axis=0)
                    scale = math.hypot(*matrix[:, 0])
                    if (count >= 12 and ratio >= .55 and error <= 2 and
                            spread[0] >= .15 * width and spread[1] >= .10 * height and
                            .78 <= scale <= 1.28 and abs(matrix[1, 0]) <= .13 and
                            np.linalg.norm(matrix[:, 2]) <= .32 * width):
                        quality.update(status="reliable", matrix=matrix.tolist(),
                                       calibration_seeded=initial_projection is not None)
                        return quality
    if change >= 27 and (quality["inliers"] < 12 or quality["inlier_ratio"] < .35):
        quality["status"] = "cut"
    return quality
