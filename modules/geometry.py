"""Perspective transform between the image and the road plane (in meters)."""
import cv2
import numpy as np

import config as cfg


class RoadPlane:
    def __init__(self, zone_pts):
        self.zone_poly = np.int32(zone_pts)
        self._zone_poly_f = self.zone_poly.astype(np.float32)

        # Target is in METERS (no "-1" here: that trick only makes sense for pixel units).
        target = np.float32([
            [0, 0],
            [cfg.ROAD_WIDTH_M, 0],
            [cfg.ROAD_WIDTH_M, cfg.ROAD_LENGTH_M],
            [0, cfg.ROAD_LENGTH_M],
        ])
        self.H = cv2.getPerspectiveTransform(np.float32(zone_pts), target)
        self.H_inv = np.linalg.inv(self.H)

    def to_world(self, x, y):
        """Image pixel -> (x, y) in meters on the road plane."""
        p = np.float32([[[x, y]]])
        wx, wy = cv2.perspectiveTransform(p, self.H)[0, 0]
        return float(wx), float(wy)

    def contains(self, point):
        """Is the image point inside the clicked road zone?"""
        return cv2.pointPolygonTest(
            self._zone_poly_f, (float(point[0]), float(point[1])), False
        ) >= 0

    def camera_axis_line(self, frame_w, frame_h):
        """Two image points of the camera axis (this is what CENTER means)."""
        if cfg.DISTANCE_METHOD == "homography":
            axis_world = np.float32(
                [[[cfg.CAMERA_X_M, 0]], [[cfg.CAMERA_X_M, cfg.ROAD_LENGTH_M]]]
            )
            axis_img = cv2.perspectiveTransform(axis_world, self.H_inv).reshape(-1, 2)
            return ((int(axis_img[0][0]), int(axis_img[0][1])),
                    (int(axis_img[1][0]), int(axis_img[1][1])))
        return (frame_w // 2, 0), (frame_w // 2, frame_h)
