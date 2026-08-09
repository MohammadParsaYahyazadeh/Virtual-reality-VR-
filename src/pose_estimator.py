import cv2
import numpy as np


class PoseEstimator:
    def __init__(self, image_width, image_height, marker_size):
        self.image_width = image_width
        self.image_height = image_height
        self.marker_size = marker_size

        focal_length = image_width
        self.camera_matrix = np.array(
            [
                [focal_length, 0, image_width / 2],
                [0, focal_length, image_height / 2],
                [0, 0, 1],
            ],
            dtype=np.float32,
        )

        self.dist_coeffs = np.zeros((5, 1), dtype=np.float32)

        half_size = marker_size / 2
        self.object_points = np.array(
            [
                [-half_size, half_size, 0],
                [half_size, half_size, 0],
                [half_size, -half_size, 0],
                [-half_size, -half_size, 0],
            ],
            dtype=np.float32,
        )

    def estimate(self, marker_corners):
        image_points = marker_corners.reshape(4, 2).astype(np.float32)

        success, rvec, tvec = cv2.solvePnP(
            self.object_points,
            image_points,
            self.camera_matrix,
            self.dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,  # مهم: پایدارتر از IPPE_SQUARE
        )

        if not success:
            return None, None

        return rvec, tvec
