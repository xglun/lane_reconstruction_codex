import unittest

import numpy as np

from lane_reconstruction import CameraModel


class CameraModelTest(unittest.TestCase):
    def test_project_and_back_project_ground_points(self) -> None:
        camera = CameraModel.front_camera()
        points = np.array(
            [
                [8.0, 1.75, 0.0],
                [25.0, -1.75, 0.0],
                [65.0, 5.25, 0.0],
            ],
            dtype=float,
        )

        uv = camera.project_body_points(points)
        reconstructed = camera.back_project_to_ground(uv)

        self.assertTrue(np.allclose(reconstructed, points, atol=1e-8))


if __name__ == "__main__":
    unittest.main()
