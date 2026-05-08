import unittest

import numpy as np

from lane_reconstruction import CameraModel, LaneReconstructor
from lane_reconstruction.simulator import LaneScenarioSimulator, fit_truth_coeffs


class LaneReconstructorTest(unittest.TestCase):
    def test_reconstructs_cubic_lane_parameters(self) -> None:
        camera = CameraModel.front_camera()
        simulator = LaneScenarioSimulator(camera=camera, duration=0.1, seed=11)
        frame = next(iter(simulator.generate()))
        reconstructor = LaneReconstructor()

        lanes = reconstructor.process(frame.observations, camera, frame.ego_state)
        truth = fit_truth_coeffs(frame.truth_lanes)

        self.assertGreaterEqual(len(lanes), 2)
        for lane in lanes:
            self.assertEqual(lane.coeffs.shape, (4,))
            self.assertGreater(lane.quality, 0.0)
            self.assertLess(abs(lane.coeffs[0] - truth[lane.lane_id][0]), 0.25)


if __name__ == "__main__":
    unittest.main()
