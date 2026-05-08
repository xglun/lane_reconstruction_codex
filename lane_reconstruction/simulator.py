from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np

from .camera import CameraModel
from .models import EgoState, LaneObservation


LANE_IDS = ("left_left", "left_right", "right_left", "right_right")
LANE_OFFSETS = {
    "left_left": 5.25,
    "left_right": 1.75,
    "right_left": -1.75,
    "right_right": -5.25,
}


@dataclass
class SimulationFrame:
    ego_state: EgoState
    observations: List[LaneObservation]
    truth_lanes: Dict[str, np.ndarray]
    dynamic_extrinsic: Tuple[float, float]


class LaneScenarioSimulator:
    """构造包含直行、弯道和变道的 5 分钟输入数据。"""

    def __init__(self, camera: CameraModel, dt: float = 0.1, duration: float = 300.0, seed: int = 7) -> None:
        self.camera = camera
        self.dt = dt
        self.duration = duration
        self.rng = np.random.default_rng(seed)

    def generate(self) -> Iterable[SimulationFrame]:
        last_vx = None
        last_vy = None
        last_steering = None
        last_steer_rate = 0.0
        for index, timestamp in enumerate(np.arange(0.0, self.duration, self.dt)):
            x_global = self._ego_x(timestamp)
            vx = self._speed(timestamp)
            y_center = self._road_center(x_global)
            heading = np.arctan(self._road_slope(x_global))
            lateral = self._ego_lateral_offset(timestamp)
            lateral_rate = self._ego_lateral_rate(timestamp)
            ego_y = y_center + lateral
            vy = lateral_rate

            ax = 0.0 if last_vx is None else (vx - last_vx) / self.dt
            ay = 0.0 if last_vy is None else (vy - last_vy) / self.dt
            curvature = self._road_curvature(x_global)
            steering = float(np.arctan(2.8 * curvature))
            steer_rate = 0.0 if last_steering is None else (steering - last_steering) / self.dt
            steering_accel = 0.0 if index == 0 else (steer_rate - last_steer_rate) / self.dt
            last_vx = vx
            last_vy = vy
            last_steering = steering
            last_steer_rate = steer_rate

            ego = EgoState(
                timestamp=float(timestamp),
                x=float(x_global),
                y=float(ego_y),
                heading=float(heading),
                vx=float(vx),
                vy=float(vy),
                ax=float(ax),
                ay=float(ay),
                steering_angle=steering,
                steering_accel=float(steering_accel),
            )
            truth_lanes = self._truth_lanes_body(x_global, ego_y, heading)
            dynamic_extrinsic = self._dynamic_extrinsic(timestamp)
            observations = self._make_observations(timestamp, truth_lanes, dynamic_extrinsic)
            yield SimulationFrame(ego, observations, truth_lanes, dynamic_extrinsic)

    def _ego_x(self, timestamp: float) -> float:
        return 16.0 * timestamp + 8.0 * np.sin(timestamp / 42.0)

    def _speed(self, timestamp: float) -> float:
        return 16.0 + 0.19 * np.cos(timestamp / 42.0)

    def _road_center(self, x_global: np.ndarray | float) -> np.ndarray | float:
        return 2.4 * np.sin((np.asarray(x_global) - 1150.0) / 245.0) + 1.1 * np.sin(np.asarray(x_global) / 610.0)

    def _road_slope(self, x_global: float) -> float:
        return 2.4 / 245.0 * np.cos((x_global - 1150.0) / 245.0) + 1.1 / 610.0 * np.cos(x_global / 610.0)

    def _road_curvature(self, x_global: float) -> float:
        first = self._road_slope(x_global)
        second = -2.4 / (245.0**2) * np.sin((x_global - 1150.0) / 245.0) - 1.1 / (610.0**2) * np.sin(x_global / 610.0)
        return float(second / ((1.0 + first**2) ** 1.5))

    def _ego_lateral_offset(self, timestamp: float) -> float:
        # 0-100s 保持中间车道，100-130s 向左变道，210-240s 回到中间车道。
        return 3.5 * self._smooth_step(timestamp, 100.0, 130.0) - 3.5 * self._smooth_step(timestamp, 210.0, 240.0)

    def _ego_lateral_rate(self, timestamp: float) -> float:
        width = 30.0
        if 100.0 <= timestamp <= 130.0:
            s = (timestamp - 100.0) / width
            return 3.5 * 6.0 * s * (1.0 - s) / width
        if 210.0 <= timestamp <= 240.0:
            s = (timestamp - 210.0) / width
            return -3.5 * 6.0 * s * (1.0 - s) / width
        return 0.0

    @staticmethod
    def _smooth_step(value: float, start: float, end: float) -> float:
        if value <= start:
            return 0.0
        if value >= end:
            return 1.0
        s = (value - start) / (end - start)
        return s * s * (3.0 - 2.0 * s)

    def _truth_lanes_body(self, ego_x: float, ego_y: float, ego_heading: float) -> Dict[str, np.ndarray]:
        x_ahead = np.linspace(3.0, 88.0, 38)
        cos_h = np.cos(ego_heading)
        sin_h = np.sin(ego_heading)
        lanes = {}
        for lane_id, offset in LANE_OFFSETS.items():
            global_x = ego_x + cos_h * x_ahead
            global_y = self._road_center(global_x) + offset
            dx = global_x - ego_x
            dy = global_y - ego_y
            body_x = cos_h * dx + sin_h * dy
            body_y = -sin_h * dx + cos_h * dy
            lanes[lane_id] = np.column_stack((body_x, body_y, np.zeros_like(body_x)))
        return lanes

    def _dynamic_extrinsic(self, timestamp: float) -> Tuple[float, float]:
        """模拟车辆行驶中由颠簸和车身姿态导致的动态 pitch/roll 外参抖动。"""

        pitch = np.deg2rad(0.45 * np.sin(timestamp / 5.5) + 0.18 * np.sin(timestamp / 1.7))
        roll = np.deg2rad(0.28 * np.sin(timestamp / 7.0) + 0.12 * np.sin(timestamp / 2.3))
        return float(pitch), float(roll)

    def _make_observations(
        self,
        timestamp: float,
        truth_lanes: Dict[str, np.ndarray],
        dynamic_extrinsic: Tuple[float, float],
    ) -> List[LaneObservation]:
        observations: List[LaneObservation] = []
        camera = self.camera.with_offsets(dynamic_extrinsic[0], dynamic_extrinsic[1])
        for lane_id, points_body in truth_lanes.items():
            if self._is_dropped(timestamp, lane_id):
                continue
            uv = camera.project_body_points(points_body)
            valid = (
                np.isfinite(uv).all(axis=1)
                & (uv[:, 0] >= 0.0)
                & (uv[:, 0] < self.camera.image_width)
                & (uv[:, 1] >= 0.0)
                & (uv[:, 1] < self.camera.image_height)
            )
            uv = uv[valid]
            if len(uv) == 0:
                continue
            noise = self.rng.normal(0.0, self._pixel_noise(timestamp, lane_id), size=uv.shape)
            uv_noisy = uv + noise
            keep = self.rng.random(len(uv_noisy)) > 0.08
            observations.append(LaneObservation(lane_id=lane_id, uv_points=uv_noisy[keep]))
        return observations

    def _is_dropped(self, timestamp: float, lane_id: str) -> bool:
        # 外侧车道线偶尔不可见，模拟遮挡和检测抖动。
        if lane_id in ("left_left", "right_right") and int(timestamp * 10) % 37 == 0:
            return True
        return False

    def _pixel_noise(self, timestamp: float, lane_id: str) -> float:
        base = 0.75 if lane_id in ("left_right", "right_left") else 1.15
        curve_extra = 0.35 * abs(np.sin(timestamp / 24.0))
        return base + curve_extra


def fit_truth_coeffs(truth_lanes: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """把仿真真值点也拟合成三次曲线，便于评估误差。"""

    result: Dict[str, np.ndarray] = {}
    for lane_id, points in truth_lanes.items():
        x = points[:, 0]
        y = points[:, 1]
        high_to_low = np.polyfit(x, y, deg=3)
        c3, c2, c1, c0 = high_to_low
        result[lane_id] = np.array([c0, c1, c2, c3], dtype=float)
    return result
