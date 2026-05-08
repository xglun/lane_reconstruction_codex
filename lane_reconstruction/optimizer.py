from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Iterable, List, Tuple

import numpy as np

from .camera import CameraModel
from .models import EgoState, LaneObservation


ADJACENT_PAIRS = (("left_left", "left_right"), ("left_right", "right_left"), ("right_left", "right_right"))


@dataclass
class ExtrinsicEstimate:
    """动态外参估计，表示车体坐标系与真实地平面的瞬时偏移。"""

    pitch: float = 0.0
    roll: float = 0.0
    score: float = 0.0


@dataclass
class OnlineExtrinsicOptimizer:
    """基于车道结构化特征的在线动态外参优化器。"""

    pitch_limit: float = np.deg2rad(1.2)
    roll_limit: float = np.deg2rad(0.8)
    grid_size: int = 3
    smooth_gain: float = 0.35
    estimate: ExtrinsicEstimate = field(default_factory=ExtrinsicEstimate)

    def optimize(
        self,
        observations: Iterable[LaneObservation],
        camera: CameraModel,
        fit_callback,
    ) -> tuple[CameraModel, ExtrinsicEstimate]:
        """在小范围网格中搜索 pitch/roll，使拟合误差和平行误差最小。"""

        obs_list = list(observations)
        if len(obs_list) < 2:
            return camera.with_offsets(self.estimate.pitch, self.estimate.roll), self.estimate

        pitch_center = self.estimate.pitch
        roll_center = self.estimate.roll
        pitch_span = max(self.pitch_limit * 0.35, np.deg2rad(0.18))
        roll_span = max(self.roll_limit * 0.35, np.deg2rad(0.12))
        pitch_values = np.linspace(
            np.clip(pitch_center - pitch_span, -self.pitch_limit, self.pitch_limit),
            np.clip(pitch_center + pitch_span, -self.pitch_limit, self.pitch_limit),
            self.grid_size,
        )
        roll_values = np.linspace(
            np.clip(roll_center - roll_span, -self.roll_limit, self.roll_limit),
            np.clip(roll_center + roll_span, -self.roll_limit, self.roll_limit),
            self.grid_size,
        )

        best_score = float("inf")
        best_pitch = pitch_center
        best_roll = roll_center
        for pitch in pitch_values:
            for roll in roll_values:
                candidate_camera = camera.with_offsets(float(pitch), float(roll))
                coeffs_by_id, fit_errors = self._fit_observations(obs_list, candidate_camera, fit_callback)
                if len(coeffs_by_id) < 2:
                    continue
                score = self._score(coeffs_by_id, fit_errors, pitch, roll)
                if score < best_score:
                    best_score = score
                    best_pitch = float(pitch)
                    best_roll = float(roll)

        self.estimate.pitch = (1.0 - self.smooth_gain) * self.estimate.pitch + self.smooth_gain * best_pitch
        self.estimate.roll = (1.0 - self.smooth_gain) * self.estimate.roll + self.smooth_gain * best_roll
        self.estimate.score = float(best_score if np.isfinite(best_score) else 0.0)
        return camera.with_offsets(self.estimate.pitch, self.estimate.roll), self.estimate

    def _fit_observations(self, observations: List[LaneObservation], camera: CameraModel, fit_callback) -> tuple[Dict[str, np.ndarray], List[float]]:
        coeffs_by_id: Dict[str, np.ndarray] = {}
        fit_errors: List[float] = []
        for obs in observations:
            points = camera.back_project_to_ground(obs.uv_points)
            if len(points) < 8:
                continue
            points = points[(points[:, 0] >= 3.0) & (points[:, 0] <= 85.0) & (np.abs(points[:, 1]) <= 12.0)]
            if len(points) < 8:
                continue
            coeffs, fit_error = fit_callback(points)
            coeffs_by_id[obs.lane_id] = coeffs
            fit_errors.append(fit_error)
        return coeffs_by_id, fit_errors

    def _score(self, coeffs_by_id: Dict[str, np.ndarray], fit_errors: List[float], pitch: float, roll: float) -> float:
        xs = np.array([10.0, 25.0, 45.0, 65.0])
        fit_score = float(np.mean(fit_errors)) if fit_errors else 10.0
        lane_coeffs = list(coeffs_by_id.values())
        shape = np.array([coeff[1:] for coeff in lane_coeffs])
        parallel_score = float(np.mean(np.var(shape, axis=0) * np.array([35.0, 3500.0, 120000.0])))

        width_errors = []
        for left_id, right_id in ADJACENT_PAIRS:
            if left_id not in coeffs_by_id or right_id not in coeffs_by_id:
                continue
            left = self._eval(coeffs_by_id[left_id], xs)
            right = self._eval(coeffs_by_id[right_id], xs)
            width_errors.append(np.mean((left - right - 3.5) ** 2))
        width_score = float(np.mean(width_errors)) if width_errors else 0.0
        prior_score = 0.25 * (pitch / self.pitch_limit) ** 2 + 0.15 * (roll / self.roll_limit) ** 2
        return fit_score + 0.35 * parallel_score + 0.3 * width_score + prior_score

    @staticmethod
    def _eval(coeffs: np.ndarray, x: np.ndarray) -> np.ndarray:
        return coeffs[0] + coeffs[1] * x + coeffs[2] * x**2 + coeffs[3] * x**3


@dataclass
class LaneHistoryFusion:
    """利用定位把历史静态车道点转换到当前车体系并参与拟合。"""

    max_frames: int = 12
    max_age_sec: float = 1.2
    history: Deque[Tuple[EgoState, Dict[str, np.ndarray]]] = field(default_factory=deque)

    def add_current_points(self, ego_state: EgoState, lane_points: Dict[str, np.ndarray]) -> None:
        world_points: Dict[str, np.ndarray] = {}
        for lane_id, points in lane_points.items():
            if len(points) == 0:
                continue
            world_points[lane_id] = self._body_to_world(points, ego_state)
        self.history.append((ego_state, world_points))
        while len(self.history) > self.max_frames:
            self.history.popleft()

    def fused_points(self, ego_state: EgoState, current_points: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        fused: Dict[str, List[np.ndarray]] = {lane_id: [points] for lane_id, points in current_points.items() if len(points) > 0}
        for old_state, lane_world in self.history:
            if ego_state.timestamp - old_state.timestamp > self.max_age_sec:
                continue
            for lane_id, points_world in lane_world.items():
                body = self._world_to_body(points_world, ego_state)
                body = body[(body[:, 0] >= 3.0) & (body[:, 0] <= 90.0) & (np.abs(body[:, 1]) <= 12.0)]
                if len(body) == 0:
                    continue
                fused.setdefault(lane_id, []).append(body)
        return {lane_id: np.vstack(chunks) for lane_id, chunks in fused.items()}

    @staticmethod
    def _body_to_world(points: np.ndarray, ego_state: EgoState) -> np.ndarray:
        cos_h = np.cos(ego_state.heading)
        sin_h = np.sin(ego_state.heading)
        x = ego_state.x + cos_h * points[:, 0] - sin_h * points[:, 1]
        y = ego_state.y + sin_h * points[:, 0] + cos_h * points[:, 1]
        return np.column_stack((x, y, points[:, 2]))

    @staticmethod
    def _world_to_body(points: np.ndarray, ego_state: EgoState) -> np.ndarray:
        cos_h = np.cos(ego_state.heading)
        sin_h = np.sin(ego_state.heading)
        dx = points[:, 0] - ego_state.x
        dy = points[:, 1] - ego_state.y
        x = cos_h * dx + sin_h * dy
        y = -sin_h * dx + cos_h * dy
        return np.column_stack((x, y, points[:, 2]))
