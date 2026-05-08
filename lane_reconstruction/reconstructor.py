from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List

import numpy as np

from .camera import CameraModel
from .models import EgoState, Lane3DParameters, LaneObservation


@dataclass
class LaneReconstructor:
    """实时车道线重建器。

    处理流程：2D 像素点地面反投影 -> 车体系三次曲线拟合 -> 系数时序稳定。
    """

    min_x: float = 3.0
    max_x: float = 85.0
    min_points: int = 8
    smoothing_base: float = 0.28
    _last_coeffs: Dict[str, np.ndarray] = field(default_factory=dict)
    _last_quality: Dict[str, float] = field(default_factory=dict)

    def process(
        self,
        observations: Iterable[LaneObservation],
        camera: CameraModel,
        ego_state: EgoState,
    ) -> List[Lane3DParameters]:
        lanes: List[Lane3DParameters] = []
        for obs in observations:
            points = camera.back_project_to_ground(obs.uv_points)
            points = self._filter_points(points)
            if len(points) < self.min_points:
                continue

            coeffs, fit_error = self._fit_cubic(points)
            quality = self._score_quality(points, fit_error)
            coeffs = self._stabilize(obs.lane_id, coeffs, quality, ego_state)
            x_range = (float(np.min(points[:, 0])), float(np.max(points[:, 0])))
            lanes.append(
                Lane3DParameters(
                    lane_id=obs.lane_id,
                    coeffs=coeffs,
                    quality=quality,
                    x_range=x_range,
                    point_count=len(points),
                )
            )
        return lanes

    def _filter_points(self, points: np.ndarray) -> np.ndarray:
        """保留车前有效地面点，并去掉明显离群点。"""

        if len(points) == 0:
            return points
        valid = (
            (points[:, 0] >= self.min_x)
            & (points[:, 0] <= self.max_x)
            & (np.abs(points[:, 1]) <= 10.0)
        )
        return points[valid]

    def _fit_cubic(self, points: np.ndarray) -> tuple[np.ndarray, float]:
        """拟合 y = c0 + c1*x + c2*x^2 + c3*x^3。"""

        x = points[:, 0]
        y = points[:, 1]
        x_scale = max(float(np.max(x)), 1.0)
        xs = x / x_scale
        weights = 1.0 / np.clip(0.25 + 0.015 * x, 0.25, 1.8)
        high_to_low = np.polyfit(xs, y, deg=3, w=weights)
        pred = np.polyval(high_to_low, xs)
        fit_error = float(np.sqrt(np.mean((pred - y) ** 2)))

        c3, c2, c1, c0 = high_to_low
        coeffs = np.array(
            [c0, c1 / x_scale, c2 / (x_scale**2), c3 / (x_scale**3)],
            dtype=float,
        )
        return coeffs, fit_error

    def _score_quality(self, points: np.ndarray, fit_error: float) -> float:
        """根据点数、前视距离和拟合残差估计质量分。"""

        count_score = min(len(points) / 24.0, 1.0)
        range_score = min((np.max(points[:, 0]) - np.min(points[:, 0])) / 55.0, 1.0)
        error_score = float(np.exp(-fit_error / 0.28))
        return float(np.clip(0.15 + 0.45 * count_score + 0.25 * range_score + 0.15 * error_score, 0.0, 1.0))

    def _stabilize(
        self,
        lane_id: str,
        coeffs: np.ndarray,
        quality: float,
        ego_state: EgoState,
    ) -> np.ndarray:
        """对曲线系数做一阶 IIR 稳定，低质量或大转向加速度时更保守。"""

        previous = self._last_coeffs.get(lane_id)
        if previous is None:
            self._last_coeffs[lane_id] = coeffs
            self._last_quality[lane_id] = quality
            return coeffs

        dynamic_penalty = min(abs(ego_state.steering_accel) * 0.8, 0.18)
        quality_gain = 0.16 + 0.34 * quality
        speed_gain = min(max(ego_state.vx - 3.0, 0.0) / 35.0, 1.0) * 0.08
        alpha = float(np.clip(self.smoothing_base + quality_gain + speed_gain - dynamic_penalty, 0.18, 0.72))

        max_delta = np.array([0.35, 0.035, 0.0025, 0.00008])
        delta = np.clip(coeffs - previous, -max_delta, max_delta)
        stabilized = previous + alpha * delta
        self._last_coeffs[lane_id] = stabilized
        self._last_quality[lane_id] = quality
        return stabilized

