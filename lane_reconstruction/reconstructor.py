from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List

import numpy as np

from .camera import CameraModel
from .filters import CubicKalmanFilter
from .models import EgoState, Lane3DParameters, LaneObservation
from .optimizer import LaneHistoryFusion, OnlineExtrinsicOptimizer


@dataclass
class LaneReconstructor:
    """实时车道线重建器。

    处理流程：在线动态外参估计 -> 2D 点地面反投影 -> 多帧静态融合
    -> 平行约束曲线拟合 -> Kalman 稳定。
    """

    min_x: float = 3.0
    max_x: float = 80.0
    min_points: int = 8
    smoothing_base: float = 0.28
    extrinsic_update_interval: int = 3
    _frame_index: int = 0
    _last_coeffs: Dict[str, np.ndarray] = field(default_factory=dict)
    _last_quality: Dict[str, float] = field(default_factory=dict)
    _filters: Dict[str, CubicKalmanFilter] = field(default_factory=dict)
    _filter_ego_states: Dict[str, EgoState] = field(default_factory=dict)
    _extrinsic_optimizer: OnlineExtrinsicOptimizer = field(default_factory=OnlineExtrinsicOptimizer)
    _history_fusion: LaneHistoryFusion = field(default_factory=LaneHistoryFusion)

    @property
    def dynamic_extrinsic(self) -> tuple[float, float]:
        """返回当前在线估计的 pitch/roll 外参偏移。"""

        estimate = self._extrinsic_optimizer.estimate
        return estimate.pitch, estimate.roll

    def process(
        self,
        observations: Iterable[LaneObservation],
        camera: CameraModel,
        ego_state: EgoState,
    ) -> List[Lane3DParameters]:
        obs_list = list(observations)
        self._frame_index += 1
        if self._frame_index % self.extrinsic_update_interval == 1:
            optimized_camera, _ = self._extrinsic_optimizer.optimize(obs_list, camera, self._fit_cubic)
        else:
            estimate = self._extrinsic_optimizer.estimate
            optimized_camera = camera.with_offsets(estimate.pitch, estimate.roll)
        current_points: Dict[str, np.ndarray] = {}

        for obs in obs_list:
            points = optimized_camera.back_project_to_ground(obs.uv_points)
            points = self._filter_points(points)
            if len(points) < self.min_points:
                continue
            current_points[obs.lane_id] = points

        fused_points = self._history_fusion.fused_points(ego_state, current_points)
        measured_lanes: Dict[str, tuple[np.ndarray, float, np.ndarray]] = {}
        for lane_id, points in fused_points.items():
            points = self._filter_points(points)
            if len(points) < self.min_points:
                continue
            coeffs, fit_error = self._fit_cubic(points)
            measured_lanes[lane_id] = (coeffs, fit_error, points)

        measured_lanes = self._apply_parallel_constraint(measured_lanes)
        lanes: List[Lane3DParameters] = []
        for lane_id, (coeffs, fit_error, points) in measured_lanes.items():
            quality = self._score_quality(points, fit_error)
            coeffs = self._kalman_update(lane_id, coeffs, quality, ego_state)
            x_range = (float(np.min(points[:, 0])), float(np.max(points[:, 0])))
            lanes.append(
                Lane3DParameters(
                    lane_id=lane_id,
                    coeffs=coeffs,
                    quality=quality,
                    x_range=x_range,
                    point_count=len(points),
                )
            )
        self._history_fusion.add_current_points(ego_state, current_points)
        return lanes

    def process_baseline(
        self,
        observations: Iterable[LaneObservation],
        camera: CameraModel,
    ) -> List[Lane3DParameters]:
        """仅用于对比可视化的优化前结果，不更新任何滤波状态。"""

        lanes: List[Lane3DParameters] = []
        for obs in observations:
            points = camera.back_project_to_ground(obs.uv_points)
            points = self._filter_points(points)
            if len(points) < self.min_points:
                continue
            coeffs, fit_error = self._fit_cubic(points)
            quality = self._score_quality(points, fit_error)
            lanes.append(
                Lane3DParameters(
                    lane_id=obs.lane_id,
                    coeffs=coeffs,
                    quality=quality,
                    x_range=(float(np.min(points[:, 0])), float(np.max(points[:, 0]))),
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
        """鲁棒拟合 y = c0 + c1*x + c2*x^2 + c3*x^3。

        远端像素点反投影到 BEV 后横向误差会被明显放大，所以这里使用
        距离衰减权重、Huber 权重和高阶正则，避免三次项被少量远端噪声拉成 S 型。
        """

        x = points[:, 0]
        y = points[:, 1]
        x_scale = 80.0
        xs = np.clip(x / x_scale, 0.0, 1.0)
        design = np.column_stack((np.ones_like(xs), xs, xs**2, xs**3))
        distance_sigma = np.clip(0.10 + 0.018 * x + 0.00045 * x**2, 0.12, 4.2)
        weights = 1.0 / (distance_sigma**2)

        # 正则项对应归一化多项式系数，主要压住 c2/c3 的无意义振荡。
        regularization = np.diag([0.0, 0.015, 0.45, 4.5])
        coeffs_norm = self._weighted_ridge(design, y, weights, regularization)
        for _ in range(2):
            residual = y - design @ coeffs_norm
            robust = np.minimum(1.0, 0.45 / np.maximum(np.abs(residual), 1e-6))
            coeffs_norm = self._weighted_ridge(design, y, weights * robust, regularization)

        pred = design @ coeffs_norm
        fit_error = float(np.sqrt(np.mean((pred - y) ** 2)))

        coeffs = np.array(
            [
                coeffs_norm[0],
                coeffs_norm[1] / x_scale,
                coeffs_norm[2] / (x_scale**2),
                coeffs_norm[3] / (x_scale**3),
            ],
            dtype=float,
        )
        return coeffs, fit_error

    @staticmethod
    def _weighted_ridge(
        design: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        regularization: np.ndarray,
    ) -> np.ndarray:
        weighted_design = design * weights[:, None]
        lhs = design.T @ weighted_design + regularization
        rhs = design.T @ (weights * y)
        return np.linalg.solve(lhs, rhs)

    def _score_quality(self, points: np.ndarray, fit_error: float) -> float:
        """根据点数、前视距离和拟合残差估计质量分。"""

        count_score = min(len(points) / 24.0, 1.0)
        range_score = min((np.max(points[:, 0]) - np.min(points[:, 0])) / 55.0, 1.0)
        error_score = float(np.exp(-fit_error / 0.28))
        return float(np.clip(0.15 + 0.45 * count_score + 0.25 * range_score + 0.15 * error_score, 0.0, 1.0))

    def _apply_parallel_constraint(
        self,
        measured_lanes: Dict[str, tuple[np.ndarray, float, np.ndarray]],
    ) -> Dict[str, tuple[np.ndarray, float, np.ndarray]]:
        """利用车道线通常平行的先验，统一高阶形状参数。"""

        if len(measured_lanes) < 2:
            return measured_lanes
        lane_items = list(measured_lanes.items())
        weights = np.array([max(len(points), 1) / max(fit_error, 0.03) for _, (_, fit_error, points) in lane_items])
        shapes = np.array([coeffs[1:] for _, (coeffs, _, _) in lane_items])
        common_shape = np.average(shapes, axis=0, weights=weights)

        constrained: Dict[str, tuple[np.ndarray, float, np.ndarray]] = {}
        for lane_id, (coeffs, fit_error, points) in measured_lanes.items():
            blend = 0.22 if len(measured_lanes) >= 3 else 0.12
            new_coeffs = coeffs.copy()
            new_coeffs[1:] = (1.0 - blend) * coeffs[1:] + blend * common_shape
            new_coeffs[0] = self._refit_c0(points, new_coeffs[1:])
            constrained[lane_id] = (new_coeffs, fit_error, points)
        return constrained

    @staticmethod
    def _refit_c0(points: np.ndarray, shape_coeffs: np.ndarray) -> float:
        x = points[:, 0]
        y = points[:, 1]
        residual = y - shape_coeffs[0] * x - shape_coeffs[1] * x**2 - shape_coeffs[2] * x**3
        return float(np.median(residual))

    def _kalman_update(
        self,
        lane_id: str,
        coeffs: np.ndarray,
        quality: float,
        ego_state: EgoState,
    ) -> np.ndarray:
        """用车道线参数 Kalman 滤波替代简单 IIR 平滑。"""

        process_scale = 1.0 + min(abs(ego_state.steering_accel) * 3.0, 1.2)
        process_noise = np.diag([0.0012, 0.000012, 0.00000010, 0.0000000012]) * process_scale
        measurement_scale = 1.0 / max(quality, 0.08)
        measurement_noise = np.diag([0.09, 0.006, 0.00018, 0.000006]) * measurement_scale
        lane_filter = self._filters.get(lane_id)
        if lane_filter is None:
            lane_filter = CubicKalmanFilter(coeffs=coeffs.copy())
            self._filters[lane_id] = lane_filter
            self._filter_ego_states[lane_id] = ego_state
            return coeffs

        previous_ego = self._filter_ego_states.get(lane_id)
        if previous_ego is not None:
            lane_filter.coeffs = self._motion_compensate_coeffs(lane_filter.coeffs, previous_ego, ego_state)
        lane_filter.predict(process_noise)
        filtered = lane_filter.update(coeffs, measurement_noise)
        self._last_coeffs[lane_id] = filtered
        self._last_quality[lane_id] = quality
        self._filter_ego_states[lane_id] = ego_state
        return filtered

    def _motion_compensate_coeffs(
        self,
        coeffs: np.ndarray,
        previous_ego: EgoState,
        current_ego: EgoState,
    ) -> np.ndarray:
        """把上一帧车体系下的静态车道线预测到当前车体系。

        车道线是世界静态元素；车辆变道时，曲线在车体系下的 c0/c1 会快速变化。
        若 Kalman 直接用常值模型预测，就会把车道线拖着随车走。
        """

        xs = np.linspace(self.min_x, self.max_x, 36)
        ys = coeffs[0] + coeffs[1] * xs + coeffs[2] * xs**2 + coeffs[3] * xs**3
        old_points = np.column_stack((xs, ys, np.zeros_like(xs)))
        world_points = self._body_to_world(old_points, previous_ego)
        current_points = self._world_to_body(world_points, current_ego)
        current_points = self._filter_points(current_points)
        if len(current_points) < self.min_points:
            return coeffs
        compensated, _ = self._fit_cubic(current_points)
        return compensated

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
