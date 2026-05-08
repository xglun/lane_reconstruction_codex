from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class CubicKalmanFilter:
    """车道线三次曲线参数 Kalman 滤波器。"""

    coeffs: np.ndarray
    covariance: np.ndarray = field(default_factory=lambda: np.diag([0.16, 0.01, 0.00035, 0.000006]))

    def predict(self, process_noise: np.ndarray) -> None:
        """静态车道线采用常值模型，预测阶段只增加过程噪声。"""

        self.covariance = self.covariance + process_noise

    def update(self, measurement: np.ndarray, measurement_noise: np.ndarray) -> np.ndarray:
        """使用观测曲线参数更新滤波状态。"""

        innovation = measurement - self.coeffs
        innovation = np.clip(innovation, [-0.10, -0.010, -0.00022, -0.000006], [0.10, 0.010, 0.00022, 0.000006])
        s = self.covariance + measurement_noise
        gain = self.covariance @ np.linalg.inv(s)
        self.coeffs = self.coeffs + gain @ innovation
        identity = np.eye(4)
        self.covariance = (identity - gain) @ self.covariance @ (identity - gain).T + gain @ measurement_noise @ gain.T
        return self.coeffs
