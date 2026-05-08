from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class EgoState:
    """自车状态，坐标系为 x 前、y 左、z 上。"""

    timestamp: float
    x: float
    y: float
    heading: float
    vx: float
    vy: float
    ax: float
    ay: float
    steering_angle: float
    steering_accel: float


@dataclass(frozen=True)
class LaneObservation:
    """上游 2D 车道线点。"""

    lane_id: str
    uv_points: np.ndarray


@dataclass(frozen=True)
class Lane3DParameters:
    """车体系下三次曲线 y = c0 + c1*x + c2*x^2 + c3*x^3。"""

    lane_id: str
    coeffs: np.ndarray
    quality: float
    x_range: Tuple[float, float]
    point_count: int

