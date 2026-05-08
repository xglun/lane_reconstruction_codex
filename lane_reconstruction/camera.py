from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class CameraModel:
    """针孔相机模型，支持地面点投影和地面反投影。"""

    intrinsic: np.ndarray
    position_body: np.ndarray
    pitch_down_rad: float
    image_width: int
    image_height: int
    yaw_rad: float = 0.0
    roll_rad: float = 0.0

    @staticmethod
    def front_camera() -> "CameraModel":
        """构造一组接近量产前视摄像头的内外参。"""

        intrinsic = np.array(
            [
                [950.0, 0.0, 640.0],
                [0.0, 950.0, 360.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        return CameraModel(
            intrinsic=intrinsic,
            position_body=np.array([1.4, 0.0, 1.45], dtype=float),
            pitch_down_rad=np.deg2rad(3.0),
            image_width=1280,
            image_height=720,
        )

    @property
    def camera_to_body_rotation(self) -> np.ndarray:
        """相机坐标到车体坐标的旋转矩阵。

        相机坐标采用 X 向右、Y 向下、Z 向前；车体坐标采用 x 前、y 左、z 上。
        """

        pitch = self.pitch_down_rad
        x_right = np.array([0.0, -1.0, 0.0])
        y_down = np.array([-np.sin(pitch), 0.0, -np.cos(pitch)])
        z_forward = np.array([np.cos(pitch), 0.0, -np.sin(pitch)])
        base = np.column_stack((x_right, y_down, z_forward))
        return self._body_rotation(self.roll_rad, 0.0, self.yaw_rad) @ base

    @property
    def body_to_camera_rotation(self) -> np.ndarray:
        return self.camera_to_body_rotation.T

    def with_offsets(self, pitch_offset: float = 0.0, roll_offset: float = 0.0, yaw_offset: float = 0.0) -> "CameraModel":
        """返回叠加动态外参偏移后的相机模型。"""

        return replace(
            self,
            pitch_down_rad=self.pitch_down_rad + pitch_offset,
            roll_rad=self.roll_rad + roll_offset,
            yaw_rad=self.yaw_rad + yaw_offset,
        )

    def project_body_points(self, points_body: np.ndarray) -> np.ndarray:
        """将车体系 3D 点投影为图像像素。"""

        rel = points_body - self.position_body
        points_camera = rel @ self.body_to_camera_rotation.T
        z = points_camera[:, 2]
        uv = np.full((len(points_body), 2), np.nan, dtype=float)
        valid = z > 1e-3
        uv_h = points_camera[valid] @ self.intrinsic.T
        uv[valid, 0] = uv_h[:, 0] / uv_h[:, 2]
        uv[valid, 1] = uv_h[:, 1] / uv_h[:, 2]
        return uv

    def back_project_to_ground(self, uv_points: np.ndarray) -> np.ndarray:
        """将 2D 像素点反投影到 z=0 地平面。"""

        if len(uv_points) == 0:
            return np.empty((0, 3), dtype=float)

        inv_k = np.linalg.inv(self.intrinsic)
        homog = np.column_stack((uv_points, np.ones(len(uv_points))))
        rays_camera = homog @ inv_k.T
        rays_body = rays_camera @ self.camera_to_body_rotation.T
        denom = rays_body[:, 2]
        valid = np.abs(denom) > 1e-6
        scale = np.full(len(uv_points), np.nan, dtype=float)
        scale[valid] = -self.position_body[2] / denom[valid]
        points = self.position_body + rays_body * scale[:, None]
        return points[np.isfinite(points).all(axis=1)]

    @staticmethod
    def _body_rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
        """车体系小角度旋转矩阵，顺序为 yaw-pitch-roll。"""

        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
        ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
        rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        return rz @ ry @ rx
