from __future__ import annotations

import os
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .camera import CameraModel
from .models import EgoState, Lane3DParameters, LaneObservation


COLORS = {
    "left_left": "#7a5bbd",
    "left_right": "#178f69",
    "right_left": "#d28a1e",
    "right_right": "#2c6fb7",
}


def render_frame(
    camera: CameraModel,
    ego_state: EgoState,
    observations: List[LaneObservation],
    truth_lanes: Dict[str, np.ndarray],
    baseline: List[Lane3DParameters],
    reconstructed: List[Lane3DParameters],
    index: int,
) -> Image.Image:
    """渲染单帧图像点和 BEV 对比图。"""

    fig = plt.figure(figsize=(10.5, 9.2), dpi=105, facecolor="#f4f4ef")
    grid = fig.add_gridspec(2, 1, height_ratios=[0.9, 1.35], hspace=0.18)
    image_ax = fig.add_subplot(grid[0])
    bev_ax = fig.add_subplot(grid[1])

    _draw_image_points(image_ax, camera, observations)
    _draw_bev(bev_ax, truth_lanes, baseline, reconstructed)

    fig.suptitle(
        f"Lane reconstruction  t={ego_state.timestamp:5.1f}s  vx={ego_state.vx:4.1f}m/s  frame={index}",
        fontsize=11,
        color="#202020",
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.94, bottom=0.06)
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    image = Image.fromarray(rgba[:, :, :3].copy(), mode="RGB")
    plt.close(fig)
    return image


def _draw_image_points(ax, camera: CameraModel, observations: List[LaneObservation]) -> None:
    """绘制图像坐标系中的 2D 检测点。"""

    ax.set_facecolor("#202226")
    ax.set_xlim(0.0, camera.image_width)
    ax.set_ylim(camera.image_height, 0.0)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="#3b3f45", linewidth=0.6, alpha=0.75)
    ax.set_title("image view: detected 2D lane points", fontsize=10, color="#222222", pad=5)
    ax.set_xlabel("u / px")
    ax.set_ylabel("v / px")

    for obs in observations:
        if len(obs.uv_points) == 0:
            continue
        color = COLORS.get(obs.lane_id, "#f0f0f0")
        ax.scatter(
            obs.uv_points[:, 0],
            obs.uv_points[:, 1],
            s=12,
            color=color,
            alpha=0.9,
            edgecolors="#111111",
            linewidths=0.25,
        )


def _draw_bev(
    ax,
    truth_lanes: Dict[str, np.ndarray],
    baseline: List[Lane3DParameters],
    reconstructed: List[Lane3DParameters],
) -> None:
    """绘制 BEV 下优化前后车道线对比。"""

    ax.set_facecolor("#fbfaf6")
    ax.axhspan(-1.75, 1.75, color="#e9efea", alpha=0.72)
    ax.plot([0.0], [0.0], marker="s", markersize=9, color="#222222", label="ego")

    for lane_id, points in truth_lanes.items():
        ax.plot(
            points[:, 1],
            points[:, 0],
            linestyle="--",
            linewidth=1.0,
            color=COLORS[lane_id],
            alpha=0.30,
        )

    _plot_lanes(ax, baseline, linestyle=":", linewidth=1.8, alpha=0.48, label_suffix="before")
    _plot_lanes(ax, reconstructed, linestyle="-", linewidth=2.5, alpha=0.96, label_suffix="after")

    ax.set_xlim(-8.5, 8.5)
    ax.set_ylim(0.0, 90.0)
    ax.grid(True, color="#dad7ce", linewidth=0.7)
    ax.set_xlabel("lateral y / m (left positive)")
    ax.set_ylabel("longitudinal x / m")
    ax.set_title("BEV: before optimization vs after optimization", fontsize=10, pad=5)
    ax.legend(loc="upper right", fontsize=7, framealpha=0.92, ncol=2)


def _plot_lanes(
    ax,
    lanes: List[Lane3DParameters],
    linestyle: str,
    linewidth: float,
    alpha: float,
    label_suffix: str,
) -> None:
    for lane in lanes:
        x_end = min(82.0, max(12.0, lane.x_range[1]))
        x = np.linspace(max(3.0, lane.x_range[0]), x_end, 120)
        y = _eval_curve(lane.coeffs, x)
        label = f"{lane.lane_id} {label_suffix}"
        ax.plot(
            y,
            x,
            linestyle=linestyle,
            linewidth=linewidth,
            color=COLORS.get(lane.lane_id, "#222222"),
            alpha=alpha,
            label=label,
        )


def _eval_curve(coeffs: np.ndarray, x: np.ndarray) -> np.ndarray:
    return coeffs[0] + coeffs[1] * x + coeffs[2] * x**2 + coeffs[3] * x**3


def save_gif(frames: List[Image.Image], output_path: str, duration_ms: int = 90) -> None:
    """保存 GIF 动图。"""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
