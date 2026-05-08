from __future__ import annotations

import os
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .models import EgoState, Lane3DParameters


COLORS = {
    "left_left": "#6f4cc3",
    "left_right": "#0b8f67",
    "right_left": "#d47a00",
    "right_right": "#1c6fb8",
}


def render_frame(
    ego_state: EgoState,
    truth_lanes: Dict[str, np.ndarray],
    reconstructed: List[Lane3DParameters],
    index: int,
) -> Image.Image:
    """渲染单帧鸟瞰图。"""

    fig, ax = plt.subplots(figsize=(7.0, 7.0), dpi=110)
    ax.set_facecolor("#f7f7f4")
    ax.axhspan(-1.75, 1.75, color="#eef2ee", alpha=0.75)
    ax.plot([0.0], [0.0], marker="s", markersize=10, color="#202020")

    for lane_id, points in truth_lanes.items():
        ax.plot(points[:, 1], points[:, 0], linestyle="--", linewidth=1.2, color=COLORS[lane_id], alpha=0.38)

    x = np.linspace(3.0, 85.0, 120)
    for lane in reconstructed:
        y = lane.coeffs[0] + lane.coeffs[1] * x + lane.coeffs[2] * x**2 + lane.coeffs[3] * x**3
        label = f"{lane.lane_id} q={lane.quality:.2f}"
        ax.plot(y, x, linewidth=2.2, color=COLORS.get(lane.lane_id, "#222222"), label=label)

    ax.set_xlim(-8.5, 8.5)
    ax.set_ylim(0.0, 90.0)
    ax.grid(True, color="#dddddd", linewidth=0.7)
    ax.set_xlabel("lateral y / m (left positive)")
    ax.set_ylabel("longitudinal x / m")
    ax.set_title(
        f"2D to 3D lane reconstruction  t={ego_state.timestamp:5.1f}s  vx={ego_state.vx:4.1f}m/s  frame={index}",
        fontsize=11,
    )
    ax.legend(loc="upper right", fontsize=7, framealpha=0.9)
    fig.tight_layout()
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    image = Image.fromarray(rgba[:, :, :3].copy(), mode="RGB")
    plt.close(fig)
    return image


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
