from __future__ import annotations

import os
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from lane_reconstruction import CameraModel, Lane3DParameters, LaneReconstructor
from lane_reconstruction.simulator import LaneScenarioSimulator, fit_truth_coeffs
from lane_reconstruction.visualization import render_frame, save_gif


@dataclass
class DemoMetrics:
    frames: int
    observations: int
    reconstructed_lanes: int
    mean_c0_error: float
    mean_eval_error: float
    pitch_mae_deg: float
    roll_mae_deg: float
    elapsed_sec: float


def evaluate_lanes(reconstructed: List[Lane3DParameters], truth_coeffs: Dict[str, np.ndarray]) -> tuple[List[float], List[float]]:
    c0_errors: List[float] = []
    eval_errors: List[float] = []
    xs = np.linspace(5.0, 70.0, 40)
    for lane in reconstructed:
        truth = truth_coeffs.get(lane.lane_id)
        if truth is None:
            continue
        pred_y = lane.coeffs[0] + lane.coeffs[1] * xs + lane.coeffs[2] * xs**2 + lane.coeffs[3] * xs**3
        truth_y = truth[0] + truth[1] * xs + truth[2] * xs**2 + truth[3] * xs**3
        c0_errors.append(abs(float(lane.coeffs[0] - truth[0])))
        eval_errors.append(float(np.mean(np.abs(pred_y - truth_y))))
    return c0_errors, eval_errors


def run() -> DemoMetrics:
    start_time = time.perf_counter()
    camera = CameraModel.front_camera()
    simulator = LaneScenarioSimulator(camera=camera)
    reconstructor = LaneReconstructor()

    gif_frames = []
    c0_errors: List[float] = []
    eval_errors: List[float] = []
    total_observations = 0
    total_reconstructed = 0
    frame_count = 0
    pitch_errors: List[float] = []
    roll_errors: List[float] = []

    for frame_count, frame in enumerate(simulator.generate(), start=1):
        baseline = reconstructor.process_baseline(frame.observations, camera)
        reconstructed = reconstructor.process(frame.observations, camera, frame.ego_state)
        est_pitch, est_roll = reconstructor.dynamic_extrinsic
        pitch_errors.append(abs(est_pitch - frame.dynamic_extrinsic[0]))
        roll_errors.append(abs(est_roll - frame.dynamic_extrinsic[1]))
        truth_coeffs = fit_truth_coeffs(frame.truth_lanes)
        frame_c0, frame_eval = evaluate_lanes(reconstructed, truth_coeffs)
        c0_errors.extend(frame_c0)
        eval_errors.extend(frame_eval)
        total_observations += len(frame.observations)
        total_reconstructed += len(reconstructed)

        if frame_count % 20 == 0:
            gif_frames.append(
                render_frame(
                    camera,
                    frame.ego_state,
                    frame.observations,
                    frame.truth_lanes,
                    baseline,
                    reconstructed,
                    frame_count,
                )
            )

    output_path = "output/lane_reconstruction.gif"
    save_gif(gif_frames, output_path)
    metrics = DemoMetrics(
        frames=frame_count,
        observations=total_observations,
        reconstructed_lanes=total_reconstructed,
        mean_c0_error=float(np.mean(c0_errors)),
        mean_eval_error=float(np.mean(eval_errors)),
        pitch_mae_deg=float(np.rad2deg(np.mean(pitch_errors))),
        roll_mae_deg=float(np.rad2deg(np.mean(roll_errors))),
        elapsed_sec=float(time.perf_counter() - start_time),
    )
    print(f"生成 GIF: {output_path}")
    print(f"仿真帧数: {metrics.frames}")
    print(f"输入车道线观测数: {metrics.observations}")
    print(f"输出 3D 车道线数: {metrics.reconstructed_lanes}")
    print(f"近端横向 c0 平均误差: {metrics.mean_c0_error:.3f} m")
    print(f"5-70m 曲线平均横向误差: {metrics.mean_eval_error:.3f} m")
    print(f"动态 pitch 外参平均误差: {metrics.pitch_mae_deg:.3f} deg")
    print(f"动态 roll 外参平均误差: {metrics.roll_mae_deg:.3f} deg")
    print(f"端到端运行耗时: {metrics.elapsed_sec:.2f} s")
    return metrics


if __name__ == "__main__":
    run()
