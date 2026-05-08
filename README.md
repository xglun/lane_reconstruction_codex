# 车道线 2D 到 3D 重建

这是一个纯 Python、无 GPU 依赖的车道线重建示例工程。输入为前视摄像头检测到的最多四条 2D 车道线点，以及相机内外参和自车状态；输出为车体系下稳定的 3D 车道线三次曲线参数：

```text
y = c0 + c1*x + c2*x^2 + c3*x^3
```

车体系定义为 `x` 向前、`y` 向左、`z` 向上。

## 实现方法

核心流程参考“视觉 3D 车道线感知与地面重构”的思路：使用相机内外参把 2D 像素射线反投影到地平面，再通过动态外参、车道平行约束、定位多帧融合和 Kalman 滤波提升稳定性。参考文章强调车辆颠簸、上下坡会让车体系和真实地平面存在动态外参偏差，并可利用多帧重投影误差优化地面与车道线位置。

工程中采用的处理链路：

1. `OnlineExtrinsicOptimizer`：在小范围 pitch/roll 网格内搜索动态外参，目标函数由单条车道拟合残差、相邻车道宽度误差、车道平行误差和外参先验组成。为了实时性，每 3 帧更新一次，其余帧复用平滑后的估计。
2. `CameraModel.back_project_to_ground()`：像素点通过 `K^-1` 得到相机射线，叠加在线外参后转到车体系，再与 `z=0` 地面求交。
3. `LaneHistoryFusion`：把历史帧的车道点用定位和航向转换到世界坐标，再转换回当前车体系，利用车道线静态属性增强当前帧点云。
4. `LaneReconstructor._apply_parallel_constraint()`：对同一帧多条车道线统一 `c1/c2/c3` 形状参数，并重新估计 `c0`，利用车道线通常平行的先验降低远端抖动。
5. `CubicKalmanFilter`：对每条车道的 `[c0, c1, c2, c3]` 做 Kalman 滤波，观测噪声随质量分变化，过程噪声随方向盘角加速度增大。
6. `LaneScenarioSimulator`：生成 5 分钟、10Hz 的仿真数据，包含直行、弯道、向左变道、回到原车道，以及行驶中 pitch/roll 外参抖动。

参考链接：

- https://zhuanlan.zhihu.com/p/603533514
- https://blog.csdn.net/lovely_yoshino/article/details/129468730

## 代码结构

```text
lane_reconstruction/
  camera.py          相机投影和地面反投影
  filters.py         车道线三次曲线 Kalman 滤波
  models.py          输入输出数据结构
  optimizer.py       在线外参优化和定位多帧融合
  reconstructor.py   2D 到 3D 曲线重建与稳定
  simulator.py       5 分钟实车场景仿真
  visualization.py   鸟瞰可视化与 GIF 输出
run_demo.py          一键运行仿真、重建、评估和可视化
tests/               基础单元测试
```

## 运行

```bash
python3 -m pip install -r requirements.txt
python3 run_demo.py
```

运行后会生成：

```text
output/lane_reconstruction.gif
```

当前测试运行结果：

```text
仿真帧数: 3000
输入车道线观测数: 11836
输出 3D 车道线数: 11998
近端横向 c0 平均误差: 0.113 m
5-70m 曲线平均横向误差: 0.251 m
动态 pitch 外参平均误差: 0.136 deg
动态 roll 外参平均误差: 0.178 deg
端到端运行耗时: 22.94 s
```

## 测试

```bash
python3 -m unittest discover
```

测试覆盖相机投影/反投影闭环，以及重建器输出三次曲线和基本误差表现。

## 实车接入说明

实车接入时，替换 `LaneScenarioSimulator` 的输出即可。上游检测结果按 `LaneObservation(lane_id, uv_points)` 输入，`lane_id` 可使用：

```text
left_left, left_right, right_left, right_right
```

相机参数通过 `CameraModel` 配置。当前在线优化覆盖 pitch/roll 抖动；如果实车存在明显坡度、制动点头或悬架高度变化，建议接入 IMU/悬架高度/视觉里程计，把地面从固定 `z=0` 扩展为动态地面平面，并把 yaw 外参也纳入优化状态。
