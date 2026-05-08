# 车道线 2D 到 3D 重建

这是一个纯 Python、无 GPU 依赖的车道线重建示例工程。输入为前视摄像头检测到的最多四条 2D 车道线点，以及相机内外参和自车状态；输出为车体系下稳定的 3D 车道线三次曲线参数：

```text
y = c0 + c1*x + c2*x^2 + c3*x^3
```

车体系定义为 `x` 向前、`y` 向左、`z` 向上。

## 实现方法

核心流程参考“视觉 3D 车道线感知与地面重构”的思路：使用相机内外参把 2D 像素射线反投影到地平面，再在车体系中拟合三次曲线，并结合自车速度、方向盘角加速度和观测质量做一阶时序稳定。

工程中采用的处理链路：

1. `CameraModel.back_project_to_ground()`：像素点通过 `K^-1` 得到相机射线，转到车体系后与 `z=0` 地面求交。
2. `LaneReconstructor.process()`：过滤车前有效点，按距离加权拟合三次曲线。
3. `LaneReconstructor._stabilize()`：对系数做实时 IIR 平滑，并限制单帧突变量，降低检测噪声和短时遮挡带来的跳变。
4. `LaneScenarioSimulator`：生成 5 分钟、10Hz 的仿真数据，包含直行、弯道、向左变道和回到原车道。

参考链接：

- https://zhuanlan.zhihu.com/p/603533514
- https://blog.csdn.net/lovely_yoshino/article/details/129468730

## 代码结构

```text
lane_reconstruction/
  camera.py          相机投影和地面反投影
  models.py          输入输出数据结构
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
输出 3D 车道线数: 11836
近端横向 c0 平均误差: 0.066 m
5-70m 曲线平均横向误差: 0.064 m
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

相机参数通过 `CameraModel` 配置。若车辆存在明显上下坡或俯仰变化，需要把地面模型从固定 `z=0` 扩展为动态地面平面，或接入 IMU/视觉里程计估计地面法向。
