# CARLA 纵向驾驶决策与多传感器融合

在 CARLA 0.9.15 的 Town10HD_Opt 地图上，用 YOLOv8n 和 LiDAR 检测前方障碍，用 A* 生成道路参考路线，Dueling Double DQN 选择目标速度，PID 执行转向和纵向控制。实验关注直行、停在静止前车后方，以及前车移除后的重新起步。

[实验记录与修改过程](docs/experiments.md) · [500 回合训练数据](docs/V2-training.csv) · [验证数据](docs/V2-validation.csv) · [最终测试明细](docs/V2-test.csv) · [推荐模型](project/results/speed_v2/best.pth)

## 实测结果

| 数据 | 范围 | 到达 | 超时 | 碰撞 |
|---|---|---:|---:|---:|
| V1 训练 | 11 条路线 | 96/100 | 4 | 0 |
| V2 训练 | 24 条路线 | 493/500 | 7 | 0 |
| V2 周期验证 | 5 条路线，20 轮各 15 项 | 293/300 | 7 | 0 |
| V2 最佳模型留出测试 | 另外 5 条路线，各 3 个场景 | 15/15 | 0 | 0 |

V2 经 36,805 次梯度更新。第 375 回合的检查点按验证综合分入选，在 15 个留出任务中的平均限速干预率为 **9.64%**。10 个有前车的测试均完成停车和恢复行驶。平均干预率按各任务内请求速度超过执行速度 0.05 m/s 的决策占比取平均。

![V2 训练奖励、损失与验证结果](docs/V2-results.png)

**适用范围**　测试时限速保护始终启用，状态向量也包含速度上限。停车后前车由脚本移除。验证集上 7 次超时集中在路线 3，原因尚未确定。上述数据不能证明自主绕行、动态交通泛化或真实道路驾驶能力。本项目只用于仿真研究。

## 快速开始

实验环境为 Windows 10、Python 3.10.11、RTX 2060 6 GB、PyTorch 1.13.1+cu116。完整依赖快照见 [versions.txt](docs/versions.txt)。安装 [CARLA 0.9.15 Windows 包](https://github.com/carla-simulator/carla/releases/tag/0.9.15)，保留 WindowsNoEditor 下的 PythonAPI 和地图。下面的 PowerShell 命令从仓库根目录运行。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:CARLA_SIM_PATH = "D:\Simulators\WindowsNoEditor\CarlaUE4.exe"
$env:PYTHONPATH = Join-Path (Split-Path $env:CARLA_SIM_PATH) "PythonAPI\carla"
.\.venv\Scripts\python.exe -m pytest project/tests -q
.\.venv\Scripts\python.exe project/scripts/speed_v2.py check
.\.venv\Scripts\python.exe project/v2_launch.py demo
```

请按实际路径修改 CARLA_SIM_PATH，或直接把 WindowsNoEditor 目录放到仓库根目录。根目录的 Windows 启动脚本会优先选用 .venv。运行感知模块前将官方 [YOLOv8n 权重](https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt) 放在 `project/yolov8n.pt`，也可由 Ultralytics 首次联网下载。使用已有权重前请核对来源，只加载可信的 PyTorch 文件。

| 操作 | 根目录下的入口 |
|---|---|
| V2 自检 | `V2-07-训练自检.cmd` |
| 启动训练或从本地断点继续 | `V2-08-开始或续训.cmd` |
| 在回合边界暂停 | `V2-09-暂停训练.cmd` |
| TensorBoard | `V2-10-训练监控.cmd`，浏览器访问 http://127.0.0.1:6006 |
| 在验证集复验最佳权重 | `V2-11-独立验证.cmd` |
| 演示最佳权重 | `V2-12-训练模型融合驾驶.cmd` |

每次仅启动一个仿真实例，确保端口 2000–2002 和 8005 空闲。训练器在 500 回合结束后自动对选定模型执行留出测试。公开版的 V1/V2 新训练写入 `project/runs/speed_v1` 或 `project/runs/speed_v2`，发布的模型和日志留在 `project/results`。若要用本地训练结果运行 demo 或 eval，先在同一个 PowerShell 窗口设置 `$env:CARLA_LOCAL_RUN = "1"`。仓库只包含实验代码和结果，仿真器、Python 环境与第三方检测权重需另行安装。

## 代码和数据

- [V2 训练与评估](project/scripts/speed_v2.py) 实现 11 维状态、7 档速度、干预惩罚与固定划分。 [V1](project/scripts/speed.py) 保留 8 维状态和 5 档速度基线。
- [融合流程](project/scripts/integrated.py) 负责帧同步、点云投影和目标关联。[算法模块](project/src) 包括规划、控制、感知、环境和学习器。D* Lite、PPO 和 PointNet++ 代码保留供研究，未参与 V2 训练。
- [V2 原始记录](project/results/speed_v2) 包含路线坐标、逐回合日志、逐步决策、验证与测试明细、TensorBoard 事件、最佳与最终权重、完整断点。[V1 记录](project/results/speed_v1) 单独保存。
- [初版闭环](project/results/integrated) 包含一次仿真中的检测图、逐帧数据与汇总。早期试跑的 `trial/models/dqn_best.pth.part01` 至 `.part07` 是仅供演示的精简导出（运行时自动拼接并校验 SHA-256），保留在线网络参数，省略优化器历史，目标网络共享在线权重。其余正式模型保持原始训练文件。
- 运行 `python verify_results.py` 可不启动仿真直接核对实验统计。复验会受显卡、传感器时序、仿真器状态和随机性影响。

## 许可

项目保留 [MIT 许可声明](LICENSE)。CARLA、Ultralytics 等外部组件和预训练权重按各自的许可条款使用。参见 [CARLA](https://github.com/carla-simulator/carla) 和 [Ultralytics](https://github.com/ultralytics/ultralytics)。
