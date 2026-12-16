"""
自动驾驶仿真可视化分析工具库
提供路径寻路绘制、算法对比绘图、强化学习训练收敛曲线绘制、车辆行驶轨迹热力图以及视频导出等功能。
"""
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict
import cv2


class PathVisualizer:
    """
    仿真分析可视化绘图器类。
    用于在 Matplotlib 中将静态规划路线、不同规划算法的表现差距以图表形式输出。
    """

    def __init__(self, figsize: Tuple[int, int] = (12, 10)):
        self.figsize = figsize

    def plot_path(self, path: List[Tuple[int, int]], grid: np.ndarray = None,
                  start: Tuple[int, int] = None, goal: Tuple[int, int] = None,
                  title: str = "Path Planning Result", save_path: str = None):
        """
        在网格占据图上绘制规划出的路线。

        Args:
            path: 路径路点 [(x1,y1), (x2,y2), ...] 列表
            grid: 二维栅格障碍物占据图 (可选)
            start: 规划起点坐标 (可选)
            goal: 规划终点坐标 (可选)
            title: 图表标题
            save_path: 图片保存绝对路径
        """
        plt.figure(figsize=self.figsize)

        # 绘制背景栅格障碍图
        if grid is not None:
            plt.imshow(grid.T, cmap='gray_r', origin='lower', alpha=0.5)

        # 绘制轨迹实线与离散路点
        if path:
            path = np.array(path)
            plt.plot(path[:, 0], path[:, 1], 'b-', linewidth=2, label='Planned Path')
            plt.plot(path[:, 0], path[:, 1], 'b.', markersize=5)

        # 标明起点和终点
        if start:
            plt.plot(start[0], start[1], 'go', markersize=15, label='Start Point')
        if goal:
            plt.plot(goal[0], goal[1], 'ro', markersize=15, label='Goal Point')

        plt.xlabel('X Coordinate')
        plt.ylabel('Y Coordinate')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

    def plot_comparison(self, paths: Dict[str, List[Tuple[int, int]]],
                        grid: np.ndarray = None,
                        title: str = "Algorithm Trajectory Comparison",
                        save_path: str = None):
        """
        在同一画布中对比不同路径规划算法 (如 A* 与 D* Lite) 规划出的曲线。

        Args:
            paths: 算法名称与对应路径轨迹组成的字典，格式为 {算法名: 路径}
            grid: 栅格地图
            title: 图表标题
            save_path: 图片保存路径
        """
        plt.figure(figsize=self.figsize)

        if grid is not None:
            plt.imshow(grid.T, cmap='gray_r', origin='lower', alpha=0.5)

        colors = ['b', 'r', 'g', 'purple', 'orange']
        for i, (name, path) in enumerate(paths.items()):
            if path:
                path = np.array(path)
                color = colors[i % len(colors)]
                plt.plot(path[:, 0], path[:, 1], color=color,
                         linewidth=2, label=name, alpha=0.7)

        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

    def plot_training_curve(self, rewards: List[float], title: str = "RL Agent Training Curve",
                            window: int = 10, save_path: str = None):
        """
        绘制强化学习训练过程中的 Episode 累加 Reward 收敛曲线。

        Args:
            rewards: 训练各 Episode 获得的总奖励分值列表
            title: 曲线图标题
            window: 滑动窗口去噪平均长度
            save_path: 保存路径
        """
        plt.figure(figsize=(10, 6))

        # 绘制浅色原始震荡曲线
        plt.plot(rewards, alpha=0.3, color='blue', label='Raw Reward')

        # 绘制深色滑动平均平滑线
        if len(rewards) >= window:
            moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
            plt.plot(range(window-1, len(rewards)), moving_avg,
                     color='red', linewidth=2, label=f'Moving Average (Window={window})')

        plt.xlabel('Training Episode')
        plt.ylabel('Cumulative Reward')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

    def plot_metrics_comparison(self, metrics: Dict[str, Dict[str, float]],
                                title: str = "Algorithm Performance Analysis",
                                save_path: str = None):
        """
        生成柱状对比图，多维度比较算法性能 (如搜索耗时、路径长度、平滑度等)。

        Args:
            metrics: 双层字典，格式为 {算法名称: {指标名: 指标值}}
            title: 柱状图标题
            save_path: 图片保存路径
        """
        algorithms = list(metrics.keys())
        metric_names = list(metrics[algorithms[0]].keys())

        x = np.arange(len(algorithms))
        width = 0.8 / len(metric_names)

        plt.figure(figsize=(12, 6))

        for i, metric in enumerate(metric_names):
            values = [metrics[alg][metric] for alg in algorithms]
            plt.bar(x + i*width - width*(len(metric_names)-1)/2,
                    values, width, label=metric)

        plt.xlabel('Planning Algorithm')
        plt.ylabel('Measured Value')
        plt.title(title)
        plt.xticks(x, algorithms)
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

    def plot_vehicle_trajectory(self, positions: np.ndarray,
                                velocities: np.ndarray = None,
                                title: str = "Vehicle Real Trajectory",
                                save_path: str = None):
        """
        绘制车辆在仿真世界中的真实二维物理行驶轨迹图。

        Args:
            positions: (N, 2) 形状的位置数组
            velocities: 每帧对应的车速大小数组，若传入则会以色度条展示车速热力图 (可选)
            title: 图表标题
            save_path: 保存路径
        """
        fig, ax = plt.subplots(1, 1, figsize=self.figsize)

        # 绘制主轨迹线
        ax.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=2, label='GPS Trajectory')

        # 如果传入速度数据，生成车速热力散点
        if velocities is not None:
            sc = ax.scatter(positions[:, 0], positions[:, 1], c=velocities,
                           cmap='viridis', s=10)
            plt.colorbar(sc, ax=ax, label='Speed (m/s)')

        # 标注起点与终点
        ax.plot(positions[0, 0], positions[0, 1], 'go', markersize=15, label='Start Point')
        ax.plot(positions[-1, 0], positions[-1, 1], 'ro', markersize=15, label='Terminal Point')

        ax.set_xlabel('Global X (m)')
        ax.set_ylabel('Global Y (m)')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

    def create_video(self, frames: List[np.ndarray], output_path: str,
                     fps: int = 30):
        """
        将仿真帧图像序列导出并转换为 MP4 视频，用于实验演示与数据归档。

        Args:
            frames: RGB 图像 (H, W, 3) 组成的列表序列
            output_path: 生成视频的目标输出路径
            fps: 视频播放帧率
        """
        if not frames:
            return

        h, w = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        for frame in frames:
            # OpenCV 使用 BGR 格式，需要进行 RGB 颜色通道重排
            if frame.shape[2] == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            out.write(frame)

        out.release()
        print(f"【感知模块】视频保存成功，已输出至: {output_path}")
