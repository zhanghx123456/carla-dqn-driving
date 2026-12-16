"""
自动驾驶路径规划算法评估指标度量工具库
提供行驶轨迹物理长度、轨迹平滑度、仿真任务成功率、碰撞率和平均时速等关键指标的数学统计。
"""
import numpy as np
from typing import List, Tuple


def path_length(path: List[Tuple[float, float]]) -> float:
    """
    计算车辆行驶物理轨迹的总路程长度 (单位: 米)。

    Args:
        path: 二维物理位置点序列的列表

    Returns:
        轨迹折线段的累加距离之和
    """
    if len(path) < 2:
        return 0.0
    return sum(
        np.linalg.norm(np.array(path[i+1]) - np.array(path[i]))
        for i in range(len(path) - 1)
    )


def smoothness(path: List[Tuple[float, float]]) -> float:
    """
    计算车辆行驶路径的平滑度指标。
    通过求解路径拐弯处曲率夹角的变化标准差来评判平顺程度，该值越小，说明曲线过渡越均匀平滑。

    Args:
        path: 物理路径点序列

    Returns:
        航向改变夹角序列的标准差
    """
    if len(path) < 3:
        return 0.0
    angles = []
    for i in range(1, len(path) - 1):
        v1 = np.array(path[i]) - np.array(path[i-1])
        v2 = np.array(path[i+1]) - np.array(path[i])
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        angles.append(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
    return np.std(angles) if angles else 0.0


def success_rate(results: List[bool]) -> float:
    """
    计算多次测试回合下的导航任务成功率。

    Args:
        results: 回合是否成功的布尔值列表 (如到达终点为 True)

    Returns:
        成功率比值 (0.0 ~ 1.0)
    """
    if not results:
        return 0.0
    return sum(results) / len(results)


def collision_rate(collisions: List[bool]) -> float:
    """
    计算多次测试回合下的车辆碰撞事故率。

    Args:
        collisions: 各回合中是否触发了碰撞事件的布尔值列表

    Returns:
        碰撞率比值 (0.0 ~ 1.0)
    """
    if not collisions:
        return 0.0
    return sum(collisions) / len(collisions)


def average_speed(speeds: List[float]) -> float:
    """
    计算仿真车辆全程的平均行驶车速 (单位: 米/秒)。

    Args:
        speeds: 每帧记录的速度浮点数列表

    Returns:
        平均速度大小
    """
    if not speeds:
        return 0.0
    return np.mean(speeds)
