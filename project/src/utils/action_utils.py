"""
动作控制映射工具库
提供离散动作控制指令与连续物理控制信号 (油门、刹车、转向) 之间的映射和解析支持。
"""
import numpy as np
from typing import Dict, Tuple

# 强化学习离散决策动作与底层物理执行指令之间的对应映射表：
# 字典键值为离散编码 (0~4)，值元组代表 (油门深度量, 刹车减速量, 方向盘转向偏量)
ACTION_MAP: Dict[int, Tuple[float, float, float]] = {
    0: (0.6, 0.0, 0.0),    # 0 -> 直行加速
    1: (0.0, 0.8, 0.0),    # 1 -> 紧急制动刹车
    2: (0.4, 0.0, -0.5),   # 2 -> 转向左前行驶
    3: (0.4, 0.0, 0.5),    # 3 -> 转向右前行驶
    4: (0.3, 0.0, 0.0),    # 4 -> 巡航滑行维持
}

ACTION_DIM = len(ACTION_MAP)


def discretize_action(action: int) -> np.ndarray:
    """
    将强化学习算法输出的单个离散动作代号转换为实际物理执行器的控制浮点数数组。

    Args:
        action: 离散动作的索引 (0 ~ ACTION_DIM-1)

    Returns:
        包含实际物理控制量的 NumPy 一维数组: [油门量, 制动量, 转向打角偏量]
    """
    # 默认降级安全动作为巡航滑行维持
    t, b, s = ACTION_MAP.get(action, (0.3, 0.0, 0.0))
    return np.array([t, b, s], dtype=np.float32)
