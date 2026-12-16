"""
车辆行驶路径优化与平滑工具库
提供三次B样条插值、滑动平均滤波、贝塞尔曲线平滑以及RDP路径简化等算法实现。
"""
import numpy as np
from typing import List, Tuple
from scipy.interpolate import splprep, splev


class PathOptimizer:
    """
    路径平滑与简化优化器类。
    用于将规划算法 (如 A* 或 强化学习智能体) 输出的折线段路径进行平滑和降采样处理，
    使其符合车辆底层的动力学运动限制，便于控制器进行轨迹跟踪。
    """

    def __init__(self, smoothness: float = 0.1, num_points: int = 100):
        """
        初始化路径优化器参数。

        Args:
            smoothness: 样条曲线平滑因子 (s 值，值越大越平滑，但偏离原始路径越远)
            num_points: 平滑处理后输出路径的样本点数量
        """
        self.smoothness = smoothness
        self.num_points = num_points

    def smooth_spline(self, path: List[Tuple[int, int]]) -> np.ndarray:
        """
        使用三次 B 样条 (B-spline) 插值算法对路径进行高阶平滑处理。

        Args:
            path: 输入的折线路径，格式为 [(x1, y1), (x2, y2), ...] 的坐标列表

        Returns:
            平滑处理后的 NumPy 二维坐标数组
        """
        # 样条插值算法要求输入路径点至少为 4 个
        if len(path) < 4:
            return np.array(path)

        path = np.array(path, dtype=float)

        try:
            # splprep 用于拟合多维样条曲线。tck 包含节点向量、系数和样条阶数，u 是参数值
            tck, u = splprep([path[:, 0], path[:, 1]], s=self.smoothness, k=3)

            # 在 [0, 1] 范围内均匀生成参数插值点，评估计算新的平滑轨迹点
            u_new = np.linspace(0, 1, self.num_points)
            x_new, y_new = splev(u_new, tck)

            return np.column_stack([x_new, y_new])
        except Exception:
            # 样条插值失败时，优雅降级返回原始路径
            return path

    def smooth_moving_average(self, path: List[Tuple[int, int]],
                               window_size: int = 5) -> np.ndarray:
        """
        使用滑动平均滤波算法 (Moving Average) 进行路径去噪平滑。

        Args:
            path: 输入的折线路径
            window_size: 移动平均滤波器的滑动窗口大小 (必须为正奇数)

        Returns:
            平滑滤波后的 NumPy 二维坐标数组
        """
        if len(path) < window_size:
            return np.array(path)

        path = np.array(path, dtype=float)
        # 构建均匀权重的卷积核
        kernel = np.ones(window_size) / window_size

        # 对 X 坐标和 Y 坐标序列分别进行一维卷积滤波
        x_smooth = np.convolve(path[:, 0], kernel, mode='same')
        y_smooth = np.convolve(path[:, 1], kernel, mode='same')

        # 卷积滤波会导致两端点失真，在此将端点值恢复为原始路径值
        x_smooth[:window_size//2] = path[:window_size//2, 0]
        y_smooth[:window_size//2] = path[:window_size//2, 1]
        x_smooth[-window_size//2:] = path[-window_size//2:, 0]
        y_smooth[-window_size//2:] = path[-window_size//2:, 1]

        return np.column_stack([x_smooth, y_smooth])

    def bezier_smooth(self, path: List[Tuple[int, int]],
                       num_points: int = 100) -> np.ndarray:
        """
        使用贝塞尔曲线 (Bezier Curve) 算法对路径进行拟合平滑。

        Args:
            path: 输入的控制点路径列表
            num_points: 贝塞尔曲线上的离散评估点数

        Returns:
            计算出的贝塞尔平滑路径数组
        """
        if len(path) < 2:
            return np.array(path)

        path = np.array(path, dtype=float)

        n = len(path)
        t = np.linspace(0, 1, num_points)

        # 叠加各控制点处的伯恩斯坦基函数贡献，计算曲线坐标
        result = np.zeros((num_points, 2))
        for i in range(n):
            # 计算伯恩斯坦多项式系数值
            bernstein = self._bernstein(n-1, i, t)
            result[:, 0] += path[i, 0] * bernstein
            result[:, 1] += path[i, 1] * bernstein

        return result

    def _bernstein(self, n: int, i: int, t: np.ndarray) -> np.ndarray:
        """
        计算伯恩斯坦 (Bernstein) 多项式基函数的值。
        公式: B_{i, n}(t) = C_n^i * t^i * (1-t)^{n-i}
        """
        from math import comb
        return comb(n, i) * (t ** i) * ((1 - t) ** (n - i))

    def simplify_path(self, path: List[Tuple[int, int]],
                       tolerance: float = 1.0) -> List[Tuple[int, int]]:
        """
        使用道格拉斯-普克算法 (Ramer-Douglas-Peucker, RDP) 对路径进行稀疏简化，
        在保留路径关键形态特征的同时去除冗余点。

        Args:
            path: 输入路径列表
            tolerance: 最大距离容差阈值 (偏离折线的垂直距离小于该值则舍弃)

        Returns:
            降采样简化后的关键控制路径点列表
        """
        if len(path) <= 2:
            return path

        # 确定当前段的起点和终点
        start = np.array(path[0])
        end = np.array(path[-1])

        max_dist = 0
        max_idx = 0

        # 寻找当前路径段中偏离首尾连线最远的坐标点
        for i in range(1, len(path) - 1):
            dist = self._point_to_line_distance(np.array(path[i]), start, end)
            if dist > max_dist:
                max_dist = dist
                max_idx = i

        # 若最大偏离距离超过了设定的容差阈值，则在该点处分裂，进行递归简化
        if max_dist > tolerance:
            left = self.simplify_path(path[:max_idx + 1], tolerance)
            right = self.simplify_path(path[max_idx:], tolerance)
            return left[:-1] + right
        else:
            # 偏离值均小于阈值，说明中间所有点均可被舍弃，直接连接首尾端点
            return [path[0], path[-1]]

    def _point_to_line_distance(self, point: np.ndarray,
                                 line_start: np.ndarray,
                                 line_end: np.ndarray) -> float:
        """
        计算空间内点到线段的垂直投影距离。
        """
        line_vec = line_end - line_start
        line_len = np.linalg.norm(line_vec)
        if line_len == 0:
            return np.linalg.norm(point - line_start)
        line_unit = line_vec / line_len
        point_vec = point - line_start
        proj_len = np.dot(point_vec, line_unit)
        proj_vec = proj_len * line_unit
        closest = line_start + proj_vec
        return np.linalg.norm(point - closest)

    def add_waypoints(self, path: List[Tuple[int, int]],
                      spacing: float = 1.0) -> List[Tuple[float, float]]:
        """
        在相邻路径点之间按固定间距线性插值，增加路径点的密度。

        Args:
            path: 输入的关键路径点列表
            spacing: 插值点之间的物理距离阈值 (单位: 米)

        Returns:
            加密后的高密度路径点序列
        """
        if len(path) < 2:
            return path

        result = [path[0]]

        for i in range(len(path) - 1):
            start = np.array(path[i])
            end = np.array(path[i + 1])
            segment_length = np.linalg.norm(end - start)

            # 若相邻两点间距大于设定的阈值，则根据间距长短线性内插多个过渡点
            if segment_length > spacing:
                num_points = int(segment_length / spacing)
                for j in range(1, num_points + 1):
                    t = j / num_points
                    point = start + t * (end - start)
                    result.append(tuple(point))
            else:
                result.append(path[i + 1])

        return result
