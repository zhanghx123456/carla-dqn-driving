"""
车辆运动学 PID 控制器库
包含基础比例-积分-微分 (PID) 控制器，以及针对车辆横向转向 (Steering)、纵向油门 (Throttle) 和制动 (Brake) 的专用实现。
"""
import numpy as np
from typing import Tuple


class PIDController:
    """
    通用比例-积分-微分 (PID) 闭环反馈控制器基类。
    """

    def __init__(self, kp: float, ki: float, kd: float,
                 output_limits: Tuple[float, float] = (-1.0, 1.0)):
        """
        初始化 PID 控制器参数。

        Args:
            kp: 比例增益系数 (Proportional Gain)
            ki: 积分增益系数 (Integral Gain)
            kd: 微分增益系数 (Derivative Gain)
            output_limits: 输出幅值限幅阈值区间 (最小值, 最大值)
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limits = output_limits

        self.integral = 0.0      # 误差积分累计项
        self.prev_error = 0.0    # 前一帧的误差值，用于计算差分
        self.prev_time = None

    def update(self, error: float, dt: float = None) -> float:
        """
        执行 PID 控制器迭代步进计算。

        Args:
            error: 当前反馈误差
            dt: 时间步长 (秒)，若不指定则默认使用 0.1s

        Returns:
            限幅处理后的控制输出值
        """
        if dt is None:
            dt = 0.1

        # 比例项 (P): 纠正当前误差
        p_term = self.kp * error

        # 积分项 (I): 消除稳态误差，并应用时间积分累加
        self.integral += error * dt
        i_term = self.ki * self.integral

        # 微分项 (D): 预测未来误差趋势，提供超前阻尼
        d_term = 0.0
        if self.prev_time is not None:
            d_error = (error - self.prev_error) / dt
            d_term = self.kd * d_error

        # 叠加各控制项
        output = p_term + i_term + d_term

        # 执行抗饱和限幅滤波
        output = np.clip(output, self.output_limits[0], self.output_limits[1])

        # 记录误差状态供下一帧差分计算
        self.prev_error = error
        self.prev_time = dt

        return output

    def reset(self):
        """
        重置控制器的内部积分器与误差历史状态。
        """
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_time = None


class SteeringController(PIDController):
    """
    专用于车辆横向转向控制的 PID 控制器。
    通过车辆相对于参考路径的横向偏差和航向角偏差，计算方向盘打角控制量。
    """

    def __init__(self, kp: float = 1.0, ki: float = 0.0, kd: float = 0.1):
        # 转向打角输出限幅为 [-1.0, 1.0]，对应方向盘从最左打到最右
        super().__init__(kp, ki, kd, output_limits=(-1.0, 1.0))

    def compute_steering(self, lateral_error: float, heading_error: float,
                          dt: float = 0.1) -> float:
        """
        根据横向跟踪偏差与航向跟踪偏差，计算方向盘修正转角。

        Args:
            lateral_error: 车体质心偏离参考路线的横向距离 (米)
            heading_error: 车辆航向角与路线切向的偏差角 (弧度)
            dt: 控制时间差步长

        Returns:
            方向盘归一化控制量 [-1.0, 1.0]
        """
        # 将横向误差与航向角误差按权重线性组合作为综合控制误差
        combined_error = lateral_error + 0.5 * heading_error
        return self.update(combined_error, dt)


class ThrottleController(PIDController):
    """
    专用于车辆纵向加速控制的 PID 控制器。
    """

    def __init__(self, kp: float = 0.5, ki: float = 0.1, kd: float = 0.05):
        # 油门加速输出限幅为 [0.0, 1.0]
        super().__init__(kp, ki, kd, output_limits=(0.0, 1.0))

    def compute_throttle(self, speed_error: float, dt: float = 0.1) -> float:
        """
        根据目标车速与当前车速的偏差，计算纵向油门深度。

        Args:
            speed_error: 目标速度与当前速度之差 (m/s)
            dt: 时间步长

        Returns:
            油门控制量 [0.0, 1.0]
        """
        return self.update(speed_error, dt)


class BrakeController(PIDController):
    """
    专用于车辆纵向减速制动控制的 PID 控制器。
    """

    def __init__(self, kp: float = 0.5, ki: float = 0.1, kd: float = 0.05):
        # 制动刹车输出限幅为 [0.0, 1.0]
        super().__init__(kp, ki, kd, output_limits=(0.0, 1.0))

    def compute_brake(self, speed_error: float, dt: float = 0.1) -> float:
        """
        根据目标车速与当前车速的负向偏差，计算刹车踏板深度。

        Args:
            speed_error: 速度偏差，负值表示当前超速
            dt: 时间步长

        Returns:
            刹车控制量 [0.0, 1.0]
        """
        # 仅在实际超速 (speed_error < 0) 时进行制动刹车，否则不予触发
        if speed_error >= 0:
            self.reset()
            return 0.0
        return self.update(-speed_error, dt)


class VehicleController:
    """
    车辆纵横向运动综合控制器。
    集成横向转向、纵向加速和制动控制器，为底层仿真接口提供综合控制指令数组。
    """

    def __init__(self):
        self.steering = SteeringController()
        self.throttle = ThrottleController()
        self.brake = BrakeController()

    def compute_control(self, target_waypoint: np.ndarray,
                        current_position: np.ndarray,
                        current_heading: float,
                        current_speed: float,
                        target_speed: float,
                        dt: float = 0.1) -> np.ndarray:
        """
        计算车辆当前帧的油门、刹车和方向盘控制输出值。

        Args:
            target_waypoint: 目标路径点，格式为 [x, y, heading]
            current_position: 当前车辆全局位置 [x, y]
            current_heading: 当前车辆航向角偏角 (弧度)
            current_speed: 当前车辆实际速度 (m/s)
            target_speed: 当前规划的目标期望速度 (m/s)
            dt: 时间步长

        Returns:
            控制控制量 NumPy 数组 [油门量, 制动量, 转向偏量]
        """
        # 1. 计算航向误差
        dx = target_waypoint[0] - current_position[0]
        dy = target_waypoint[1] - current_position[1]
        target_heading = np.arctan2(dy, dx)
        heading_error = target_heading - current_heading
        # 将航向角限制在区间 [-pi, pi] 内以防止打头突变
        heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))

        # 2. 计算横向偏差距离 (使用叉乘计算车身到目标路点的横向距离)
        path_vector = np.array([np.cos(current_heading), np.sin(current_heading)])
        to_target = np.array([dx, dy])
        lateral_error = np.cross(path_vector, to_target)

        # 3. 计算纵向速度误差
        speed_error = target_speed - current_speed

        # 4. 分别送入子控制器解算
        steer = self.steering.compute_steering(lateral_error, heading_error, dt)

        # 纵向决策：如果落后于目标速度，则踩油门，刹车置零；如果超速，则收油门并根据偏差踩刹车
        if speed_error > 0:
            throttle = self.throttle.compute_throttle(speed_error, dt)
            brake = 0.0
        else:
            throttle = 0.0
            brake = self.brake.compute_brake(speed_error, dt)

        return np.array([throttle, brake, steer])

    def reset(self):
        """
        一键重置内部所有横向和纵向控制器的历史状态。
        """
        self.steering.reset()
        self.throttle.reset()
        self.brake.reset()
