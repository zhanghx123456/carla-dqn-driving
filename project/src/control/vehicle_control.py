"""
CARLA 车辆控制执行器接口
桥接底层的 PID 闭环控制器与 CARLA 仿真环境的物理输入接口，支持路点导航和轨迹跟随。
"""
from src.utils.carla_utils import carla
import numpy as np
from typing import Tuple
from .pid_controller import VehicleController


class CARLAVehicleControl:
    """
    CARLA 车辆物理控制接口类。
    实现对 CARLA 车辆 Actor 的动作下发、状态读取、以及路径跟踪算法。
    """

    def __init__(self, vehicle: carla.Vehicle):
        """
        初始化车辆控制接口。

        Args:
            vehicle: CARLA 中的车辆 Actor 实例
        """
        self.vehicle = vehicle
        self.controller = VehicleController()  # 实例化底层的 PID 闭环控制算法

    def apply_control(self, throttle: float, brake: float, steer: float):
        """
        向仿真车下发底层的执行器物理输入。

        Args:
            throttle: 油门踏板开度量 [0.0, 1.0]
            brake: 制动刹车踏板开度量 [0.0, 1.0]
            steer: 方向盘转向偏角量 [-1.0, 1.0]
        """
        control = carla.VehicleControl(
            throttle=float(np.clip(throttle, 0, 1)),
            brake=float(np.clip(brake, 0, 1)),
            steer=float(np.clip(steer, -1, 1))
        )
        self.vehicle.apply_control(control)

    def get_state(self) -> dict:
        """
        读取当前车辆的物理状态数据 (如位置、线速度、车速、航向角、姿态等)。

        Returns:
            状态字典，包含 position, velocity, speed, heading, pitch, roll
        """
        velocity = self.vehicle.get_velocity()
        # 计算欧几里得速度大小 (单位: 米/秒)
        speed = np.linalg.norm([velocity.x, velocity.y, velocity.z])

        transform = self.vehicle.get_transform()
        position = transform.location
        rotation = transform.rotation

        return {
            'position': np.array([position.x, position.y, position.z]),
            'velocity': np.array([velocity.x, velocity.y, velocity.z]),
            'speed': speed,
            'heading': np.radians(rotation.yaw),    # 偏航角转换为弧度制
            'pitch': np.radians(rotation.pitch),      # 俯仰角转换为弧度制
            'roll': np.radians(rotation.roll)        # 横滚角转换为弧度制
        }

    def navigate_to_waypoint(self, target_waypoint: np.ndarray,
                             target_speed: float = 10.0,
                             dt: float = 0.1):
        """
        驱动车辆导航驶向单一指定的目标路径点。

        Args:
            target_waypoint: 目标航点坐标信息，格式为 [x, y, heading]
            target_speed: 目标期望巡航车速 (m/s)
            dt: 控制器执行时间间隔
        """
        state = self.get_state()

        # 根据当前车身姿态及速度，通过 PID 控制算法解算出执行器输出量
        control = self.controller.compute_control(
            target_waypoint=target_waypoint,
            current_position=state['position'][:2],
            current_heading=state['heading'],
            current_speed=state['speed'],
            target_speed=target_speed,
            dt=dt
        )

        # 实时下发到仿真车
        self.apply_control(control[0], control[1], control[2])

    def follow_path(self, path: np.ndarray, target_speed: float = 10.0,
                    dt: float = 0.1, waypoint_threshold: float = 2.0):
        """
        根据全局路径列表，自动追踪并驶完一整条路点轨迹。

        Args:
            path: 规划出来的二维坐标路径数组，形状为 (N, 2+) 或带有方向的 (N, 3)
            target_speed: 目标期望巡航速度 (m/s)
            dt: 控制刷新时间差
            waypoint_threshold: 航点到达判定距离阈值 (单位: 米)。车体距当前点小于该值时，自动索引至下一目标点。
        """
        state = self.get_state()
        current_pos = state['position'][:2]

        # 1. 寻找全局路径上距离当前车辆物理位置最近的点
        distances = np.linalg.norm(path[:, :2] - current_pos, axis=1)
        closest_idx = np.argmin(distances)

        # 2. 如果当前车辆已足够逼近该路径点，且未到达全局路径终点，则将前瞻寻路目标索引前移一个位置
        if distances[closest_idx] < waypoint_threshold and closest_idx < len(path) - 1:
            closest_idx += 1

        # 3. 截取目标路点
        target = path[closest_idx]
        if len(target) == 2:
            # 如果路径数据中没有包含角度信息，则根据当前点与下一个点之间的差分向量近似估算出局部切线角
            if closest_idx < len(path) - 1:
                direction = path[closest_idx + 1] - path[closest_idx]
            else:
                direction = path[closest_idx] - path[closest_idx - 1]
            heading = np.arctan2(direction[1], direction[0])
            target = np.array([target[0], target[1], heading])

        # 4. 驱动车辆驶向该局部前瞻航点
        self.navigate_to_waypoint(target, target_speed, dt)

    def emergency_stop(self):
        """
        紧急驻车制动 (油门清零，刹车踩满)。
        """
        self.apply_control(0.0, 1.0, 0.0)

    def reset(self):
        """
        重置车辆控制器状态。
        """
        self.controller.reset()
