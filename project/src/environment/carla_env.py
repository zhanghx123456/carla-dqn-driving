"""
兼容 Gymnasium 标准的 CARLA 强化学习训练环境 (包含鸟瞰图 BEV 状态空间定义)
用于路径规划与避障决策智能体的训练。
"""
import gymnasium as gym
import numpy as np
import random
from src.utils.carla_utils import carla
from src.config import TM_PORT
import yaml
import weakref
from typing import Dict, Tuple, Optional, List


class CarlaEnv(gym.Env):
    """
    用于路径规划与避障控制训练的 CARLA 强化学习仿真环境类。
    
    状态空间 (Observation): 扁平化的鸟瞰网格图 (BEV Grid) + 当前速度矢量(3) + 目标点相对位置信息(4)
    动作空间 (Action Space): Discrete(5) - 离散动作为：加速直行、制动减速、左转修正、右转修正、巡航维持
    """

    metadata = {'render_modes': ['human']}

    # 鸟瞰状态空间 (BEV) 空间参数设置
    BEV_SIZE = 64          # 网格分辨率 (64x64 栅格)
    BEV_RANGE = 30.0       # 局部探测包络范围 (以车体为中心的前后左右 30 米)
    BEV_CHANNELS = 4       # 通道数：[0: 激光雷达障碍物, 1: 车道及路面, 2: 车辆动态实体, 3: 目标方向指引]

    # 离散控制动作与实际物理输出量之间的映射关系字典：(油门开度, 刹车深度, 方向盘转向偏量)
    # 离散动作空间映射 (Throttle, Brake, Steer)
    # 【极致降速】由于 CARLA 里的特斯拉 Model 3 加速度太恐怖，进一步把油门砍到极低！
    ACTION_MAP = {
        0: (0.3, 0.0, 0.0),    # 直行 (Accelerate) - 降至 0.3
        1: (0.0, 0.8, 0.0),    # 刹车 (Brake)
        2: (0.2, 0.0, -0.4),   # 偏左转弯 (Left) - 降至 0.2
        3: (0.2, 0.0, 0.4),    # 偏右转弯 (Right) - 降至 0.2
        4: (0.2, 0.0, 0.0)     # 怠速直行 (Cruise) - 降至 0.2
    }
    ACTION_DIM = len(ACTION_MAP)

    def __init__(self, config_path: str = 'config/carla_config.yaml',
                 scenario_config_path: str = 'config/scenario_config.yaml'):
        """
        初始化强化学习环境与控制空间。
        """
        super().__init__()

        # 1. 加载参数配置文件
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        with open(scenario_config_path, 'r') as f:
            self.scenario_config = yaml.safe_load(f)

        # 2. 定义动作空间为离散空间 (5 种基础动作模式)
        self.action_space = gym.spaces.Discrete(self.ACTION_DIM)

        # 3. 定义观测状态空间为实数盒子空间 (Box)
        bev_dim = self.BEV_CHANNELS * self.BEV_SIZE * self.BEV_SIZE
        self.state_dim = bev_dim + 3 + 4  # BEV 扁平化特征 + 车速(3维) + 目标相对航线(4维)

        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.state_dim,), dtype=np.float32
        )

        # 4. 初始化仿真接口变量
        self.client = None
        self.world = None
        self.map = None
        self.vehicle = None
        self.sensors = {}
        self.collision_detected = False

        # 用于临时缓存激光雷达点云回调数据的缓冲区
        self._lidar_points = np.zeros((0, 3), dtype=np.float32)

        # 背景交通流实体引用列表
        self.background_vehicles: List = []
        self.walkers: List = []
        self.walker_controllers: List = []
        self.traffic_manager = None

        # 控制平滑状态（指数移动平均）
        self._smooth_throttle = 0.3
        self._smooth_brake = 0.0
        self._smooth_steer = 0.0
        self._smooth_alpha = 0.3  # 平滑系数，越小越平滑

        # 场景生命周期定义
        self.start_point = None
        self.goal_point = None
        self.max_steps = self.scenario_config.get('max_steps', 500)
        self.current_step = 0

        # 获取奖励系数配置
        self.reward_cfg = self.scenario_config.get('reward', {})

    def _connect_carla(self):
        """
        连接至仿真服务器并配置同步机制。
        """
        self.client = carla.Client(
            self.config['carla']['host'],
            self.config['carla']['port']
        )
        self.client.set_timeout(self.config['carla']['timeout'])
        self.world = self.client.get_world()
        self.map = self.world.get_map()

        # 配置仿真服务器运行在同步模式下，确保每帧算法解算与仿真物理引擎严格对齐，不发生时间丢失
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05  # 设置固定时间间隔为 0.05 秒 (20 FPS 频率)
        self.world.apply_settings(settings)

        # 强制将所有红绿灯设置为绿灯并冻结状态，防止主车或背景车卡死在路口
        for actor in self.world.get_actors().filter('traffic.traffic_light*'):
            actor.set_state(carla.TrafficLightState.Green)
            actor.freeze(True)

    def _spawn_vehicle(self):
        """
        在地图中生成用于测试和操纵的主测试车。
        """
        blueprint_library = self.world.get_blueprint_library()
        vehicle_bp = blueprint_library.find(self.config['vehicle']['model'])

        spawn_points = self.map.get_spawn_points()
        spawn_idx = self.config['vehicle']['spawn_point']
        spawn_point = spawn_points[spawn_idx % len(spawn_points)]

        self.vehicle = self.world.try_spawn_actor(vehicle_bp, spawn_point)
        
        # 若指定刷车点冲突，轮询可用点强行刷新，确保流程畅通不闪退
        if self.vehicle is None:
            for sp in spawn_points:
                self.vehicle = self.world.try_spawn_actor(vehicle_bp, sp)
                if self.vehicle is not None:
                    spawn_point = sp
                    break

        if self.vehicle is None:
            raise RuntimeError("【环境重置错误】无法在地图上的任何可用刷新点生成主测试车。")

        self.start_point = spawn_point.location

        # 随机挑选一个相距一定距离的刷车点作为目标导航终点
        goal_idx = (spawn_idx + np.random.randint(1, len(spawn_points))) % len(spawn_points)
        self.goal_point = spawn_points[goal_idx].location

    def _setup_sensors(self):
        """
        生成摄像头、激光雷达和碰撞检测仪并绑定异步接收回调。
        """
        blueprint_library = self.world.get_blueprint_library()

        # 1. 挂载相机传感器
        camera_bp = blueprint_library.find('sensor.camera.rgb')
        camera_bp.set_attribute('image_size_x', str(self.config['sensors']['camera']['width']))
        camera_bp.set_attribute('image_size_y', str(self.config['sensors']['camera']['height']))
        camera_bp.set_attribute('fov', str(self.config['sensors']['camera']['fov']))

        camera_transform = carla.Transform(
            carla.Location(*self.config['sensors']['camera']['position'])
        )
        self.sensors['camera'] = self.world.spawn_actor(
            camera_bp, camera_transform, attach_to=self.vehicle
        )

        # 2. 挂载三维激光雷达并注册点云解析回调函数
        lidar_bp = blueprint_library.find('sensor.lidar.ray_cast')
        lidar_bp.set_attribute('channels', str(self.config['sensors']['lidar']['channels']))
        lidar_bp.set_attribute('range', str(self.config['sensors']['lidar']['range']))
        lidar_bp.set_attribute('points_per_second', str(self.config['sensors']['lidar']['points_per_second']))
        lidar_bp.set_attribute('rotation_frequency', str(self.config['sensors']['lidar']['rotation_frequency']))

        lidar_transform = carla.Transform(
            carla.Location(*self.config['sensors']['lidar']['position'])
        )
        self.sensors['lidar'] = self.world.spawn_actor(
            lidar_bp, lidar_transform, attach_to=self.vehicle
        )
        # 绑定回调
        self.sensors['lidar'].listen(self._on_lidar_data)

        # 3. 挂载碰撞传感器，检测是否发生撞墙或撞车
        collision_bp = blueprint_library.find('sensor.other.collision')
        self.sensors['collision'] = self.world.spawn_actor(
            collision_bp, carla.Transform(), attach_to=self.vehicle
        )
        self.sensors['collision'].listen(self._on_collision)

    def _setup_traffic(self):
        """
        生成背景交通车辆与随机行人，营造真实交通场景。
        车辆由 Traffic Manager 控制自动驾驶，行人由 AI 控制器驱动随机行走。
        支持失败重试，最多尝试 3 轮，每轮递减生成数量。
        """
        blueprint_library = self.world.get_blueprint_library()
        spawn_points = self.map.get_spawn_points()

        # 获取场景配置中的交通流数量参数
        traffic_cfg = self.scenario_config.get('scenarios', {}).get('urban', {}).get('traffic', {})
        num_vehicles = traffic_cfg.get('num_vehicles', 0)
        num_walkers = traffic_cfg.get('num_walkers', 0)

        if getattr(self, '_traffic_spawned', False):
            return

        if num_vehicles == 0 and num_walkers == 0:
            return

        # 初始化交通管理器
        try:
            self.traffic_manager = self.client.get_trafficmanager(TM_PORT)
            self.traffic_manager.set_synchronous_mode(True)
            # 让背景车开慢一点，别太快把主车秒了
            if hasattr(self.traffic_manager, 'global_percentage_speed_difference'):
                self.traffic_manager.global_percentage_speed_difference(60.0)
        except Exception as e:
            print(f"【交通管理器】初始化失败: {e}，将在无 TM 模式下生成背景车")
            self.traffic_manager = None

        # ---------- 生成背景车辆（支持重试） ----------
        if num_vehicles > 0:
            # 排除主车所在生成点，防止背景车与主车重叠导致瞬间碰撞
            ego_loc = self.vehicle.get_location()
            available_spawn_points = [
                sp for sp in spawn_points
                if sp.location.distance(ego_loc) > 15.0
            ]
            if len(available_spawn_points) < num_vehicles:
                available_spawn_points = spawn_points  # 降级：不够就用全部

            all_bps = blueprint_library.filter('vehicle.*')
            vehicle_bps = []
            for bp in all_bps:
                if bp.has_attribute('number_of_wheels') and bp.get_attribute('number_of_wheels').as_int() == 4:
                    exclude_keys = ['carlacola', 'firetruck', 'european_hgv', 'ambulance', 'jeep']
                    if not any(k in bp.id for k in exclude_keys):
                        vehicle_bps.append(bp)

            if not vehicle_bps:
                print("【交通流】未找到可用的车辆蓝图")
            else:
                max_retries = 3
                for attempt in range(max_retries):
                    target = num_vehicles - attempt * 5  # 每轮减少 5 辆
                    if target <= 0:
                        break
                    spawned_count = 0
                    for i in range(target):
                        bp = random.choice(vehicle_bps)
                        sp = available_spawn_points[random.randint(0, len(available_spawn_points) - 1)]
                        try:
                            v = self.world.try_spawn_actor(bp, sp)
                            if v is not None:
                                # 先不开启自动驾驶，等主车稳定后再放行
                                self.background_vehicles.append(v)
                                spawned_count += 1
                        except Exception:
                            continue
                    if spawned_count > 0:
                        print(f"【交通流】第 {attempt+1} 轮: 成功生成 {spawned_count}/{target} 辆背景车")
                        break
                    else:
                        print(f"【交通流】第 {attempt+1} 轮: 生成失败，减少数量重试...")

        # ---------- 生成随机行人（支持重试） ----------
        if num_walkers > 0:
            walker_bps = blueprint_library.filter('walker.pedestrian.*')
            controller_bp = blueprint_library.find('controller.ai.walker')

            max_retries = 3
            for attempt in range(max_retries):
                target = num_walkers - attempt * 3  # 每轮减少 3 个
                if target <= 0:
                    break
                spawned_count = 0
                for i in range(target):
                    spawn_point = carla.Transform()
                    spawn_point.location = self.world.get_random_location_from_navigation()
                    if spawn_point.location is None:
                        continue

                    walker_bp = random.choice(walker_bps)
                    try:
                        walker = self.world.try_spawn_actor(walker_bp, spawn_point)
                        if walker is None:
                            continue

                        controller = self.world.try_spawn_actor(
                            controller_bp, carla.Transform(), attach_to=walker
                        )
                        if controller is None:
                            walker.destroy()
                            continue

                        controller.start()
                        controller.go_to_location(self.world.get_random_location_from_navigation())
                        controller.set_max_speed(1.4)

                        self.walkers.append(walker)
                        self.walker_controllers.append(controller)
                        spawned_count += 1
                    except Exception:
                        continue

                if spawned_count > 0:
                    print(f"【交通流】第 {attempt+1} 轮: 成功生成 {spawned_count}/{target} 个行人")
                    break
                else:
                    print(f"【交通流】第 {attempt+1} 轮: 行人生成失败，减少数量重试...")

        total = len(self.background_vehicles) + len(self.walkers)
        if total > 0:
            print(f"【交通流就绪】背景车: {len(self.background_vehicles)} 辆, 行人: {len(self.walkers)} 个")
            self._traffic_spawned = True
        else:
            print("【交通流警告】本轮未生成任何背景交通实体，场景将为空旷道路")
            self._traffic_spawned = True

    def _start_traffic(self):
        """主车稳定后，放行所有背景车辆和行人开始移动"""
        if self.traffic_manager is not None:
            for v in self.background_vehicles:
                try:
                    v.set_autopilot(True, self.traffic_manager.get_port())
                except Exception:
                    pass

    def _on_lidar_data(self, data):
        """激光雷达点云接收回调"""
        points = np.frombuffer(data.raw_data, dtype=np.float32).reshape(-1, 4)[:, :3]
        self._lidar_points = points

    def _on_collision(self, event):
        """碰撞发生回调"""
        self.collision_detected = True

    def _lidar_to_bev(self, points: np.ndarray) -> np.ndarray:
        """
        激光雷达点云投影映射为多通道俯视鸟瞰图 (BEV Grid)。
        
        Args:
            points: 车载坐标系下的 (N, 3) 形状雷达坐标

        Returns:
            特征图形数组，形状为 (BEV_CHANNELS, BEV_SIZE, BEV_SIZE)
        """
        bev = np.zeros((self.BEV_CHANNELS, self.BEV_SIZE, self.BEV_SIZE), dtype=np.float32)

        if len(points) == 0:
            return bev

        # 1. 过滤包络范围之外的雷达噪点
        mask = (np.abs(points[:, 0]) < self.BEV_RANGE) & (np.abs(points[:, 1]) < self.BEV_RANGE)
        points = points[mask]

        if len(points) == 0:
            return bev

        # 2. 将世界长度映射投影至网格坐标上
        gx = ((points[:, 0] + self.BEV_RANGE) / (2 * self.BEV_RANGE) * self.BEV_SIZE).astype(int)
        gy = ((points[:, 1] + self.BEV_RANGE) / (2 * self.BEV_RANGE) * self.BEV_SIZE).astype(int)

        gx = np.clip(gx, 0, self.BEV_SIZE - 1)
        gy = np.clip(gy, 0, self.BEV_SIZE - 1)

        # 通道 0：障碍物概率图统计
        for i in range(len(points)):
            bev[0, gy[i], gx[i]] += 1.0

        # 正则化幅度
        bev[0] = np.clip(bev[0] / 10.0, 0, 1)

        # 通道 1：高度判定参考平面分布特征 (地面为低高度，高处的为悬空障碍)
        low_mask = points[:, 2] > -1.5
        for i in range(len(points)):
            if low_mask[i]:
                bev[1, gy[i], gx[i]] = 1.0

        # 通道 2：反射强度特征拟合 (这里用近大远小距离倒数拟合)
        distances = np.linalg.norm(points[:, :2], axis=1)
        for i in range(len(points)):
            bev[2, gy[i], gx[i]] = max(bev[2, gy[i], gx[i]], 1.0 - distances[i] / self.BEV_RANGE)

        # 通道 3：终点指向线在主获取观测函数中二次填充
        return bev

    def _get_goal_info(self) -> np.ndarray:
        """
        获取当前主车坐标系下与目标导航终点的几何误差向量。

        Returns:
            [X向局域误差, Y向局域误差, 相对剩余距离, 终点偏航角航向角偏差] 的数组
        """
        if self.goal_point is None:
            return np.zeros(4, dtype=np.float32)

        vehicle_loc = self.vehicle.get_location()
        vehicle_transform = self.vehicle.get_transform()

        # 1. 计算世界系坐标差
        dx_world = self.goal_point.x - vehicle_loc.x
        dy_world = self.goal_point.y - vehicle_loc.y
        distance = np.sqrt(dx_world**2 + dy_world**2)

        # 2. 根据偏航角转换矩阵映射到当前车体坐标系
        yaw = np.radians(vehicle_transform.rotation.yaw)
        dx_local = dx_world * np.cos(yaw) + dy_world * np.sin(yaw)
        dy_local = -dx_world * np.sin(yaw) + dy_world * np.cos(yaw)

        angle = np.arctan2(dy_local, dx_local)

        return np.array([dx_local, dy_local, distance, angle], dtype=np.float32)

    def _get_observation(self) -> np.ndarray:
        """
        装配拼装当前帧环境状态观测矢量特征。

        Returns:
            NumPy 一维状态向量: [BEV网格展平特征, 线速度向量(3), 终点距离角度(4)]
        """
        # 主车已销毁，返回全零观测
        if self.vehicle is None or not self.vehicle.is_alive:
            return np.zeros(self.state_dim, dtype=np.float32)

        # 线速度
        velocity = self.vehicle.get_velocity()
        vel_array = np.array([velocity.x, velocity.y, velocity.z], dtype=np.float32)

        # BEV 网格特征
        bev = self._lidar_to_bev(self._lidar_points)

        # 目标相对信息
        goal_info = self._get_goal_info()

        # 在 BEV 图像的通道 3 中绘制目标的指向方向
        if self.goal_point is not None:
            goal_info_arr = self._get_goal_info()
            dx, dy = goal_info_arr[0], goal_info_arr[1]
            gx = int(np.clip((dx + self.BEV_RANGE) / (2 * self.BEV_RANGE) * self.BEV_SIZE, 0, self.BEV_SIZE - 1))
            gy = int(np.clip((dy + self.BEV_RANGE) / (2 * self.BEV_RANGE) * self.BEV_SIZE, 0, self.BEV_SIZE - 1))
            bev[3, gy, gx] = 1.0
            for d in range(-2, 3):
                for e in range(-2, 3):
                    r, c = gy + d, gx + e
                    if 0 <= r < self.BEV_SIZE and 0 <= c < self.BEV_SIZE:
                        bev[3, r, c] = max(bev[3, r, c], 0.5)

        # 特征扁平化级联拼接
        flat_state = np.concatenate([
            bev.flatten(),
            vel_array,
            goal_info
        ])

        return flat_state.astype(np.float32)

    def _clear_world(self):
        """清理 CARLA 世界中所有残留的车辆和行人（上次运行遗留的垃圾）"""
        if self.world is None:
            return
        try:
            actors = self.world.get_actors()
            # 销毁所有残留车辆
            for vehicle in actors.filter('vehicle.*'):
                try:
                    vehicle.destroy()
                except Exception:
                    pass
            # 销毁所有残留行人控制器和行人
            for controller in actors.filter('controller.ai.walker'):
                try:
                    controller.stop()
                    controller.destroy()
                except Exception:
                    pass
            for walker in actors.filter('walker.*'):
                try:
                    walker.destroy()
                except Exception:
                    pass
        except Exception:
            pass

    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict]:
        """
        强化学习回合重置接口。
        """
        super().reset(seed=seed)

        # 1. 连接 CARLA（只连一次）
        self._connect_carla()

        # 2. 首次重置时清理世界里所有残留实体
        if not hasattr(self, '_world_cleared'):
            self._clear_world()
            self._world_cleared = True

        # 3. 清理本轮已有的实例
        self._cleanup()

        # 4. 生成一切
        self._spawn_vehicle()
        self._setup_sensors()
        self._setup_traffic()

        self.current_step = 0
        self.collision_detected = False
        self._lidar_points = np.zeros((0, 3), dtype=np.float32)
        self._smooth_throttle = 0.3
        self._smooth_brake = 0.0
        self._smooth_steer = 0.0

        # 5. 前滚等稳定
        for _ in range(10):
            self.world.tick()

        # 6. 放行背景车
        self._start_traffic()

        # 7. 检查主车是否还活着
        if self.vehicle is None or not self.vehicle.is_alive:
            print("【警告】主车被撞毁，重新生成...")
            return self.reset(seed=seed, options=options)

        # 8. 更新 Spectator 视角
        try:
            spectator = self.world.get_spectator()
            transform = self.vehicle.get_transform()
            yaw = np.radians(transform.rotation.yaw)
            camera_location = transform.location + carla.Location(
                x=-12 * np.cos(yaw),
                y=-12 * np.sin(yaw),
                z=4.5
            )
            spectator.set_transform(carla.Transform(
                camera_location,
                carla.Rotation(pitch=-18, yaw=transform.rotation.yaw)
            ))
        except Exception:
            pass

        obs = self._get_observation()
        info = {
            'start_point': self.start_point,
            'goal_point': self.goal_point,
            'step': 0
        }

        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        执行单步动作输入，推进环境进行一帧的解算。
        """
        self.current_step += 1

        # 主车已被 CARLA 物理引擎销毁，直接返回终止态
        if self.vehicle is None or not self.vehicle.is_alive:
            obs = self._get_observation()
            return obs, -500.0, True, False, {'collision': True, 'reached_goal': False, 'step': self.current_step}

        # 1. 离散动作为真实控制量的映射，加指数平滑防抖
        target_throttle, target_brake, target_steer = self.ACTION_MAP.get(action, (0.3, 0.0, 0.0))
        a = self._smooth_alpha
        
        # 强制油门和刹车互斥
        if target_throttle > 0:
            self._smooth_brake = 0.0
        if target_brake > 0:
            self._smooth_throttle = 0.0
            
        # 将车辆目标限速控制在 5 m/s (18 km/h)，确保安全行驶
        velocity = self.vehicle.get_velocity()
        current_speed = (velocity.x**2 + velocity.y**2)**0.5
        if current_speed > 5.0:
            target_throttle = 0.0
            target_brake = 0.8  
            self._smooth_throttle = 0.0
            
        self._smooth_throttle = a * target_throttle + (1 - a) * self._smooth_throttle
        self._smooth_brake = a * target_brake + (1 - a) * self._smooth_brake
        self._smooth_steer = a * target_steer + (1 - a) * self._smooth_steer

        # 动作映射值 5 对应为启用 CARLA 官方 TrafficManager 接管控制模式
        if action == 5:
            if self.traffic_manager is not None:
                self.vehicle.set_autopilot(True, self.traffic_manager.get_port())
                self.traffic_manager.ignore_lights_percentage(self.vehicle, 100)
        else:
            self.vehicle.set_autopilot(False, TM_PORT)
            control = carla.VehicleControl(
                throttle=self._smooth_throttle,
                brake=self._smooth_brake,
                steer=self._smooth_steer
            )
            self.vehicle.apply_control(control)

        # 2. 推进物理引擎步进计算一帧
        self.world.tick()

        # 实时让 Spectator 摄像机跟随主车 (第三人称视角)
        try:
            spectator = self.world.get_spectator()
            transform = self.vehicle.get_transform()
            yaw = np.radians(transform.rotation.yaw)
            camera_location = transform.location + carla.Location(
                x=-12 * np.cos(yaw),
                y=-12 * np.sin(yaw),
                z=4.5
            )
            spectator.set_transform(carla.Transform(
                camera_location,
                carla.Rotation(pitch=-18, yaw=transform.rotation.yaw)
            ))
        except Exception:
            pass

        # 3. 采集更新观测特征、计算动作反馈奖惩值 (Reward)
        obs = self._get_observation()
        reward = self._calculate_reward(obs)

        # 4. 判断终止态
        terminated = self.collision_detected
        reached_goal = self._check_goal_reached()
        if reached_goal:
            terminated = True
            reward += self.reward_cfg.get('reached_goal', 1000)

        # 回合截断判断
        truncated = self.current_step >= self.max_steps

        info = {
            'step': self.current_step,
            'collision': self.collision_detected,
            'reached_goal': reached_goal,
            'goal_distance': self._get_goal_info()[2] if self.goal_point else 0.0
        }

        return obs, reward, terminated, truncated, info

    def _calculate_reward(self, obs: np.ndarray) -> float:
        """
        强化学习反馈奖励解算函数。
        针对"保守策略陷阱"(车辆怠速不动)做了专项优化：
        - 大幅加重怠速惩罚，杜绝"站着不动反而得分高"的策略漏洞
        - 降低碰撞惩罚幅度，让智能体敢于尝试前进
        - 增加靠近终点的正向激励，鼓励主动驶向目标
        """
        # 主车已销毁，直接返回死亡惩罚
        if self.vehicle is None or not self.vehicle.is_alive:
            return -500.0

        reward = 0.0
        reward_cfg = self.reward_cfg

        # 获取当前车速
        velocity = self.vehicle.get_velocity()
        speed = np.sqrt(velocity.x**2 + velocity.y**2)

        # 发生碰撞，施以死亡负值惩罚，并直接返回
        if self.collision_detected:
            reward += reward_cfg.get('collision', -500) * 0.4  # 降低碰撞惩罚至 -200，鼓励探索
            return reward

        # 1. 怠速严惩项：车速低于 1 m/s 时每步扣 3 分，彻底杜绝"站着不动"的策略
        if speed < 1.0:
            reward -= 3.0

        # 2. 终点距离反比奖惩项 (驱使车越来越靠拢终点，加大权重)
        goal_info = self._get_goal_info()
        distance = goal_info[2]
        reward += 5.0 / (distance + 1.0)

        # 3. 合理车速奖惩项 (鼓励以中等平稳车速前行)
        target_speed = 8.0
        speed_diff = abs(speed - target_speed)
        reward += reward_cfg.get('speed_bonus', 0.1) * max(0, target_speed - speed_diff)

        # 4. 车道居中偏差惩罚项
        vehicle_loc = self.vehicle.get_location()
        waypoint = self.map.get_waypoint(vehicle_loc, project_to_road=True)
        if waypoint:
            lane_center = waypoint.transform.location
            lane_dist = np.sqrt(
                (vehicle_loc.x - lane_center.x)**2 +
                (vehicle_loc.y - lane_center.y)**2
            )
            if lane_dist > 1.5:  # 偏差超过 1.5 米代表越线压线，施加惩罚
                reward += reward_cfg.get('lane_penalty', -10) * (lane_dist / 3.0)

        # 5. 平顺度维持奖惩
        reward += reward_cfg.get('smoothness_bonus', 0.05)

        # 时间惩罚：每过一步扣 0.1 分，激励以最短路径最高效率到达
        reward -= 0.1

        return reward

    def _check_goal_reached(self) -> bool:
        """判断是否顺利抵达终点判定圆圈范围"""
        if self.goal_point is None:
            return False
        vehicle_loc = self.vehicle.get_location()
        distance = np.sqrt(
            (vehicle_loc.x - self.goal_point.x)**2 +
            (vehicle_loc.y - self.goal_point.y)**2
        )
        return distance < 3.0  # 3 米内判定为成功到达

    def _cleanup(self, destroy_traffic=False):
        """彻底清理场景并还原系统配置"""
        # 先销毁挂接的传感器（主车可能已被 CARLA 撞毁，传感器也会失效）
        for sensor in self.sensors.values():
            try:
                sensor.destroy()
            except Exception:
                pass
        self.sensors = {}

        # 仅在明确要求销毁时才清理交通流（训练期间默认保留以加速重置）
        if destroy_traffic:
            # 销毁背景交通车辆
            for v in self.background_vehicles:
                try:
                    v.destroy()
                except Exception:
                    pass
            self.background_vehicles = []

            # 停止并销毁行人 AI 控制器
            for c in self.walker_controllers:
                try:
                    c.stop()
                except Exception:
                    pass
                try:
                    c.destroy()
                except Exception:
                    pass
            self.walker_controllers = []

            # 销毁行人实体
            for w in self.walkers:
                try:
                    w.destroy()
                except Exception:
                    pass
            self.walkers = []

        # 销毁主车（可能已被物理引擎销毁，跳过即可）
        try:
            if self.vehicle is not None:
                self.vehicle.destroy()
        except Exception:
            pass
        self.vehicle = None

        # 将仿真器模式由训练同步重设还原为正常的异步推进，防止进程阻塞
        if self.world is not None:
            try:
                settings = self.world.get_settings()
                settings.synchronous_mode = False
                self.world.apply_settings(settings)
            except Exception:
                pass

    def close(self):
        """关闭环境并重置销毁"""
        self._cleanup(destroy_traffic=True)
