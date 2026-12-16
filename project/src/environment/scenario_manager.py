"""
CARLA 仿真测试场景管理器
支持加载不同的驾驶场景配置，设置天气参数，生成静态障碍物以及生成动态行人流。
"""
import yaml
from src.utils.carla_utils import carla
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class Scenario:
    """
    场景参数配置属性数据类。
    定义一个具体场景所必须的天气、路网障碍、行人和红绿灯配置。
    """
    name: str             # 场景名称描述
    map_name: str         # 关卡地图名称 (TownXX)
    weather: str          # 初始天气参数配置
    obstacles: bool       # 是否生成静态路障
    pedestrians: bool     # 是否生成随机穿行行人
    traffic_lights: bool  # 是否启用红绿灯机制


class ScenarioManager:
    """
    仿真驾驶测试场景的管理与载入器。
    用于解析 scenario_config.yaml 并执行具体场景环境部署。
    """

    def __init__(self, config_path: str = 'config/scenario_config.yaml'):
        """
        初始化场景管理器。

        Args:
            config_path: 场景配置文件的相对路径
        """
        self.config_path = config_path
        self.config = self._load_config()
        self.scenarios = self._parse_scenarios()

    def _load_config(self) -> dict:
        """加载 YAML 场景配置文件"""
        with open(self.config_path, 'r') as f:
            return yaml.safe_load(f)

    def _parse_scenarios(self) -> Dict[str, Scenario]:
        """解析并装配配置文件中的各个预定义场景"""
        scenarios = {}
        for name, params in self.config.get('scenarios', {}).items():
            scenarios[name] = Scenario(
                name=params['name'],
                map_name=params['map'],
                weather=params['weather'][0],
                obstacles=params['obstacles'],
                pedestrians=params['pedestrians'],
                traffic_lights=params['traffic_lights']
            )
        return scenarios

    def get_scenario(self, name: str) -> Optional[Scenario]:
        """根据场景名称获取 Scenario 配置对象"""
        return self.scenarios.get(name)

    def list_scenarios(self) -> List[str]:
        """返回所有支持加载的场景列表"""
        return list(self.scenarios.keys())

    def load_scenario(self, scenario: Scenario, world: carla.World) -> Dict:
        """
        将指定的场景配置加载并渲染到当前 CARLA 仿真世界中。

        Args:
            scenario: 待加载的场景对象实例
            world: 当前的 CARLA World 句柄

        Returns:
            加载生成的 Actors (障碍物与行人) 字典句柄列表
        """
        # 1. 指引 client 载入对应的 Town 关卡地图
        self.client = world.get_client()
        self.client.load_world(scenario.map_name)
        world = self.client.get_world()

        # 2. 调节光照与天气参数
        weather = self._get_weather(scenario.weather)
        world.set_weather(weather)

        # 3. 如果开启了障碍物配置，生成路障
        obstacles = []
        if scenario.obstacles:
            obstacles = self._spawn_obstacles(world)

        # 4. 如果开启了行人配置，生成行人
        pedestrians = []
        if scenario.pedestrians:
            pedestrians = self._spawn_pedestrians(world)

        return {
            'obstacles': obstacles,
            'pedestrians': pedestrians
        }

    def _get_weather(self, weather_name: str) -> carla.WeatherParameters:
        """天气关键字与 CARLA 底层天气模型映射"""
        weather_map = {
            'ClearNoon': carla.WeatherParameters.ClearNoon,
            'WetNoon': carla.WeatherParameters.WetNoon,
            'HardRainNoon': carla.WeatherParameters.HardRainNoon,
            'ClearSunset': carla.WeatherParameters.ClearSunset,
            'WetSunset': carla.WeatherParameters.WetSunset,
        }
        return weather_map.get(weather_name, carla.WeatherParameters.ClearNoon)

    def _spawn_obstacles(self, world: carla.World,
                          num_obstacles: int = 5) -> List[carla.Actor]:
        """在地图生成点附近生成静态路障 (路障、反光桶等)"""
        obstacles = []
        blueprint_library = world.get_blueprint_library()
        spawn_points = world.get_map().get_spawn_points()

        # 候选静态模型蓝图
        obstacle_blueprints = [
            blueprint_library.find('static.prop.streetbarrier'),
            blueprint_library.find('static.prop.warningconstruction'),
            blueprint_library.find('static.prop.warningaccident'),
        ]

        # 隔断点均匀排布路障
        for i in range(min(num_obstacles, len(spawn_points))):
            bp = obstacle_blueprints[i % len(obstacle_blueprints)]
            spawn_point = spawn_points[i * 5 % len(spawn_points)]

            try:
                obstacle = world.spawn_actor(bp, spawn_point)
                obstacles.append(obstacle)
            except RuntimeError:
                continue

        return obstacles

    def _spawn_pedestrians(self, world: carla.World,
                            num_pedestrians: int = 10) -> List[carla.Actor]:
        """在导航网格中随机生成步行行人"""
        pedestrians = []
        blueprint_library = world.get_blueprint_library()
        spawn_points = world.get_map().get_spawn_points()

        walker_blueprints = blueprint_library.filter('walker.pedestrian.*')

        for i in range(min(num_pedestrians, len(spawn_points) * 2)):
            bp = walker_blueprints[i % len(walker_blueprints)]

            # 随机从导航网格中拾取行人安全步行坐标
            spawn_point = carla.Transform()
            spawn_point.location = world.get_random_location_from_navigation()

            if spawn_point.location:
                try:
                    walker = world.spawn_actor(bp, spawn_point)
                    pedestrians.append(walker)
                except RuntimeError:
                    continue

        return pedestrians

    def create_custom_scenario(self, obstacles: List[Tuple[float, float, float]],
                               world: carla.World) -> List[carla.Actor]:
        """
        根据指定的具体 3D 物理位置坐标创建并生成自定义静态路障。

        Args:
            obstacles: 由 (x, y, z) 坐标元组组成的列表
            world: CARLA 世界

        Returns:
            生成的静态路障 Actors 列表
        """
        spawned = []
        blueprint_library = world.get_blueprint_library()
        obstacle_bp = blueprint_library.find('static.prop.streetbarrier')

        for x, y, z in obstacles:
            transform = carla.Transform(
                carla.Location(x=x, y=y, z=z)
            )
            try:
                obstacle = world.spawn_actor(obstacle_bp, transform)
                spawned.append(obstacle)
            except RuntimeError:
                continue

        return spawned

    def cleanup(self, actors: List[carla.Actor]):
        """销毁在场景管理器中动态生成的 Actors"""
        for actor in actors:
            if actor.is_alive:
                actor.destroy()
