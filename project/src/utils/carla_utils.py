"""
CARLA 仿真器通用工具函数库 (封装连接、导入和实体查询等高频操作)
"""
import sys
import os
import time

# 导入统一配置中心
from src.config import CARLA_EGG_PATH, CARLA_HOST, CARLA_PORT

def import_carla():
    """
    动态检测并导入 CARLA 库。
    会自动将配置文件中指定的 .egg 文件路径添加进 Python 寻包路径。
    """
    if os.path.exists(CARLA_EGG_PATH):
        if CARLA_EGG_PATH not in sys.path:
            sys.path.append(CARLA_EGG_PATH)
    else:
        print(f"【警告】未在指定路径找到 CARLA 的 egg 库文件: {CARLA_EGG_PATH}")
        print("请检查您的 CARLA 安装路径以及 src/config.py 中的配置。")
        
    try:
        import carla
        return carla
    except ImportError:
        print("【错误】无法成功导入 CARLA 库。请确认当前 Python 环境已正确安装 CARLA 相关依赖。")
        sys.exit(1)

# 执行导入，获取 carla 模块引用
carla = import_carla()

def connect_to_carla(host=CARLA_HOST, port=CARLA_PORT, timeout=10.0, retry_forever=False):
    """
    连接到本地或指定的 CARLA 仿真服务器。
    
    Args:
        host: CARLA 服务器 IP 地址
        port: CARLA 服务器通信端口号
        timeout: 单次连接超时时长 (秒)
        retry_forever: 当连接失败时，是否无限循环重试
        
    Returns:
        client: 连接成功的 carla.Client 对象实例
        world: 当前仿真的 carla.World 对象实例
    """
    print(f"正在建立与 CARLA 服务器的连接 ({host}:{port})...")
    client = None
    world = None
    
    while True:
        try:
            client = carla.Client(host, port)
            client.set_timeout(timeout)
            world = client.get_world()
            # 尝试调用一次 API 确保连接切实畅通
            world.get_map()
            print("连接成功！")
            return client, world
        except Exception as e:
            if not retry_forever:
                print(f"【连接失败】无法连接至仿真器: {e}")
                raise e
            print("正在等待 CARLA 仿真服务器启动中... 2 秒后重试连接...")
            time.sleep(2.0)

def find_ego_vehicle(world):
    """
    在当前仿真世界中自动检索需要被追踪和接管的主车 (Ego Vehicle)。
    优先检索 Tesla Model 3，若无则返回当前世界中的任意第一辆车。
    
    Args:
        world: 当前的 carla.World 对象实例
        
    Returns:
        vehicle: 成功匹配的主车 carla.Actor 车辆实例，若无则返回 None
    """
    actors = world.get_actors()
    vehicles = actors.filter('vehicle.*')
    if not vehicles:
        return None
        
    # 优先匹配特斯拉 Model 3 (simulation.py 默认生成的测试车型)
    for v in vehicles:
        if 'tesla.model3' in v.type_id:
            return v
            
    # 备选方案：直接返回场景中找到的第一辆车
    return vehicles[0]
