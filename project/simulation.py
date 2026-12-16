"""
主车测试仿真环境：主车生成 + 背景车辆流 + 随机行人 (重构中文版)
"""
import sys
import os
import time
import random
import argparse
import numpy as np

# 导入配置中心与 CARLA 工具集
from src.config import CARLA_HOST, CARLA_PORT, TM_PORT
from src.utils.carla_utils import carla, connect_to_carla

def main():
    # 1. 命令行参数解析
    parser = argparse.ArgumentParser(description="基于 CARLA 平台的主车决策系统仿真与交通流环境管理")
    parser.add_argument('--view', type=str, default='thirdperson', choices=['topdown', 'thirdperson', 'hood', 'free'],
                        help="Spectator 相机视角模式: 'topdown'(俯视), 'thirdperson'(第三人称), 'hood'(车前盖), 'free'(自由控制)")
    parser.add_argument('--no-lights', action='store_true', help="禁用红绿灯 (全部常绿)")
    parser.add_argument('--light-time', type=float, default=None, help="设置红绿灯周期 (秒)")
    parser.add_argument('--spawn', type=int, default=12, help="主车初始刷新的生成点索引")
    parser.add_argument('--autopilot', action='store_true', help="启动时主车是否默认开启自动驾驶")
    args = parser.parse_args()
    view_mode = args.view

    # 2. 连接到 CARLA 仿真服务器
    client, world = connect_to_carla(host=CARLA_HOST, port=CARLA_PORT, timeout=10.0, retry_forever=True)
    blueprint_library = world.get_blueprint_library()

    # 3. 初始化交通管理器 (Traffic Manager)
    print(f"正在配置交通管理器 (端口: {TM_PORT})...")
    traffic_manager = client.get_trafficmanager(TM_PORT)

    # 4. 配置交通灯时间与状态
    traffic_lights = world.get_actors().filter('traffic.traffic_light')
    if args.no_lights:
        print(f"全局常绿模式：已将当前世界中 {len(traffic_lights)} 个红绿灯永久冻结为绿灯。")
        for tl in traffic_lights:
            tl.set_state(carla.TrafficLightState.Green)
            tl.freeze(True)
    elif args.light_time is not None:
        print(f"正在将所有 {len(traffic_lights)} 个红绿灯的亮灯间隔设定为 {args.light_time} 秒。")
        for tl in traffic_lights:
            tl.set_green_time(args.light_time)
            tl.set_red_time(args.light_time)
            tl.set_yellow_time(2.0)

    # 5. 生成测试主车 (Ego Vehicle)
    vehicle_bp = blueprint_library.find('vehicle.tesla.model3')
    spawn_points = world.get_map().get_spawn_points()
    spawn_idx = args.spawn
    
    if spawn_idx < 0 or spawn_idx >= len(spawn_points):
        print(f"【生成点警告】索引 {spawn_idx} 超出范围，默认降级为 12。")
        spawn_idx = 12

    print(f"正在尝试在生成点 spawn_points[{spawn_idx}] 处生成主测试车...")
    vehicle = None
    try:
        vehicle = world.spawn_actor(vehicle_bp, spawn_points[spawn_idx])
        print(f"主控演示车辆生成成功！")
    except RuntimeError as e:
        print(f"在指定点生成失败 ({e})，正在搜寻空闲生成点...")
        # 从预设的安全位置列表里轮询可用点
        for fallback_idx in [12, 0, 1, 10, 20, 30, 40, 50]:
            if fallback_idx == spawn_idx:
                continue
            try:
                vehicle = world.spawn_actor(vehicle_bp, spawn_points[fallback_idx])
                print(f"主车已成功改在备选点 spawn_points[{fallback_idx}] 生成！")
                break
            except RuntimeError:
                continue

    if vehicle is None:
        print("【错误】无法在任何预设位置生成主车，仿真被迫中止！")
        sys.exit(1)

    # 6. 配置主车的自动驾驶状态
    if args.autopilot:
        print("主车初始化为【自动驾驶模式】。")
        vehicle.set_autopilot(True, traffic_manager.get_port())
    else:
        print("主车已初始化为【手动操纵接管/等待地图传送模式】。")
        vehicle.set_autopilot(False, TM_PORT)

    # 7. 立即将 Spectator 摄像机视角对准主车
    print("正在调整主摄像机视角对齐主车...")
    try:
        spectator = world.get_spectator()
        vehicle_transform = vehicle.get_transform()
        yaw = np.radians(vehicle_transform.rotation.yaw)
        # 初始化定位至车后方 15m，上方 5.5m， pitch -18 俯视
        follow_loc = vehicle_transform.location + carla.Location(
            x=-15 * np.cos(yaw),
            y=-15 * np.sin(yaw),
            z=5.5
        )
        spectator.set_transform(carla.Transform(
            follow_loc,
            carla.Rotation(pitch=-18, yaw=vehicle_transform.rotation.yaw)
        ))
        print("摄像机视角绑定成功！")
    except Exception as e:
        print(f"【相机绑定提示】初始化相机位置失败: {e}")

    # 8. 生成随机行人流 (Walkers)
    print("正在生成随机行人流网...")
    walker_blueprints = blueprint_library.filter('walker.pedestrian.*')
    walkers = []
    walker_controllers = []

    for i in range(6):
        # 随机分配行人网格位置
        spawn_point = carla.Transform()
        spawn_point.location = world.get_random_location_from_navigation()
        if spawn_point.location is None:
            continue

        walker_bp = random.choice(walker_blueprints)
        try:
            walker = world.spawn_actor(walker_bp, spawn_point)
            
            # 绑定 AI 控制器以驱动行人行走
            controller_bp = blueprint_library.find('controller.ai.walker')
            controller = world.spawn_actor(controller_bp, carla.Transform(), attach_to=walker)
            controller.start()
            controller.go_to_location(world.get_random_location_from_navigation())
            controller.set_max_speed(1.4)  # 设定步行为常规人速
            
            walkers.append(walker)
            walker_controllers.append(controller)
        except RuntimeError:
            if 'walker' in locals() and walker.is_alive:
                walker.destroy()
            continue

    print(f"已成功加载 {len(walkers)} 个活跃的行人实体")

    # 9. 生成随机四轮汽车背景交通流 (Background Vehicles)
    print("正在生成背景交通车辆...")
    all_bps = blueprint_library.filter('vehicle.*')
    vehicle_bps = []
    
    # 筛选去除货车、紧急车等易产生路口拥堵和阻碍的车型
    for bp in all_bps:
        if bp.has_attribute('number_of_wheels') and bp.get_attribute('number_of_wheels').as_int() == 4:
            exclude_keys = ['carlacola', 'firetruck', 'european_hgv', 'ambulance', 'jeep']
            if not any(k in bp.id for k in exclude_keys):
                vehicle_bps.append(bp)

    other_vehicles = []
    for i in range(12):
        bp = random.choice(vehicle_bps)
        sp = spawn_points[random.randint(0, len(spawn_points) - 1)]
        try:
            v = world.spawn_actor(bp, sp)
            v.set_autopilot(True, traffic_manager.get_port())
            other_vehicles.append(v)
        except RuntimeError:
            continue

    print(f"已成功加载 {len(other_vehicles)} 辆背景演示车辆")

    # 10. 进入仿真更新主循环
    print(f"\n[主仿真演示系统已就绪] 正在运行演示程序...")
    print("提示：您可以随时通过小地图传送、键盘接管驾驶，或者按 P 键切换自动驾驶模式。")
    print("按 Ctrl+C 可一键安全退出并自动回收仿真场景资源\n")

    try:
        fps = 30
        i = 0
        while True:
            time.sleep(1.0 / fps)
            i += 1

            # 获取主车的当前位置
            try:
                loc = vehicle.get_location()
            except Exception:
                # 若主车中途被手动删除，则提前退出
                break

            # 11. 根据视角选择，高频更新 Spectator 摄像机位置
            if view_mode == 'topdown':
                # 鸟瞰俯视视角 (固定 pitch=-90)
                spectator.set_transform(carla.Transform(
                    carla.Location(x=loc.x, y=loc.y, z=loc.z + 45),
                    carla.Rotation(pitch=-90)
                ))
            elif view_mode == 'thirdperson':
                # 第三人称跟车视角 (平滑锁定在车后上方)
                v_trans = vehicle.get_transform()
                yaw_rad = np.radians(v_trans.rotation.yaw)
                follow_loc = v_trans.location + carla.Location(
                    x=-15 * np.cos(yaw_rad),
                    y=-15 * np.sin(yaw_rad),
                    z=5.5
                )
                spectator.set_transform(carla.Transform(
                    follow_loc,
                    carla.Rotation(pitch=-18, yaw=v_trans.rotation.yaw)
                ))
            elif view_mode == 'hood':
                # 车前盖第一人称视角
                v_trans = vehicle.get_transform()
                yaw_rad = np.radians(v_trans.rotation.yaw)
                hood_loc = v_trans.location + carla.Location(
                    x=2.2 * np.cos(yaw_rad),
                    y=2.2 * np.sin(yaw_rad),
                    z=1.3
                )
                spectator.set_transform(carla.Transform(
                    hood_loc,
                    carla.Rotation(pitch=-5, yaw=v_trans.rotation.yaw)
                ))
            elif view_mode == 'free':
                # 自由摄像机模式：将视角控制权完全归还给 CARLA Client
                pass

            # 每隔 1 秒在终端打印一次当前主车的状态数据 (可做报告数据参考)
            if i % fps == 0:
                elapsed = i // fps
                v_vel = vehicle.get_velocity()
                speed_kmh = 3.6 * (v_vel.x**2 + v_vel.y**2 + v_vel.z**2) ** 0.5
                print(f"  [{elapsed+1}s] 主车坐标: ({loc.x:.1f}, {loc.y:.1f}) | 时速: {speed_kmh:.1f} km/h | 活跃行人: {len(walkers)} | 背景车: {len(other_vehicles)}")

    except KeyboardInterrupt:
        print("\n用户在终端请求停止仿真。")
    finally:
        # 12. 强力且安全的现场垃圾回收与资源重置
        print("\n正在释放生成的仿真演示实体...")
        
        # 恢复红绿灯的自然控制周期
        for tl in traffic_lights:
            try:
                tl.freeze(False)
            except Exception:
                pass

        # 销毁主控演示车辆
        try:
            vehicle.destroy()
        except Exception:
            pass

        # 销毁背景交通流车辆
        for v in other_vehicles:
            try:
                v.destroy()
            except Exception:
                pass

        # 停止行人控制器并销毁行人实体
        for c in walker_controllers:
            try:
                c.stop()
                c.destroy()
            except Exception:
                pass
                
        for w in walkers:
            try:
                w.destroy()
            except Exception:
                pass

        print("场景所有生成资源已被干净释放。")

if __name__ == "__main__":
    main()

