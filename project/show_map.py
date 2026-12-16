"""
悬浮 2D 导航地图与键盘接管控制器进程 (精简重构中文版)
"""
import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

# 引入项目配置与核心模块工具
from src.config import TM_PORT
from src.config import (
    CARLA_HOST, CARLA_PORT, MAP_WIDTH, MAP_HEIGHT,
    MAP_X_PADDING, MAP_Y_PADDING, THROTTLE_VALUE,
    BRAKE_VALUE, REVERSE_THROTTLE, STEER_VALUE
)
from src.utils.carla_utils import carla, connect_to_carla, find_ego_vehicle
from src.utils.minimap import MinimapHUD
from src.utils.keyboard import GlobalKeyboardController

# 全局变量
g_ego_vehicle = None
g_world = None
g_hud = None

def on_map_click(event):
    """
    点击 2D 地图路网时触发，将主车瞬间传送 (Teleport) 到点击处最近的合法车道上。
    """
    global g_ego_vehicle, g_world, g_hud
    if g_ego_vehicle is None or g_world is None or g_hud is None:
        return
        
    if event.xdata is not None and event.ydata is not None:
        # 获取点击的 2D 笛卡尔坐标 (转回 CARLA 左手系，需把 Y 坐标变负)
        click_x = event.xdata
        click_y = -event.ydata
        
        try:
            # 查找最近的合法的车道参考点 (Waypoint)
            waypoint = g_world.get_map().get_waypoint(carla.Location(x=click_x, y=click_y, z=2.0))
            if waypoint:
                # 抬高 0.5 米生成，以防发生穿透碰撞
                spawn_trans = waypoint.transform
                spawn_trans.location.z += 0.5
                g_ego_vehicle.set_transform(spawn_trans)
                
                # 重置车辆的所有线速度与角速度，使车辆瞬间静止，防止滑行
                g_ego_vehicle.set_target_velocity(carla.Vector3D(0, 0, 0))
                g_ego_vehicle.set_target_angular_velocity(carla.Vector3D(0, 0, 0))
                
                print(f"【传送成功】主车已瞬移至地图坐标点: ({spawn_trans.location.x:.1f}, {spawn_trans.location.y:.1f})")
                
                # 重置小地图行车轨迹，防止画出异常传送斜线
                g_hud.trajectory_x = []
                g_hud.trajectory_y = []
        except Exception as e:
            print(f"【传送失败】执行位置重置时出错: {e}")

def get_carla_window_rect():
    """
    检索 Windows 窗口中名为 CarlaUE4 的主窗口句柄并返回其屏幕坐标。
    """
    if os.name != 'nt':
        return None
    try:
        import ctypes
        from ctypes import wintypes

        EnumWindows = ctypes.windll.user32.EnumWindows
        EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_int, ctypes.c_int)
        GetWindowText = ctypes.windll.user32.GetWindowTextW
        GetWindowTextLength = ctypes.windll.user32.GetWindowTextLengthW
        IsWindowVisible = ctypes.windll.user32.IsWindowVisible

        carla_hwnds = []

        def foreach_window(hwnd, lParam):
            if IsWindowVisible(hwnd):
                length = GetWindowTextLength(hwnd)
                buff = ctypes.create_unicode_buffer(length + 1)
                GetWindowText(hwnd, buff, length + 1)
                title = buff.value
                if "CarlaUE4" in title or "CARLA" in title:
                    carla_hwnds.append(hwnd)
                    return False
            return True

        EnumWindows(EnumWindowsProc(foreach_window), 0)

        if carla_hwnds:
            hwnd = carla_hwnds[0]
            rect = wintypes.RECT()
            ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect))
            return hwnd, rect.left, rect.top, (rect.right - rect.left), (rect.bottom - rect.top)
    except Exception:
        pass
    return None

def align_carla_window():
    """
    如果处于 Windows 系统，自动对齐 CARLA 渲染主画面到屏幕坐标 (50, 50)。
    """
    if os.name != 'nt':
        return
    try:
        import ctypes
        res = get_carla_window_rect()
        if res:
            carla_hwnd, _, _, _, _ = res
            # 使用 SetWindowPos 纯移动坐标 (SWP_NOSIZE = 0x0001)，绝不缩放画面以防止渲染拉伸与裁剪
            ctypes.windll.user32.SetWindowPos(carla_hwnd, 0, 50, 50, 0, 0, 0x0001 | 0x0004 | 0x0010)
            print("已自动将 CARLA 仿真环境窗口对齐至屏幕 (50, 50) 坐标点")
    except Exception as e:
        print(f"【对齐提示】无法自动对齐仿真器窗口: {e}")

def main():
    global g_ego_vehicle, g_world, g_hud
    
    # 1. 建立与仿真服务器的连接
    client, world = connect_to_carla(retry_forever=True)
    g_world = world
    
    # 2. 对齐主窗口并计算小地图贴靠位置
    align_carla_window()
    
    # 计算贴图起始像素偏移量
    x_pos, y_pos = 860, 50  # 默认降级坐标
    res = get_carla_window_rect()
    if res:
        _, left, top, w, h = res
        x_pos = left + w - MAP_WIDTH - MAP_X_PADDING
        y_pos = top + MAP_Y_PADDING
        last_carla_pos = (left, top, w, h)
    else:
        last_carla_pos = None

    # 3. 实例化 2D HUD 绘图组件并绑定交互事件
    hud = MinimapHUD(world, width=MAP_WIDTH, height=MAP_HEIGHT, x_offset=x_pos, y_offset=y_pos, lol_style=True)
    g_hud = hud
    
    hud.fig.canvas.mpl_connect('button_press_event', on_map_click)

    # 4. 初始化键盘状态扫描控制器
    keyboard = GlobalKeyboardController()
    keyboard.register_matplotlib_callbacks(hud.fig)

    print("\n=======================================================")
    # 打印控制指南以支持现场交互演示与系统操纵说明
    print("🎮 【自动驾驶系统手动接管与交互控制指南】")
    print("  ✦ 鼠标双击/点击 [小地图道路] ：主车瞬间重置到点击位置的最近合法车道")
    print("  ✦ 键盘按键 [W/A/S/D 或 ↑/↓/←/→] ：手动操纵主车 (加速、刹车倒车、左右偏向)")
    print("  ✦ 键盘按键 [空格键 Space] ：一键触发电子手刹，紧急驻车")
    print("  ✦ 键盘按键 [P 键] ：一键开启/关闭自动驾驶 (Autopilot)")
    print("=======================================================\n")
    print("[小地图监控守护进程已运行] 等待主车生成...")

    ego_vehicle = None
    last_loc = None
    loop_counter = 0
    autopilot_active = False

    try:
        while True:
            # 泵送 Matplotlib 事件队列，保持界面流畅且不阻塞
            plt.pause(0.01)
            loop_counter += 1

            # 1. 每 10 帧 (约 0.5s) 检索一次主仿真窗口坐标，实现 HUD 窗口的贴片磁力吸附跟随
            if loop_counter % 10 == 0:
                res = get_carla_window_rect()
                if res:
                    _, left, top, w, h = res
                    current_pos = (left, top, w, h)
                    if current_pos != last_carla_pos:
                        x_pos = left + w - MAP_WIDTH - MAP_X_PADDING
                        y_pos = top + MAP_Y_PADDING
                        try:
                            mngr = plt.get_current_fig_manager()
                            if hasattr(mngr.window, 'wm_geometry'):
                                mngr.window.wm_geometry(f"{MAP_WIDTH}x{MAP_HEIGHT}+{x_pos}+{y_pos}")
                        except Exception:
                            pass
                        last_carla_pos = current_pos

            # 2. 轮询检索车辆，若掉线或被销毁则自动重新接入
            if ego_vehicle is None or not ego_vehicle.is_alive:
                ego_vehicle = find_ego_vehicle(world)
                if ego_vehicle is not None:
                    g_ego_vehicle = ego_vehicle
                    print(f"检测到主车上线: {ego_vehicle.type_id} (ID: {ego_vehicle.id})")
                    try:
                        # 主车初始重置为手动驾驶状态
                        autopilot_active = os.environ.get('CARLA_AUTO') == '1'
                        ego_vehicle.set_autopilot(autopilot_active, TM_PORT)
                        print("主车已连接，按 P 切换驾驶模式。")
                    except Exception:
                        pass
                    hud.trajectory_x = []
                    hud.trajectory_y = []
                    last_loc = None
                else:
                    time.sleep(0.1)
                    continue

            # 3. 实时查询全局键盘硬件状态
            keyboard.update_key_states()

            # 4. 判断 P 键触发，在手动与自动驾驶之间一键无缝切换
            if keyboard.check_autopilot_toggle():
                autopilot_active = not autopilot_active
                try:
                    ego_vehicle.set_autopilot(autopilot_active, TM_PORT)
                    print(f"【控制模式切换】当前自动驾驶状态: {'开启 (Autopilot Active)' if autopilot_active else '关闭 (手动操纵接管)'}")
                except Exception as e:
                    print(f"【控制模式切换】执行出错: {e}")

            # 5. 更新地图主车位置 (当主车位移超过 0.3 米时触发重绘，兼顾精度与计算开销)
            try:
                loc = ego_vehicle.get_location()
            except Exception:
                ego_vehicle = None
                g_ego_vehicle = None
                continue

            if last_loc is None or (np.hypot(loc.x - last_loc.x, loc.y - last_loc.y) > 0.3):
                hud.update(loc)
                last_loc = loc

            # 6. 如果未处于自动驾驶，则将当前的键盘按键状态转换为底层的物理控制输入
            if not autopilot_active:
                try:
                    control = carla.VehicleControl()
                    
                    # 纵向控制：加速 (W / ↑)、刹车与倒车 (S / ↓)
                    if keyboard.active_keys['w'] or keyboard.active_keys['up']:
                        control.throttle = THROTTLE_VALUE
                        control.reverse = False
                    elif keyboard.active_keys['s'] or keyboard.active_keys['down']:
                        # 根据当前车速决定执行减速刹车还是执行倒车动作
                        vel = ego_vehicle.get_velocity()
                        speed = (vel.x**2 + vel.y**2 + vel.z**2) ** 0.5
                        if speed < 0.25:
                            control.reverse = True
                            control.throttle = REVERSE_THROTTLE
                            control.brake = 0.0
                        else:
                            control.brake = BRAKE_VALUE
                            control.throttle = 0.0
                    else:
                        control.throttle = 0.0
                        control.brake = 0.0

                    # 横向控制：转动方向盘 (A / D / ← / →)
                    if keyboard.active_keys['a'] or keyboard.active_keys['left']:
                        control.steer = -STEER_VALUE
                    elif keyboard.active_keys['d'] or keyboard.active_keys['right']:
                        control.steer = STEER_VALUE
                    else:
                        control.steer = 0.0

                    # 手刹紧急驻车 (Space)
                    control.hand_brake = keyboard.active_keys['space']
                    
                    # 发送控制指令给车辆实例
                    ego_vehicle.apply_control(control)
                except Exception:
                    pass

            time.sleep(0.04)  # 20Hz 控制扫描循环

    except KeyboardInterrupt:
        print("\n收到退出指令，正在终止地图监控...")
    except Exception as e:
        print(f"\n与仿真器网络断开连接，正在退出服务: {e}")
    finally:
        if hud is not None:
            hud.close()
        print("地图监控服务已关闭。")
        os._exit(0)

if __name__ == "__main__":
    main()


