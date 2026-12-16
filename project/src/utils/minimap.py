"""
CARLA HUD 迷你地图与坐标投影投影模块 (模块化与中文重构版)
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

# 导入统一配置中心与工具函数
from src.config import CARLA_EGG_PATH
from src.utils.carla_utils import carla

class MinimapHUD:
    """
    轻量级暗黑风格 2D HUD 导航地图。
    通过对 Y 轴坐标进行取反，校正 Unreal Engine 采用的左手坐标系垂直镜像问题，
    使其与现实世界的笛卡尔物理坐标系统一。
    """
    def __init__(self, world, width=200, height=200, x_offset=0, y_offset=0, lol_style=True):
        """
        初始化小地图 HUD 窗口。
        
        Args:
            world: CARLA 仿真世界实例。
            width: 地图窗口宽度 (像素)。
            height: 地图窗口高度 (像素)。
            x_offset: 窗口在屏幕上的 X 起始坐标。
            y_offset: 窗口在屏幕上的 Y 起始坐标。
            lol_style: 是否启用类似于英雄联盟小地图的无边框置顶样式。
        """
        self.world = world
        plt.rcParams['toolbar'] = 'None'  # 彻底隐藏 Matplotlib 的导航工具栏
        plt.ion()  # 开启交互绘图模式

        # 1. 创建暗黑风格的 Matplotlib 画布与子图
        self.fig, self.ax = plt.subplots(facecolor='#0c0f12')
        self.ax.set_facecolor('#0c0f12')
        self.fig.patch.set_facecolor('#0c0f12')

        # 根据屏幕的分辨率与 DPI，缩放 Figure 大小以达到绝对像素对齐，防止画面在 Windows 缩放下被截断裁剪
        dpi = self.fig.dpi
        self.fig.set_size_inches(width / dpi, height / dpi)

        # 2. 定位并配置 Matplotlib 窗口的无边框/置顶/半透明样式
        mngr = plt.get_current_fig_manager()
        if lol_style:
            try:
                # 强行使 Tkinter 窗口置顶，并设置 85% 半透明以呈现极佳的科技 HUD 观感
                if hasattr(mngr.window, 'attributes'):
                    mngr.window.attributes('-topmost', True)
                    mngr.window.attributes('-alpha', 0.85)
                
                # 强制夺取系统输入焦点
                if hasattr(mngr.window, 'focus_force'):
                    mngr.window.focus_force()

                # 在 Windows 下调用 API 去除标题栏和边框，这是克服 Tkinter `overrideredirect(True)` 导致按键失效的核心技术
                if os.name == 'nt' and hasattr(mngr.window, 'winfo_id'):
                    import ctypes
                    hwnd = mngr.window.winfo_id()
                    # 获取原始窗口样式
                    style = ctypes.windll.user32.GetWindowLongW(hwnd, -16) # -16 表示 GWL_STYLE
                    # 去除 WS_CAPTION (0x00C00000) 和 WS_THICKFRAME (0x00040000)
                    style &= ~0x00C00000
                    style &= ~0x00040000
                    ctypes.windll.user32.SetWindowLongW(hwnd, -16, style)
                    # 强刷窗口框架以重绘生效
                    ctypes.windll.user32.SetWindowPos(hwnd, 0, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0004 | 0x0020)
                else:
                    # Linux 或 Mac 下的回退处理
                    if hasattr(mngr.window, 'overrideredirect'):
                        mngr.window.overrideredirect(True)
            except Exception as e:
                print(f"【HUD 样式提示】配置无边框悬浮小地图窗口失败: {e}")

        # 3. 设置地图窗口的大小和在屏幕上的偏移位置
        try:
            if hasattr(mngr.window, 'wm_geometry'):
                mngr.window.wm_geometry(f"{width}x{height}+{x_offset}+{y_offset}")
        except Exception as e:
            print(f"【HUD 样式提示】无法定位小地图窗口位置: {e}")

        # 4. 提取 CARLA 世界的拓扑道路网络并绘制地图背景
        print("正在构建并绘制迷你地图拓扑路网...")
        topology = self.world.get_map().get_topology()
        
        # 绘制粗暗灰色实线作为路网基底
        for segment in topology:
            x1, y1 = segment[0].transform.location.x, -segment[0].transform.location.y
            x2, y2 = segment[1].transform.location.x, -segment[1].transform.location.y
            self.ax.plot([x1, x2], [y1, y2], color='#1b222c', linestyle='-', linewidth=4 if lol_style else 8, zorder=1)

        # 绘制细淡蓝色虚线作为车道中心参考线
        for segment in topology:
            x1, y1 = segment[0].transform.location.x, -segment[0].transform.location.y
            x2, y2 = segment[1].transform.location.x, -segment[1].transform.location.y
            self.ax.plot([x1, x2], [y1, y2], color='#00d2ff', linestyle=':', linewidth=0.5 if lol_style else 1, alpha=0.35, zorder=2)

        # 绘制生成点 (Spawn Points) 标记，用于参考
        spawn_points_list = self.world.get_map().get_spawn_points()
        sp_x = [sp.location.x for sp in spawn_points_list]
        sp_y = [-sp.location.y for sp in spawn_points_list]
        self.ax.scatter(sp_x, sp_y, color='#70a1ff', s=1 if lol_style else 3, zorder=3, alpha=0.25)

        # 5. 初始化车辆轨迹与定位标记
        # 发光红霓虹轨迹背景
        self.trajectory_glow, = self.ax.plot([], [], color='#ff3838', linestyle='-', linewidth=3 if lol_style else 6, alpha=0.3, zorder=4)
        # 精细红色轨迹实线
        self.trajectory_line, = self.ax.plot([], [], color='#ff3838', linestyle='-', linewidth=1 if lol_style else 2, alpha=1.0, zorder=5)

        # 当前定位的发光光晕
        self.current_pos_glow, = self.ax.plot([], [], color='#00e5ff', marker='o', markersize=8 if lol_style else 14, alpha=0.3, zorder=6)
        # 当前定位的中心青色圆点
        self.current_pos_dot, = self.ax.plot([], [], color='#00e5ff', marker='o', markersize=3 if lol_style else 6, alpha=1.0, zorder=7)

        # 6. 计算地图的自适应缩放边界 (并预留 15% 边缘以防边缘裁剪)
        xs = []
        ys = []
        for segment in topology:
            xs.extend([segment[0].transform.location.x, segment[1].transform.location.x])
            ys.extend([-segment[0].transform.location.y, -segment[1].transform.location.y])
            
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        
        center_x = (min_x + max_x) / 2
        center_y = (min_y + max_y) / 2
        max_range = max(max_x - min_x, max_y - min_y)
        
        half_range = (max_range / 2) * 1.15
        self.ax.set_xlim(center_x - half_range, center_x + half_range)
        self.ax.set_ylim(center_y - half_range, center_y + half_range)

        # 7. 去除所有的刻度尺、外边框与轴线，呈现纯净 HUD
        self.ax.axis('equal')
        self.ax.axis('off')
        
        if lol_style:
            self.fig.subplots_adjust(left=0.05, right=0.95, bottom=0.05, top=0.95)
        else:
            plt.tight_layout()
            
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

        # 历史行驶轨迹坐标点记录列表
        self.trajectory_x = []
        self.trajectory_y = []

    def update(self, loc):
        """
        更新小地图中主车的当前位置坐标与历史行驶轨迹。
        
        Args:
            loc: CARLA 位置对象 (carla.Location)，包含物理坐标。
        """
        try:
            self.trajectory_x.append(loc.x)
            self.trajectory_y.append(-loc.y)  # Unreal Y 坐标取负数校正垂直镜像镜像镜像
            
            # 更新 Matplotlib 几何数据
            self.trajectory_glow.set_data(self.trajectory_x, self.trajectory_y)
            self.trajectory_line.set_data(self.trajectory_x, self.trajectory_y)
            self.current_pos_glow.set_data([loc.x], [-loc.y])
            self.current_pos_dot.set_data([loc.x], [-loc.y])
            
            # 实时居中并缩放地图到以自车为中心的局部区域，实现动态跟随滚动效果
            local_range = 100.0  # 局部区域半径 (前后左右各 100 米)
            self.ax.set_xlim(loc.x - local_range, loc.x + local_range)
            self.ax.set_ylim(-loc.y - local_range, -loc.y + local_range)
            
            # 泵送 Matplotlib 事件队列，实现实时局部重绘
            plt.pause(0.001)
        except Exception:
            # 当绘图窗口被手动关闭时，捕获异常以防止主仿真程序崩溃
            pass

    def close(self):
        """
        关闭 Matplotlib 交互模式并强行销毁绘图窗口。
        """
        try:
            plt.ioff()
            plt.close(self.fig)
        except:
            pass
