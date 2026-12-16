"""
项目全局配置文件 (统一管理所有相关核心配置，方便二次开发与模块维护)

路径配置优先级:
  1. 环境变量 CARLA_EGG_PATH / CARLA_SIM_PATH
  2. 本文件中的默认值
用户可通过设置环境变量来覆盖默认路径，无需修改源码。
"""
import os
import site

# ==================== CARLA 仿真服务器配置 ====================
# CARLA Python API egg 文件的绝对路径
# 优先读取环境变量，若未设置则使用默认值（请根据本地 CARLA 安装位置修改）
CARLA_EGG_PATH = os.environ.get(
    "CARLA_EGG_PATH",
    site.getsitepackages()[-1]
)

# CARLA 仿真器启动程序路径 (供 main.py 使用)
CARLA_SIM_PATH = os.environ.get(
    "CARLA_SIM_PATH",
    os.path.abspath(os.path.join(os.path.dirname(__file__), '..','..','WindowsNoEditor','CarlaUE4.exe'))
)

# 仿真服务器连接地址与端口号
CARLA_HOST = "localhost"
CARLA_PORT = 2000

# 交通管理器 (Traffic Manager) 默认通信端口
TM_PORT = 8005

# ==================== 2D 迷你地图 (Minimap HUD) 配置 ====================
# 悬浮地图窗口的默认宽度和高度 (像素)
MAP_WIDTH = 200
MAP_HEIGHT = 200

# 悬浮小地图相对于仿真主窗口的偏移位置
# 地图会被精准贴合至仿真画面的右上角
MAP_X_PADDING = 15
MAP_Y_PADDING = 35

# ==================== 车辆控制参数 ====================
# 手动控制时的操纵参数定义
THROTTLE_VALUE = 0.75  # 加速油门大小 (0.0 ~ 1.0)
BRAKE_VALUE = 1.0      # 普通刹车阻力大小
REVERSE_THROTTLE = 0.65  # 倒车时加速大小
STEER_VALUE = 0.45     # 转向盘偏角大小 (左偏负值，右偏正值)

