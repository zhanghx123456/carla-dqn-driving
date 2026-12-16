"""
全局键盘事件扫描与控制器 (封装 Windows GetAsyncKeyState API，实现无视窗口焦点的全局操纵)
"""
import os

class GlobalKeyboardController:
    """
    全局键盘操纵控制器类。
    支持在 Windows 下直接从系统硬件队列中拉取按键状态，解决 Matplotlib 无边框窗口无法聚焦导致的按键失效问题。
    """
    def __init__(self):
        # 按键映射状态字典
        self.active_keys = {
            'w': False, 'up': False,
            's': False, 'down': False,
            'a': False, 'left': False,
            'd': False, 'right': False,
            'space': False
        }
        
        # 键盘键码定义 (Win32 Virtual-Key Codes)
        self.is_windows = (os.name == 'nt')
        if self.is_windows:
            self.vk_map = {
                'w': 0x57, 'up': 0x26,
                's': 0x53, 'down': 0x28,
                'a': 0x41, 'left': 0x25,
                'd': 0x44, 'right': 0x27,
                'space': 0x20
            }
            # 特殊功能键：P 键 (一键开启/关闭自动驾驶)
            self.vk_p = 0x50
            self.last_p_state = False
        else:
            self.vk_map = {}
            self.vk_p = None
            self.last_p_state = False

    def update_key_states(self):
        """
        更新当前各按键的按压状态。
        在 Windows 系统下进行全局硬件扫描；在非 Windows 系统下维持现有状态 (靠外部 matplotlib 回调函数写入)。
        """
        if self.is_windows:
            try:
                import ctypes
                for key_name, vk in self.vk_map.items():
                    # 检查最高有效位 (MSB) 是否为 1 (表示当前被按下)
                    is_pressed = (ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000) != 0
                    self.active_keys[key_name] = is_pressed
            except Exception:
                pass

    def check_autopilot_toggle(self, ego_vehicle=None):
        """
        检测 P 键是否触发了上升沿事件 (从没有按下转为按下瞬间)，用于一键切换自动驾驶。
        
        Args:
            ego_vehicle: CARLA 主车 Actor 实例。如果传入，会自动在该函数中执行模式切换。
            
        Returns:
            toggle_triggered: 布尔值。为 True 则表示当前帧按下了 P 键且上帧未按。
        """
        if not self.is_windows:
            return False
            
        try:
            import ctypes
            # 检测 P 键状态
            p_pressed = (ctypes.windll.user32.GetAsyncKeyState(self.vk_p) & 0x8000) != 0
            triggered = False
            
            # 检测上升沿 (从 False 变为 True)
            if p_pressed and not self.last_p_state:
                triggered = True
                
            self.last_p_state = p_pressed
            return triggered
        except Exception:
            return False

    def register_matplotlib_callbacks(self, fig):
        """
        针对非 Windows 系统，注册 Matplotlib 原生的键盘回调作为备用机制。
        
        Args:
            fig: Matplotlib Figure 实例
        """
        if not self.is_windows:
            fig.canvas.mpl_connect('key_press_event', self._on_key_press_fallback)
            fig.canvas.mpl_connect('key_release_event', self._on_key_release_fallback)

    def _on_key_press_fallback(self, event):
        """非 Windows 系统下的按键按下的 Matplotlib 事件回调"""
        if event.key is None:
            return
        key = event.key.lower()
        if key in self.active_keys:
            self.active_keys[key] = True

    def _on_key_release_fallback(self, event):
        """非 Windows 系统下的按键抬起的 Matplotlib 事件回调"""
        if event.key is None:
            return
        key = event.key.lower()
        if key in self.active_keys:
            self.active_keys[key] = False
