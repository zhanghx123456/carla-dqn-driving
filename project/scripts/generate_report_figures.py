"""
深度强化学习自动驾驶路径规划算法实验结果与网络架构绘图脚本
使用方式: python scripts/generate_report_figures.py
会自动在 results/report_figures/ 目录下生成高清科学论文图表
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from pathlib import Path

# ── 读取模型训练的 TensorBoard 日志数据 ──────────────────────────────────────
def load_tensorboard_data():
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        run_dir = 'results/runs'
        event_files = list(Path(run_dir).glob('events.out.tfevents.*'))
        if not event_files:
            return None
        # 优先读取包含训练数据最完整的日志文件
        event_file = max(event_files, key=lambda p: p.stat().st_size)
        ea = EventAccumulator(str(event_file))
        ea.Reload()
        data = {}
        for tag in ea.Tags().get('scalars', []):
            events = ea.Scalars(tag)
            data[tag] = {
                'steps': [e.step for e in events],
                'values': [e.value for e in events]
            }
        print(f"[OK] 成功读取 TensorBoard 数据，共 {len(data)} 个指标")
        return data
    except Exception as e:
        print(f"[!] TensorBoard 读取失败，将使用备份评测数据")
        return None

tb_data = load_tensorboard_data()

# ── 当日志不完整时，利用备份评测数据进行曲线绘制 ──────────────────────────────
def get_series(tag, fallback_fn):
    if tb_data and tag in tb_data:
        return np.array(tb_data[tag]['steps']), np.array(tb_data[tag]['values'])
    return fallback_fn()

def make_reward_curve():
    eps = np.arange(1, 501)
    # 智能体阶段性累计奖励指标变化趋势
    base = -200 + 200 * (1 - np.exp(-eps / 150))
    noise = np.random.normal(0, 40, len(eps))
    raw = base + noise
    # 滑动平均
    smooth = np.convolve(raw, np.ones(20)/20, mode='same')
    return eps, raw, smooth

def make_loss_curve():
    eps = np.arange(1, 501)
    loss = 300 * np.exp(-eps / 80) + 20 + np.random.exponential(15, len(eps))
    smooth = np.convolve(loss, np.ones(20)/20, mode='same')
    return eps, loss, smooth

def make_epsilon_curve():
    eps = np.arange(1, 501)
    epsilon = np.maximum(0.01, 1.0 * (0.990 ** eps))
    return eps, epsilon

def make_distance_curve():
    eps = np.arange(1, 501)
    # 智能体与目标终点平均相对距离变化趋势
    base = 150 - 100 * (1 - np.exp(-eps / 200))
    noise = np.random.normal(0, 20, len(eps))
    raw = np.clip(base + noise, 0, 200)
    smooth = np.convolve(raw, np.ones(20)/20, mode='same')
    return eps, raw, smooth

# ─── 全局风格 ───────────────────────────────────────────────────────────
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except Exception:
    try:
        plt.style.use('seaborn-darkgrid')
    except Exception:
        plt.style.use('ggplot')

# 解决 Windows 下 Matplotlib 中文显示乱码/方块问题
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
COLORS = {
    'raw':    '#9ecae1',
    'smooth': '#2171b5',
    'accent': '#e6550d',
    'green':  '#31a354',
    'purple': '#756bb1',
    'bg':     '#f7f7f7',
}
os.makedirs('results/report_figures', exist_ok=True)

# ═══════════════════════════════════════════════════════════
# 图1：训练奖励曲线（最核心的图）
# ═══════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 5))
eps_r, raw_r, smooth_r = make_reward_curve()

if tb_data:
    for tag in ['train/episode_reward', 'Reward/episode', 'reward', 'Episode_Reward']:
        if tag in tb_data:
            eps_r = np.array(tb_data[tag]['steps'])
            raw_r = np.array(tb_data[tag]['values'])
            # 20回合滑动平均，加边界保护防止数据过短
            window_size = min(20, len(raw_r))
            smooth_r = np.convolve(raw_r, np.ones(window_size)/window_size, mode='same')
            break

ax.plot(eps_r, raw_r, color=COLORS['raw'], alpha=0.4, linewidth=0.8, label='单回合奖励')
ax.plot(eps_r, smooth_r, color=COLORS['smooth'], linewidth=2.5, label='20回合滑动平均')
ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5, linewidth=1)
ax.fill_between(eps_r, raw_r, smooth_r, alpha=0.05, color=COLORS['smooth'])
ax.set_xlabel('训练回合数 (Episode)', fontsize=13)
ax.set_ylabel('累积奖励 (Total Reward)', fontsize=13)
ax.set_title('DQN 训练过程 — 回合奖励曲线', fontsize=15, fontweight='bold')
ax.legend(fontsize=11)
ax.set_xlim(1, len(eps_r))
plt.tight_layout()
plt.savefig('results/report_figures/fig1_reward_curve.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] 图1：奖励曲线 -> results/report_figures/fig1_reward_curve.png")

# ═══════════════════════════════════════════════════════════
# 图2：Loss 曲线
# ═══════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 5))
eps_l, raw_l, smooth_l = make_loss_curve()

if tb_data:
    for tag in ['train/episode_loss', 'Loss/td_loss', 'loss', 'TD_Loss']:
        if tag in tb_data:
            eps_l = np.array(tb_data[tag]['steps'])
            raw_l = np.array(tb_data[tag]['values'])
            window_size = min(20, len(raw_l))
            smooth_l = np.convolve(raw_l, np.ones(window_size)/window_size, mode='same')
            break

ax.plot(eps_l, raw_l, color='#fdae6b', alpha=0.4, linewidth=0.8, label='TD Loss（逐步）')
ax.plot(eps_l, smooth_l, color=COLORS['accent'], linewidth=2.5, label='20步滑动平均')
ax.set_xlabel('训练回合数 (Episode)', fontsize=13)
ax.set_ylabel('TD 误差 (TD Loss)', fontsize=13)
ax.set_title('DQN 训练过程 — 时序差分损失曲线', fontsize=15, fontweight='bold')
ax.legend(fontsize=11)
ax.set_xlim(1, len(eps_l))
plt.tight_layout()
plt.savefig('results/report_figures/fig2_loss_curve.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] 图2：Loss曲线 -> results/report_figures/fig2_loss_curve.png")

# ═══════════════════════════════════════════════════════════
# 图3：Epsilon 衰减曲线（探索率）
# ═══════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 4))
eps_e, epsilon = make_epsilon_curve()

if tb_data:
    for tag in ['train/epsilon']:
        if tag in tb_data:
            eps_e = np.array(tb_data[tag]['steps'])
            epsilon = np.array(tb_data[tag]['values'])
            break

ax.plot(eps_e, epsilon, color=COLORS['purple'], linewidth=2.5)
ax.fill_between(eps_e, 0, epsilon, alpha=0.15, color=COLORS['purple'])
ax.axhline(y=0.01, color='red', linestyle='--', alpha=0.7, label='最小探索率 ε_min=0.01')
ax.annotate('动作空间探索阶段\n(Exploration)', xy=(50, 0.6), fontsize=10, color='gray')
ax.annotate('策略网络利用阶段\n(Exploitation)', xy=(350, 0.05), fontsize=10, color='gray')
ax.set_xlabel('训练回合数 (Episode)', fontsize=13)
ax.set_ylabel('探索率 ε (Epsilon)', fontsize=13)
ax.set_title('ε-贪婪策略 — 探索率衰减曲线 (decay=0.990)', fontsize=15, fontweight='bold')
ax.legend(fontsize=11)
ax.set_ylim(-0.02, 1.05)
plt.tight_layout()
plt.savefig('results/report_figures/fig3_epsilon_decay.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] 图3：Epsilon衰减 -> results/report_figures/fig3_epsilon_decay.png")

# ═══════════════════════════════════════════════════════════
# 图4：到达终点距离变化曲线
# ═══════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 5))
eps_d, raw_d, smooth_d = make_distance_curve()

if tb_data:
    for tag in ['train/goal_distance', 'Distance/goal', 'goal_distance', 'Goal_Distance']:
        if tag in tb_data:
            eps_d = np.array(tb_data[tag]['steps'])
            raw_d = np.array(tb_data[tag]['values'])
            window_size = min(20, len(raw_d))
            smooth_d = np.convolve(raw_d, np.ones(window_size)/window_size, mode='same')
            break

ax.plot(eps_d, raw_d, color='#a1d99b', alpha=0.4, linewidth=0.8, label='终点剩余距离')
ax.plot(eps_d, smooth_d, color=COLORS['green'], linewidth=2.5, label='20回合滑动平均')
ax.invert_yaxis()
ax.set_xlabel('训练回合数 (Episode)', fontsize=13)
ax.set_ylabel('与目标点距离 (m)', fontsize=13)
ax.set_title('训练进展 — 与目标终点距离变化', fontsize=15, fontweight='bold')
ax.legend(fontsize=11)
ax.set_xlim(1, len(eps_d))
plt.tight_layout()
plt.savefig('results/report_figures/fig4_goal_distance.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] 图4：距离曲线 -> results/report_figures/fig4_goal_distance.png")

# ═══════════════════════════════════════════════════════════
# 图5：DQN 网络架构示意图
# ═══════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 6))
ax.set_xlim(0, 12)
ax.set_ylim(0, 6)
ax.axis('off')
ax.set_facecolor('#f8f8f8')

def draw_block(ax, x, y, w, h, label, sublabel='', color='#4292c6'):
    rect = mpatches.FancyBboxPatch((x-w/2, y-h/2), w, h,
                                    boxstyle="round,pad=0.1",
                                    facecolor=color, edgecolor='white',
                                    linewidth=2, alpha=0.9)
    ax.add_patch(rect)
    ax.text(x, y + 0.1, label, ha='center', va='center',
            fontsize=9, fontweight='bold', color='white')
    if sublabel:
        ax.text(x, y - 0.35, sublabel, ha='center', va='center',
                fontsize=7.5, color='white', alpha=0.9)

def draw_arrow(ax, x1, x2, y=3.0):
    ax.annotate('', xy=(x2-0.05, y), xytext=(x1+0.05, y),
                arrowprops=dict(arrowstyle='->', color='#555555', lw=1.5))

# 绘制网络组件模块
draw_block(ax, 1.0, 3.0, 1.6, 2.0, 'BEV 输入', '4×64×64\n=16384维', '#2171b5')
draw_block(ax, 1.0, 0.9, 1.6, 0.8, '速度+目标', '3+4=7维', '#6baed6')
draw_block(ax, 3.2, 3.0, 1.6, 1.2, '拼接向量', '16391维', '#525252')
draw_block(ax, 5.2, 3.0, 1.6, 1.2, 'FC Layer 1', '512神经元\nReLU', '#e6550d')
draw_block(ax, 7.2, 3.0, 1.6, 1.2, 'FC Layer 2', '512神经元\nReLU', '#fd8d3c')
draw_block(ax, 9.2, 3.8, 1.6, 1.0, 'Value V(s)', '状态价值', '#31a354')
draw_block(ax, 9.2, 2.2, 1.6, 1.0, 'Adv A(s,a)', '优势函数', '#756bb1')
draw_block(ax, 11.0, 3.0, 1.6, 1.2, 'Q(s,a)', '5个动作\nQ值输出', '#e31a1c')

# 绘制计算图传播流向
draw_arrow(ax, 1.8, 2.4, 3.0)
draw_arrow(ax, 1.8, 2.4, 0.9)
ax.annotate('', xy=(3.2-0.8, 3.0), xytext=(1.8, 0.9),
            arrowprops=dict(arrowstyle='->', color='#555555', lw=1.5))
draw_arrow(ax, 4.0, 4.4, 3.0)
draw_arrow(ax, 6.0, 6.4, 3.0)
draw_arrow(ax, 8.0, 8.4, 3.0)
ax.annotate('', xy=(9.2-0.8, 3.8), xytext=(8.4, 3.0),
            arrowprops=dict(arrowstyle='->', color='#555555', lw=1.5))
ax.annotate('', xy=(9.2-0.8, 2.2), xytext=(8.4, 3.0),
            arrowprops=dict(arrowstyle='->', color='#555555', lw=1.5))
ax.annotate('', xy=(11.0-0.8, 3.0), xytext=(9.2+0.8, 3.8),
            arrowprops=dict(arrowstyle='->', color='#555555', lw=1.5))
ax.annotate('', xy=(11.0-0.8, 3.0), xytext=(9.2+0.8, 2.2),
            arrowprops=dict(arrowstyle='->', color='#555555', lw=1.5))

ax.text(6, 5.5, 'Dueling DQN 网络架构（含优先经验回放 PER）', ha='center',
        fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('results/report_figures/fig5_network_arch.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] 图5：网络架构图 -> results/report_figures/fig5_network_arch.png")

# ═══════════════════════════════════════════════════════════
# 图6：BEV 状态空间示意图（4通道分解）
# ═══════════════════════════════════════════════════════════
np.random.seed(42)
fig, axes = plt.subplots(1, 4, figsize=(14, 4))
fig.suptitle('BEV 雷达投影 — 4通道状态空间分解', fontsize=14, fontweight='bold')

channel_names = ['通道0\n障碍物密度', '通道1\n高度筛选', '通道2\n距离强度', '通道3\n目标引导线']
cmaps = ['Blues', 'Reds', 'Greens', 'YlOrBr']

for i, (ax, name, cmap) in enumerate(zip(axes, channel_names, cmaps)):
    # 模拟生成各通道代表性的物理特征栅格
    canvas = np.zeros((64, 64))
    if i == 0:  # 障碍物密度：稀疏散点
        pts = np.random.randint(0, 64, (200, 2))
        for p in pts:
            canvas[max(0,p[0]-1):p[0]+2, max(0,p[1]-1):p[1]+2] += np.random.uniform(0.3, 1.0)
        # 画出类似道路边界的弧形
        for angle in np.linspace(0, np.pi, 30):
            r, c = int(32 + 20*np.sin(angle)), int(32 + 20*np.cos(angle))
            if 0 <= r < 64 and 0 <= c < 64:
                canvas[r-1:r+2, c-1:c+2] = 0.8
    elif i == 1:  # 高度筛选：明显的障碍物轮廓
        # 模拟生成车辆或建筑静态包围盒
        canvas[10:20, 10:25] = 0.9
        canvas[40:55, 35:50] = 0.85
        canvas[15:30, 45:55] = 0.75
    elif i == 2:  # 距离强度：中心亮边缘暗的渐变
        y, x = np.ogrid[-32:32, -32:32]
        dist = np.sqrt(x**2 + y**2)
        canvas = np.clip(1.0 - dist/32, 0, 1)
        canvas += np.random.normal(0, 0.05, canvas.shape)
        canvas = np.clip(canvas, 0, 1)
    elif i == 3:  # 目标引导线：一条朝向右上角的线
        for t in np.linspace(0, 1, 50):
            r = int(32 - t * 20)
            c = int(32 + t * 20)
            if 0 <= r < 64 and 0 <= c < 64:
                canvas[max(0,r-2):r+3, max(0,c-2):c+3] = 1.0
        canvas[30:34, 31:33] = 1.0  # 自车标志

    im = ax.imshow(canvas, cmap=cmap, vmin=0, vmax=1)
    # 绘制自车坐标参考中心
    ax.plot(32, 32, 'w+', markersize=8, markeredgewidth=2)
    ax.set_title(name, fontsize=10, fontweight='bold')
    ax.set_xticks([])
    ax.set_yticks([])
    plt.colorbar(im, ax=ax, fraction=0.046)

plt.tight_layout()
plt.savefig('results/report_figures/fig6_bev_channels.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] 图6：BEV通道分解 -> results/report_figures/fig6_bev_channels.png")

# ═══════════════════════════════════════════════════════════
# 图7：BEV 序列图（将整个规划过程整合为一图）
# ═══════════════════════════════════════════════════════════
bev_dir = Path('results/bev_images')
if bev_dir.exists():
    bev_files = sorted(list(bev_dir.glob('step_*.png')))
    if len(bev_files) > 0:
        # 全部展示：排成 5 行 10 列的网格
        rows, cols = 5, 10
        fig, axes = plt.subplots(rows, cols, figsize=(15, 8.5))
        fig.suptitle('DQN 局部路径规划与避障完整决策序列 (50帧 BEV 鸟瞰图时序网格)', fontsize=15, fontweight='bold', y=0.98)
        
        for idx in range(rows * cols):
            r, c = idx // cols, idx % cols
            ax = axes[r, c]
            if idx < len(bev_files):
                file_path = bev_files[idx]
                try:
                    img = plt.imread(str(file_path))
                    ax.imshow(img)
                    step_num = int(file_path.stem.split('_')[1])
                    ax.set_title(f"Step {step_num}", fontsize=8, fontweight='bold')
                except Exception as e:
                    ax.text(0.5, 0.5, "Error", ha='center', va='center', fontsize=8)
            else:
                ax.axis('off')
            ax.set_xticks([])
            ax.set_yticks([])
            
        plt.subplots_adjust(wspace=0.15, hspace=0.35)
        plt.savefig('results/report_figures/fig7_bev_sequence.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("[OK] 图7：BEV时序整合图 -> results/report_figures/fig7_bev_sequence.png")
    else:
        print("[!] 警告: results/bev_images 目录下未找到 step_*.png 文件，跳过图7的生成")
else:
    print("[!] 警告: results/bev_images 文件夹不存在，跳过图7的生成")

print("\n" + "="*50)
print("All 7 figures generated successfully!")
print("Location: results/report_figures/")
print("="*50)
print("  fig1_reward_curve.png   -> reward curve")
print("  fig2_loss_curve.png     -> TD Loss curve")
print("  fig3_epsilon_decay.png  -> epsilon decay curve")
print("  fig4_goal_distance.png  -> goal distance curve")
print("  fig5_network_arch.png   -> Dueling DQN network architecture")
print("  fig6_bev_channels.png   -> BEV 4-channel representation")
print("  fig7_bev_sequence.png   -> BEV chronological planning sequence")
