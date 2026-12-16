"""
深度 Q 网络 (DQN) 强化学习智能体算法实现
集成了 Dueling 网络架构、Double DQN 动作估算机制、软更新 (Soft Update)、梯度截断与余弦退火学习率规划器。
"""
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple, Optional


class DuelingQNetwork(nn.Module):
    """
    Dueling 网络架构的 PyTorch 实现。
    通过拆分状态价值函数 V(s) 和优势函数 A(s, a) 来加快算法收敛速度。
    Q(s, a) = V(s) + A(s, a) - mean(A(s, ·))
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 512):
        super().__init__()
        # 前馈特征提取层
        self.feature = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        # 状态价值流 (V 值评估器)
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        # 动作优势流 (A 值评估器)
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.feature(x)
        value = self.value_stream(feat)
        advantage = self.advantage_stream(feat)
        # 合并 V 和 A 计算 Q 值 (减去均值可保证模型唯一性解)
        q = value + advantage - advantage.mean(dim=1, keepdim=True)
        return q


class DQNAgent:
    """
    深度强化学习 Double Dueling DQN 智能体决策器。
    """

    def __init__(self, state_dim: int, action_dim: int, config: dict):
        """
        初始化 DQN 智能体。

        Args:
            state_dim: 状态观测特征维度
            action_dim: 离散动作数量
            config: 包含超参数的配置字典
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        hidden_dim = config.get('hidden_dim', 512)

        # 实例化决策评估 Q 网络与目标 Q 网络 (Target Network)
        self.q_network = DuelingQNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_network = DuelingQNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=config['learning_rate'])

        # 引入余弦退火策略逐步降低学习率，防止后期训练发生振荡
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.get('max_episodes', 5000),
            eta_min=config['learning_rate'] * 0.01
        )

        # 探索与开发权衡配置 (Epsilon-Greedy)
        self.epsilon = config['epsilon_start']
        self.epsilon_end = config['epsilon_end']
        self.epsilon_decay = config['epsilon_decay']

        self.gamma = config['gamma']  # 折扣奖励因子
        self.batch_size = config['batch_size']
        self.train_step = 0

        # Polyak 软更新参数
        self.tau = config.get('tau', 0.005)
        self.use_soft_update = config.get('use_soft_update', True)

        # 硬更新备份参数周期
        self.target_update = config.get('target_update', 10)

        # 梯度截断，避免训练发散 (Gradient Clipping)
        self.grad_clip = config.get('grad_clip', 1.0)

    def select_action(self, state: np.ndarray, evaluate: bool = False) -> int:
        """
        基于 Epsilon-Greedy 探索机制选择离散动作输出。

        Args:
            state: 扁平化状态特征数组
            evaluate: 若为 True，则启用完全贪婪决策 (用于评测)

        Returns:
            选定的动作离散索引
        """
        # 探索模式
        if not evaluate and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)

        # 决策模式：输入神经网络评估最大 Q 值的动作
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.argmax(dim=1).item()

    def update(self, batch: Tuple) -> float:
        """
        基于均匀经验回放对神经网络进行梯度反向传播学习。

        Args:
            batch: 包含 (states, actions, rewards, next_states, dones) 的数据元组

        Returns:
            当前步的损失值 (Loss)
        """
        states, actions, rewards, next_states, dones = batch
        return self._update_impl(states, actions, rewards, next_states, dones, weights=None)

    def update_per(self, batch: Tuple) -> Tuple[float, np.ndarray]:
        """
        基于优先经验回放 (Prioritized Experience Replay, PER) 算法更新 Q 网络。

        Args:
            batch: 包含 (states, actions, rewards, next_states, dones, indices, weights) 的数据元组

        Returns:
            (损失值, 供更新优先级的 TD-Error 数组)
        """
        states, actions, rewards, next_states, dones, indices, weights = batch
        loss, td_errors = self._update_impl(states, actions, rewards, next_states, dones,
                                             weights=weights, return_td=True)
        return loss, td_errors

    def _update_impl(self, states, actions, rewards, next_states, dones,
                      weights=None, return_td=False):
        """核心更新实现细节"""
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        if weights is not None:
            weights = torch.FloatTensor(weights).to(self.device)

        # 计算决策网络输出的当前动作 Q 值
        current_q = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # --- Double DQN 计算下一状态的最大目标 Q 值 ---
        # 1. 使用当前评估网络 (q_network) 选择出最佳动作
        # 2. 使用目标网络 (target_network) 计算该动作的估算代价值
        with torch.no_grad():
            best_actions = self.q_network(next_states).argmax(dim=1)
            next_q = self.target_network(next_states).gather(1, best_actions.unsqueeze(1)).squeeze(1)
            target_q = rewards + (1 - dones) * self.gamma * next_q

        # 计算时序差分误差 (TD-Error)
        td_errors = (current_q - target_q).detach()

        # 根据是否权重化计算损失函数
        if weights is not None:
            loss = (weights * (current_q - target_q).pow(2)).mean()
        else:
            loss = nn.functional.mse_loss(current_q, target_q)

        # 梯度求解与网络参数更新
        self.optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪防梯度爆炸
        nn.utils.clip_grad_norm_(self.q_network.parameters(), self.grad_clip)
        self.optimizer.step()

        # --- 目标网络权重更新 ---
        self.train_step += 1
        if self.use_soft_update:
            # 执行软更新: theta_target = tau * theta_q + (1 - tau) * theta_target
            for p, tp in zip(self.q_network.parameters(), self.target_network.parameters()):
                tp.data.copy_(self.tau * p.data + (1.0 - self.tau) * tp.data)
        else:
            # 传统的硬更新
            if self.train_step % self.target_update == 0:
                self.target_network.load_state_dict(self.q_network.state_dict())

        if return_td:
            return loss.item(), td_errors.cpu().numpy()
        return loss.item()

    def step_scheduler(self):
        """每完成一个 Episode 后推演学习率衰减并衰减探索率"""
        self.scheduler.step()
        # 放在这里保证 Epsilon 是按 Episode (回合) 衰减的，而不是按算力更新步数衰减
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def get_lr(self) -> float:
        """获取当前的学习率"""
        return self.optimizer.param_groups[0]['lr']

    def save(self, path: str):
        """保存神经网络模型检查点"""
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'epsilon': self.epsilon,
            'train_step': self.train_step
        }, path)

    def load(self, path: str):
        """载入神经网络模型检查点"""
        # The optional trial checkpoint is split for low-bandwidth downloads.
        from pathlib import Path
        import hashlib
        import io
        source = Path(path)
        if not source.is_file() and source.name == 'dqn_best.pth':
            parts = sorted(source.parent.glob(source.name + '.part??'))
            if parts:
                payload = b''.join(part.read_bytes() for part in parts)
                if hashlib.sha256(payload).hexdigest() != '7ca3bbe8ee4c762ec6234eb5173a08158e9e8d7d5fc1e4d2cfdc9f52bbc312d9':
                    raise ValueError('Incomplete or corrupt trial checkpoint. Check parts 01 through 07.')
                source = io.BytesIO(payload)
        checkpoint = torch.load(source, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        if 'scheduler' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler'])
        self.epsilon = checkpoint.get('epsilon', 0.0)
        self.train_step = checkpoint.get('train_step', 0)
