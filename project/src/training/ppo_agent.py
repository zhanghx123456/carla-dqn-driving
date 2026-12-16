"""
近端策略优化 (PPO) 强化学习智能体算法实现
包含 Actor-Critic 演员-评论家网络架构，以及广义优势估计 (GAE) 算法实现。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from typing import Tuple


class ActorNetwork(nn.Module):
    """
    演员网络 (Actor Network)。
    根据输入的状态特征，输出连续动作空间下的动作概率分布均值 (mean) 与标准差 (std)。
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, action_dim)      # 均值输出头
        self.log_std_head = nn.Linear(hidden_dim, action_dim)   # 对数标准差输出头

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.network(x)
        mean = self.mean_head(features)
        log_std = self.log_std_head(features)
        # 裁剪对数标准差，防止发生数值溢出或方差为 0 导致训练崩溃
        log_std = torch.clamp(log_std, min=-20, max=2)
        std = torch.exp(log_std)
        return mean, std


class CriticNetwork(nn.Module):
    """
    评论家网络 (Critic Network)。
    估算当前状态的长期状态价值 V(s)。
    """

    def __init__(self, state_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)  # 输出单一标量状态值
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class PPOAgent:
    """
    基于 Actor-Critic 架构的连续空间 PPO 智能体。
    """

    def __init__(self, state_dim: int, action_dim: int, config: dict):
        """
        初始化 PPO 智能体。

        Args:
            state_dim: 状态空间特征维度
            action_dim: 连续动作空间的维度
            config: 训练超参数字典
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 实例化网络
        self.actor = ActorNetwork(state_dim, action_dim, config['hidden_dim']).to(self.device)
        self.critic = CriticNetwork(state_dim, config['hidden_dim']).to(self.device)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=config['learning_rate'])
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=config['learning_rate'])

        # PPO 专用算法超参数
        self.gamma = config['gamma']              # 折扣回报率因子
        self.gae_lambda = config['gae_lambda']    # GAE 差分偏置因子
        self.clip_epsilon = config['clip_epsilon']  # PPO 裁剪常数 (如 0.2)
        self.entropy_coef = config['entropy_coef']  # 策略熵惩罚权重 (驱使探索)
        self.value_coef = config['value_coef']      # 价值网络损失权重
        self.n_epochs = config['n_epochs']          # 样本池重复学习代数
        self.batch_size = config['batch_size']

    def select_action(self, state: np.ndarray, evaluate: bool = False) -> np.ndarray:
        """
        根据当前状态，利用策略网络生成对应的车辆控制连续动作输出。

        Args:
            state: 当前状态特征
            evaluate: 为 True 则启用确定性策略，直接输出均值；为 False 则是从分布中随机采样进行探索

        Returns:
            连续控制动作量数组
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            mean, std = self.actor(state_tensor)

            if evaluate:
                return mean.cpu().numpy().squeeze()

            # 基于正态分布进行随机采样探索，并使用 tanh 将动作压缩到 [-1, 1] 区间
            dist = Normal(mean, std)
            action = dist.sample()
            action = torch.tanh(action)

            return action.cpu().numpy().squeeze()

    def compute_gae(self, rewards: np.ndarray, values: np.ndarray,
                    next_values: np.ndarray, dones: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算广义优势估计 (Generalized Advantage Estimation, GAE)。
        用于削减 Policy Gradient 的评估方差。

        Returns:
            优势函数特征 (advantages), 目标长期期望收益 (returns)
        """
        advantages = np.zeros_like(rewards)
        last_gae = 0

        # 从时间终点反向递推计算优势值
        for t in reversed(range(len(rewards))):
            if dones[t]:
                last_gae = 0

            # delta = r_t + gamma * V(s_{t+1}) * (1 - done) - V(s_t)
            delta = rewards[t] + self.gamma * next_values[t] * (1 - dones[t]) - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * last_gae
            advantages[t] = last_gae

        returns = advantages + values

        return advantages, returns

    def update(self, states: np.ndarray, actions: np.ndarray, rewards: np.ndarray,
               next_states: np.ndarray, dones: np.ndarray,
               old_log_probs: np.ndarray) -> dict:
        """
        PPO 策略与价值网络梯度迭代更新。

        Returns:
            包含训练 Loss 的字典
        """
        # 转换为张量
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        old_log_probs = torch.FloatTensor(old_log_probs).to(self.device)

        # 1. 计算状态价值 V(s) 和 V(s_next)
        with torch.no_grad():
            values = self.critic(states).squeeze()
            next_values = self.critic(next_states).squeeze()

            # 2. 解算 GAE 优势值
            advantages, returns = self.compute_gae(
                rewards.cpu().numpy(),
                values.cpu().numpy(),
                next_values.cpu().numpy(),
                dones.cpu().numpy()
            )
            advantages = torch.FloatTensor(advantages).to(self.device)
            returns = torch.FloatTensor(returns).to(self.device)

        # 归一化优势函数，提升训练鲁棒性
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        actor_losses = []
        critic_losses = []

        # 3. 循环迭代多代 Epoch 更新网络参数
        for _ in range(self.n_epochs):
            # 解算当前策略的概率分布
            mean, std = self.actor(states)
            dist = Normal(mean, std)
            log_probs = dist.log_prob(actions).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)

            # 比例 ratio = pi_theta(a|s) / pi_theta_old(a|s)
            ratio = torch.exp(log_probs - old_log_probs)
            surr1 = ratio * advantages
            # 双向剪切过滤机制 (PPO CLIP)
            surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages

            # 演员策略损失 + 策略熵正则项 (保持探索度)
            actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy.mean()

            # 评论家价值均方误差损失
            values = self.critic(states).squeeze()
            critic_loss = self.value_coef * nn.MSELoss()(values, returns)

            # 演员策略网络更新 (带有梯度裁剪，防范步长过大破坏已收敛特征)
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
            self.actor_optimizer.step()

            # 评论家网络更新
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
            self.critic_optimizer.step()

            actor_losses.append(actor_loss.item())
            critic_losses.append(critic_loss.item())

        return {
            'actor_loss': np.mean(actor_losses),
            'critic_loss': np.mean(critic_losses)
        }

    def save(self, path: str):
        """保存模型检查点"""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
        }, path)

    def load(self, path: str):
        """载入模型检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
