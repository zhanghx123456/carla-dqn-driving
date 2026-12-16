"""
经验回放缓冲区 (Replay Buffer)
包含用于 DQN 训练的标准均匀经验回放缓冲区，
以及基于区间二叉求和树 (SumTree) 实现的优先经验回放缓冲区 (Prioritized Experience Replay, PER)。
"""
import random
from collections import deque
from typing import Tuple
import numpy as np


class ReplayBuffer:
    """
    固定容量的均匀经验回放缓冲区。
    """

    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """将当前转移元组状态推入缓冲区"""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple:
        """随机采样指定批次大小的数据样本"""
        batch = random.sample(self.buffer, batch_size)
        states = np.array([e[0] for e in batch])
        actions = np.array([e[1] for e in batch])
        rewards = np.array([e[2] for e in batch])
        next_states = np.array([e[3] for e in batch])
        dones = np.array([e[4] for e in batch], dtype=np.float32)
        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return len(self.buffer)


class PrioritizedReplayBuffer:
    """
    优先经验回放缓冲区 (PER)。
    使用 SumTree 数据结构支持在 O(log N) 的高效率下按照 TD-Error 概率进行比例采样。
    """

    def __init__(self, capacity: int, alpha: float = 0.6, beta_start: float = 0.4,
                 beta_frames: int = 100000):
        """
        初始化 PER 经验池。

        Args:
            capacity: 缓冲经验最大上限
            alpha: 优先级权重偏置系数 (0 表示完全均匀，1 表示完全以优先级比例决定)
            beta_start: 重要性采样权重系数偏置起始值 (避免训练早期过偏)
            beta_frames: 进行 beta 值线性退火至 1.0 的帧步数
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.frame = 1

        self.tree = SumTree(capacity)  # 实例化底层二叉平衡求和树
        self.max_priority = 1.0        # 新入样本初始设定为最高优先级

    def _beta(self) -> float:
        """逐渐退火提升重要性权重 beta 到 1.0"""
        return min(1.0, self.beta_start + (1.0 - self.beta_start) * self.frame / self.beta_frames)

    def push(self, state, action, reward, next_state, done):
        """存入一条新转移状态，初始优先级赋予最高，确保该条经验至少被遍历学习一次"""
        experience = (state, action, reward, next_state, done)
        priority = self.max_priority ** self.alpha
        self.tree.add(priority, experience)

    def sample(self, batch_size: int) -> Tuple:
        """
        按照优先级概率，按区间段采样数据。
        同时解算出重要性采样修正系数 (IS weights)，削减由优先级采样引发的概率分布失真偏置。

        Returns:
            (states, actions, rewards, next_states, dones, 树节点索引, 修正权重)
        """
        indices = []
        priorities = []
        # 将求和树的绝对和值划分为等距离区间
        segment = self.tree.total() / batch_size

        for i in range(batch_size):
            low = segment * i
            high = segment * (i + 1)
            # 在各子区间内均匀采样概率值
            value = random.uniform(low, high)
            idx, priority, data = self.tree.get(value)
            indices.append(idx)
            priorities.append(priority)

        # 解算重要性权重
        beta = self._beta()
        self.frame += 1

        total = self.tree.total()
        min_prob = min(priorities) / total
        max_weight = (min_prob * self.tree.n_entries) ** (-beta)

        weights = []
        for p in priorities:
            prob = p / total
            weight = (prob * self.tree.n_entries) ** (-beta)
            # 归一化处理重要性权重
            weights.append(weight / max_weight)

        batch = [self.tree.get_data(idx) for idx in indices]
        experiences = batch

        states = np.array([e[0] for e in experiences])
        actions = np.array([e[1] for e in experiences])
        rewards = np.array([e[2] for e in experiences])
        next_states = np.array([e[3] for e in experiences])
        dones = np.array([e[4] for e in experiences], dtype=np.float32)
        weights = np.array(weights, dtype=np.float32)

        return states, actions, rewards, next_states, dones, indices, weights

    def update_priorities(self, indices: list, td_errors: np.ndarray):
        """
        根据反向传播解算出的时序差分误差，动态回写更新树节点的优先级值。

        Args:
            indices: 从上次采样中获取的树索引序列
            td_errors: 对应该批次各状态转移的时序差分误差值
        """
        for idx, td in zip(indices, td_errors):
            # 加上 1e-6 微小量，确保概率非 0
            priority = (abs(td) + 1e-6) ** self.alpha
            self.tree.update(idx, priority)
            self.max_priority = max(self.max_priority, priority)

    def __len__(self) -> int:
        return self.tree.n_entries


class SumTree:
    """
    二叉求和树结构 (SumTree)。
    叶节点存储具体的样本数据与优先级偏置值，父节点存储其下方所有子节点的优先级加和。
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        # 树的节点容量为: 2 * capacity - 1，叶节点占最后一层
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.data = [None] * capacity  # 存储具体的元组经验数据
        self.n_entries = 0
        self.write_idx = 0  # 循环环形缓冲区写入指针

    def _propagate(self, idx: int, change: float):
        """将叶节点的优先级变动向上回滚累加传播至根节点"""
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx: int, value: float) -> int:
        """从根节点向下递归检索寻路，返回累加区间内的叶节点索引"""
        left = 2 * idx + 1
        right = left + 1

        if left >= len(self.tree):
            return idx

        # 核心寻路搜索分支
        if value <= self.tree[left]:
            return self._retrieve(left, value)
        else:
            return self._retrieve(right, value - self.tree[left])

    def total(self) -> float:
        """返回根节点处的优先级绝对总和"""
        return self.tree[0]

    def add(self, priority: float, data):
        """新增叶节点样本，并更新求和数"""
        idx = self.write_idx + self.capacity - 1
        self.data[self.write_idx] = data
        self.update(idx, priority)

        self.write_idx = (self.write_idx + 1) % self.capacity
        if self.n_entries < self.capacity:
            self.n_entries += 1

    def update(self, idx: int, priority: float):
        """变更某一节点的优先级值并触发全局自下向上累加"""
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)

    def get(self, value: float) -> Tuple[int, float, any]:
        """根据查询随机数值，提取并返回经验数据"""
        idx = self._retrieve(0, value)
        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]

    def get_data(self, tree_idx: int):
        """根据树的节点索引还原提取叶节点中存储的数据"""
        data_idx = tree_idx - self.capacity + 1
        return self.data[data_idx]
