"""
三维激光点云 (Point Cloud) 处理算法库
实现了 PointNet 编码器、用于 PointNet++ 层次化特征提取的 SetAbstraction 层、
最远点采样 (FPS) 算法、点云滤波、体素下采样 (Voxel Downsampling) 以及 3D 边界框回归。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List


class PointNetEncoder(nn.Module):
    """
    PointNet 三维特征编码神经网络。
    使用共享权值的一维卷积进行升维特征映射，再通过最大池化 (MaxPooling) 实现对称性全局特征提取。
    """

    def __init__(self, in_channels: int = 3, feature_dim: int = 1024):
        super().__init__()
        # 共享的多层感知机 (Shared MLP)，在 Conv1d(kernel_size=1) 下实现
        self.conv1 = nn.Conv1d(in_channels, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, feature_dim, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播计算。
        
        Args:
            x: 形状为 (Batch_Size, 点个数 N, 特征维度 C) 的点云数据

        Returns:
            形状为 (Batch_Size, feature_dim) 的全局几何特征向量
        """
        x = x.transpose(2, 1)  # 转换为 (B, C, N) 格式送入 Conv1d
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        # 执行全局最大池化 (Max Pooling)，保证无序点云输入的置换不变性 (Permutation Invariance)
        x = torch.max(x, 2)[0]
        return x


class SetAbstraction(nn.Module):
    """
    PointNet++ 的集抽象采样特征合并层 (Set Abstraction, SA)。
    该层包含采样 (Sampling)、群组 (Grouping) 和特征提取三个物理步骤，用以捕捉局部多尺度空间特征。
    """

    def __init__(self, in_channels: int, out_channels: int, num_points: int = None):
        super().__init__()
        self.num_points = num_points
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def forward(self, xyz: torch.Tensor, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            xyz: (B, N, 3) 的三维点坐标
            features: (B, N, C) 的点云特征数据

        Returns:
            sampled_xyz: (B, S, 3) 采样后的中心点坐标
            new_features: (B, S, C') 中心点周围合并后的新特征
        """
        B, N, C = features.shape

        # 1. 采用最远点采样 (Farthest Point Sampling, FPS) 进行关键控制点提取
        if self.num_points and self.num_points < N:
            idx = self.farthest_point_sample(xyz, self.num_points)
            sampled_xyz = torch.gather(xyz, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
            sampled_features = torch.gather(features, 1, idx.unsqueeze(-1).expand(-1, -1, C))
        else:
            sampled_xyz = xyz
            sampled_features = features

        # 2. 局部范围群组分组 (这里采用局部化张量升维模拟实现)
        grouped_xyz = sampled_xyz.unsqueeze(2)
        grouped_features = sampled_features.unsqueeze(2)

        # 3. 将合并后的特征送入局部 MLP 求解
        grouped_features = grouped_features.transpose(2, 1)
        grouped_features = self.mlp(grouped_features)
        grouped_features = grouped_features.squeeze(2)
        grouped_features = grouped_features.transpose(2, 1)

        return sampled_xyz, grouped_features

    def farthest_point_sample(self, xyz: torch.Tensor, num_points: int) -> torch.Tensor:
        """
        最远点采样算法 (FPS)。
        每次迭代寻找距离当前已采样本点集合距离最远的那个点，保证采样的均匀空间分布度。
        """
        B, N, _ = xyz.shape
        device = xyz.device

        # 初始化记录信息
        centroids = torch.zeros(B, num_points, dtype=torch.long, device=device)
        distance = torch.ones(B, N, device=device) * 1e10
        farthest = torch.randint(0, N, (B,), device=device)
        batch_indices = torch.arange(B, device=device)

        for i in range(num_points):
            centroids[:, i] = farthest
            centroid = xyz[batch_indices, farthest, :].unsqueeze(1)
            # 计算距离平方
            dist = torch.sum((xyz - centroid) ** 2, -1)
            mask = dist < distance
            distance[mask] = dist[mask]
            # 提取距离集合最远的样本索引作为下一次采样的质心
            farthest = torch.max(distance, -1)[1]

        return centroids


class PointNetSegmentation(nn.Module):
    """
    基于 PointNet++ 的三维点云语义分割与 3D 边界框回归联合训练神经网络。
    """

    def __init__(self, num_classes: int = 8, in_channels: int = 3):
        super().__init__()
        # 层次化局部特征降采样
        self.sa1 = SetAbstraction(in_channels, 64, num_points=1024)
        self.sa2 = SetAbstraction(64, 128, num_points=256)
        self.sa3 = SetAbstraction(128, 256, num_points=64)

        # 1. 语义分类输出头
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

        # 2. 3D 紧密边界框回归输出头 (Bounding Box Regression)
        self.bbox_regressor = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            # 输出 3D 边界框信息: [x_center, y_center, z_center, width, height, length, yaw_angle]
            nn.Linear(128, 7)
        )

    def forward(self, xyz: torch.Tensor, features: torch.Tensor = None) -> dict:
        """
        前向传播解算。
        """
        if features is None:
            features = xyz

        xyz, features = self.sa1(xyz, features)
        xyz, features = self.sa2(xyz, features)
        xyz, features = self.sa3(xyz, features)

        # 最大池化提取全局空间环境描述子
        global_feature = torch.max(features, dim=1)[0]

        # 输出预测值
        class_logits = self.classifier(global_feature)
        bbox_pred = self.bbox_regressor(global_feature)

        return {
            'class_logits': class_logits,
            'bbox_pred': bbox_pred
        }


class PointCloudProcessor:
    """
    点云滤波器与预处理工具类。
    实现去除地表噪声、体素格子降采样、点云正则化等数据清洗手段。
    """

    def __init__(self, voxel_size: float = 0.1, max_points: int = 120000):
        """
        初始化点云处理器。

        Args:
            voxel_size: 体素网格下采样的体素长度 (米)
            max_points: 算法允许保留的最大点云数量
        """
        self.voxel_size = voxel_size
        self.max_points = max_points
        self.model = None

    def preprocess(self, points: np.ndarray) -> np.ndarray:
        """
        对 CARLA 输出的原始点云数据执行清洗和归一化处理。

        Args:
            points: 原始雷达采集点云数组 (N, 3+)

        Returns:
            过滤及归一化后的点云矩阵
        """
        if points is None or len(points) == 0:
            return np.zeros((1, 3))

        # 只提取 X, Y, Z 三维坐标
        if points.shape[1] > 3:
            points = points[:, :3]

        # 1. 过滤车底道路地面噪点 (保留高度 z > 0.1m 的实体障碍物点)
        points = points[points[:, 2] > 0.1]

        # 2. 限制水平感知野包络 (滤除 50 米外的无效远端稀疏点)
        distance = np.linalg.norm(points[:, :2], axis=1)
        points = points[distance < 50.0]

        # 3. 如果点云密度偏高，则进行随机降采样以保障系统实时帧率
        if len(points) > self.max_points:
            indices = np.random.choice(len(points), self.max_points, replace=False)
            points = points[indices]

        # 4. 坐标中心化去心与归一化
        points = points - points.mean(axis=0)
        max_dist = np.max(np.linalg.norm(points, axis=1))
        if max_dist > 0:
            points = points / max_dist

        return points

    def voxel_downsample(self, points: np.ndarray) -> np.ndarray:
        """
        体素格子采样算法 (Voxel Grid Downsampling)。
        在三维空间划分小立体块 (体素)，每个块内只保留一个特征代表点，大幅降低点云密度的同时保持均匀物理间隔。
        """
        if len(points) == 0:
            return points

        # 1. 离散化投影到体素单元格索引
        voxel_indices = (points / self.voxel_size).astype(int)

        # 2. 对每个栅格提取唯一的代表点索引
        unique_voxels, indices = np.unique(voxel_indices, axis=0, return_index=True)

        return points[indices]

    def load_model(self, model_path: str = None):
        """载入 PointNet++ 模型检查点"""
        self.model = PointNetSegmentation(num_classes=8)
        if model_path:
            try:
                self.model.load_state_dict(torch.load(model_path))
            except FileNotFoundError:
                print(f"【感知模块】未找到指定的 3D 点云神经网络模型文件: {model_path}")

    def detect_objects(self, points: np.ndarray) -> List[dict]:
        """
        在清洗后的 3D 点云中执行神经网络前向回归，预测障碍物边界框。

        Args:
            points: 预处理后的点云

        Returns:
            含检测类别、置信度和 3D 物理边界框信息的物体字典列表
        """
        if self.model is None:
            return []

        # 张量包装
        points_tensor = torch.FloatTensor(points).unsqueeze(0)

        # 神经网络前向推演
        with torch.no_grad():
            outputs = self.model(points_tensor)

        # 转化 Softmax 解码概率
        class_probs = F.softmax(outputs['class_logits'], dim=-1)
        bbox = outputs['bbox_pred'].numpy()[0]

        class_id = torch.argmax(class_probs, dim=-1).item()
        confidence = class_probs[0, class_id].item()

        return [{
            'class_id': class_id,
            'confidence': confidence,
            'bbox_3d': bbox.tolist()
        }]
