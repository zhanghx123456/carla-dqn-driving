"""
多传感器融合感知算法模块
实现相机 RGB 二维目标检测结果与三维激光点云 3D 检测结果的空间与概率匹配融合，
计算综合障碍物地图，用于规划决策层进行局部动态避障。
"""
import numpy as np
from typing import List, Dict, Tuple
from .object_detection import Detection
from .point_cloud import PointCloudProcessor


class SensorFusion:
    """
    多源传感器感知融合系统。
    用于匹配相机图像识别出的物体类别与激光雷达测得的 3D 绝对空间深度坐标。
    """

    def __init__(self, iou_threshold: float = 0.3):
        """
        初始化传感器融合组件。

        Args:
            iou_threshold: 用于匹配 2D 与 3D 边界框的交并比 (IoU) 匹配阈值
        """
        self.iou_threshold = iou_threshold
        self.object_detector = None
        self.point_cloud_processor = None

    def initialize(self):
        """
        初始化子感知模块 (加载深度学习模型)。
        """
        from .object_detection import ObjectDetector
        self.object_detector = ObjectDetector()
        self.object_detector.load_model()

        self.point_cloud_processor = PointCloudProcessor()

    def fuse_detections(self, camera_detections: List[Detection],
                        lidar_detections: List[dict],
                        camera_to_lidar_transform: np.ndarray = None) -> List[dict]:
        """
        融合相机 2D 目标检测包围框与激光雷达 3D 障碍物点云边界框。

        Args:
            camera_detections: 相机 RGB 图像预测出的 2D 目标边界框
            lidar_detections: 激光雷达点云预测出的 3D 物体物理边界框
            camera_to_lidar_transform: 相机坐标系与雷达坐标系之间的外参变换矩阵

        Returns:
            融合处理后的物体列表，结合了类别属性以及 3D 物理大小和物理坐标
        """
        if camera_to_lidar_transform is None:
            camera_to_lidar_transform = np.eye(4)

        fused = []

        # 双循环执行 2D 检测框与 3D 点云检测框的关联匹配 (二分匹配简化)
        for cam_det in camera_detections:
            best_match = None
            best_iou = 0

            for lidar_det in lidar_detections:
                iou = self._compute_iou_3d(cam_det, lidar_det)
                if iou > best_iou:
                    best_iou = iou
                    best_match = lidar_det

            # 匹配成功，合并两者信息
            if best_iou > self.iou_threshold:
                fused.append({
                    'bbox_2d': cam_det.bbox,
                    'class_name': cam_det.class_name,
                    'confidence_2d': cam_det.confidence,
                    'bbox_3d': best_match['bbox_3d'],
                    'confidence_3d': best_match['confidence'],
                    'source': 'fused'  # 数据源标签为融合数据
                })
            else:
                # 未匹配到对应雷达点，降级为纯相机视觉检测结果 (无高精度 3D 距离)
                fused.append({
                    'bbox_2d': cam_det.bbox,
                    'class_name': cam_det.class_name,
                    'confidence_2d': cam_det.confidence,
                    'bbox_3d': None,
                    'confidence_3d': None,
                    'source': 'camera_only'
                })

        # 补录仅有激光雷达点云检测到、而相机漏检的物体 (通常是非标动态障碍物)
        for lidar_det in lidar_detections:
            if not self._is_matched(lidar_det, fused):
                fused.append({
                    'bbox_2d': None,
                    'class_name': 'unknown',
                    'confidence_2d': None,
                    'bbox_3d': lidar_det['bbox_3d'],
                    'confidence_3d': lidar_det['confidence'],
                    'source': 'lidar_only'
                })

        return fused

    def _compute_iou_3d(self, camera_det: Detection, lidar_det: dict) -> float:
        """
        计算 2D 视觉像素框与 3D 雷达点云框在二维成像平面下的交并比 (IoU)。
        简化版：在此使用模拟匹配值，生产环境通常使用针孔相机透视投影将 3D 点映射至像素平面求解。
        """
        return np.random.random() * 0.5

    def _is_matched(self, lidar_det: dict, fused_list: List[dict]) -> bool:
        """检查某个点云检测目标是否已经和视觉目标匹配"""
        for fused in fused_list:
            if fused.get('bbox_3d') == lidar_det['bbox_3d']:
                return True
        return False

    def process(self, image: np.ndarray, lidar_points: np.ndarray) -> List[dict]:
        """
        同步输入一帧彩色图像与激光点云数据，执行融合检测解算流水线。

        Args:
            image: 图像数据 (H, W, 3)
            lidar_points: 雷达点云数据

        Returns:
            融合处理后的障碍物实体字典列表
        """
        # 1. 提取视觉特征
        camera_dets = []
        if self.object_detector:
            camera_dets = self.object_detector.detect(image)

        # 2. 提取雷达 3D 特征
        lidar_dets = []
        if self.point_cloud_processor:
            processed_points = self.point_cloud_processor.preprocess(lidar_points)
            lidar_dets = self.point_cloud_processor.detect_objects(processed_points)

        # 3. 关联匹配与融合
        fused = self.fuse_detections(camera_dets, lidar_dets)

        return fused

    def get_obstacles(self, fused_detections: List[dict]) -> List[np.ndarray]:
        """
        从融合数据中抽离出障碍物在车体局域系下的三维质心坐标列表，供避障规划层调用。
        """
        obstacles = []

        for det in fused_detections:
            if det['bbox_3d'] is not None:
                bbox_3d = det['bbox_3d']
                if len(bbox_3d) >= 3:
                    obstacles.append(np.array(bbox_3d[:3]))

        return obstacles

    def get_obstacle_map(self, obstacles: List[np.ndarray],
                          map_size: Tuple[int, int] = (100, 100),
                          resolution: float = 0.5) -> np.ndarray:
        """
        将提取出的障碍物 3D 绝对物理空间坐标投影转换为二维局部占据栅格地图 (Occupancy Grid Map)。

        Args:
            obstacles: 3D 障碍物坐标位置列表
            map_size: 栅格地图大小 (网格单元行数, 网格单元列数)
            resolution: 网格单元的物理分辨率大小 (米/格)

        Returns:
            局部占据栅格地图 (0 表示自由，1 表示障碍物不可行)
        """
        obstacle_map = np.zeros(map_size, dtype=np.float32)
        center_x, center_y = map_size[0] // 2, map_size[1] // 2

        for obs in obstacles:
            # 车身物理空间距离转换为栅格网格点阵坐标
            grid_x = int(center_x + obs[0] / resolution)
            grid_y = int(center_y + obs[1] / resolution)

            # 在界限内标记为有障碍覆盖占据
            if 0 <= grid_x < map_size[0] and 0 <= grid_y < map_size[1]:
                obstacle_map[grid_x, grid_y] = 1.0

        return obstacle_map
