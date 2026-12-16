"""
车载 YOLOv8 目标检测算法模块
实现对相机 RGB 图像中的车辆、行人、红绿灯和交通标识符的识别，并支持利用深度图估算障碍物的 3D 物理位置。
"""
import numpy as np
import cv2
from typing import List, Dict, Tuple
from dataclasses import dataclass


@dataclass
class Detection:
    """
    目标检测结果数据类。
    存储目标的边界框、类别标签、类别名称和置信度分值。
    """
    bbox: Tuple[int, int, int, int]  # 二维边界框像素坐标 (x1, y1, x2, y2)
    class_id: int                    # 类别离散 ID
    class_name: str                  # 类别中文/英文名称描述
    confidence: float                # 检测置信度 (0.0 ~ 1.0)


class ObjectDetector:
    """
    基于 YOLOv8 的深度学习多目标检测器类。
    """

    def __init__(self, model_path: str = 'yolov8n.pt', confidence: float = 0.5,
                 iou_threshold: float = 0.45):
        """
        初始化目标检测器。

        Args:
            model_path: YOLOv8 模型权重文件的相对/绝对路径
            confidence: 目标置信度阈值 (低于此值则过滤)
            iou_threshold: 非极大值抑制 (NMS) 的 IoU 重叠阈值
        """
        self.model_path = model_path
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.model = None

        # 二级过滤：只保留自动驾驶/道路行车相关的 COCO 数据集类别，屏蔽无关类型以提高效率
        self.driving_classes = {
            0: 'person',        # 行人
            1: 'bicycle',       # 自行车
            2: 'car',           # 乘用车
            3: 'motorcycle',    # 摩托车
            5: 'bus',           # 公共汽车
            7: 'truck',         # 货车
            9: 'traffic_light', # 红绿灯
            11: 'stop_sign',    # 停车标志
        }

    def load_model(self):
        """
        加载 YOLOv8 神经网络模型。
        如果当前 Python 环境中未安装 ultralytics，则会打印警告并优雅降级为 Mock 检测模式。
        """
        try:
            from ultralytics import YOLO
            self.model = YOLO(self.model_path)
            print(f"【感知模块】YOLOv8 深度学习模型加载成功: {self.model_path}")
        except ImportError:
            print("【警告】检测到当前环境未安装 ultralytics (YOLOv8 依赖)。感知模块将以降级模拟模式运行。")
            self.model = None

    def detect(self, image: np.ndarray) -> List[Detection]:
        """
        对输入的 RGB 图像执行神经网络前向推理。

        Args:
            image: 原始 RGB 彩色图像，形状为 (H, W, 3)

        Returns:
            检测结果 Detection 数据类对象列表
        """
        if self.model is None:
            self.load_model()

        # 降级防御
        if self.model is None:
            return []

        # 执行神经网络前向推理 (屏蔽 verbose 日志打印以保持终端整洁)
        results = self.model(image, conf=self.confidence, iou=self.iou_threshold, verbose=False)

        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                # 只保留与智能体决策紧密相关的道路实体目标
                if class_id in self.driving_classes:
                    detection = Detection(
                        bbox=(x1, y1, x2, y2),
                        class_id=class_id,
                        class_name=self.driving_classes[class_id],
                        confidence=confidence
                    )
                    detections.append(detection)

        return detections

    def draw_detections(self, image: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """
        在图像上绘制二维边界框和分类标签，用于多媒体可视化呈现。

        Args:
            image: 原始图像
            detections: 目标检测结果列表

        Returns:
            绘制完成的叠加图像
        """
        output = image.copy()

        # 为不同种类的道路交通实体设定专门的可视化色彩
        colors = {
            'person': (255, 0, 0),        # 行人 -> 红色
            'car': (0, 255, 0),           # 汽车 -> 绿色
            'bicycle': (0, 0, 255),       # 自行车 -> 蓝色
            'motorcycle': (255, 255, 0),  # 摩托车 -> 黄色
            'bus': (255, 0, 255),         # 巴士 -> 洋红
            'truck': (0, 255, 255),       # 货车 -> 青色
            'traffic_light': (128, 128, 0),# 红绿灯 -> 橄榄绿
            'stop_sign': (128, 0, 128),   # 停车牌 -> 紫色
        }

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = colors.get(det.class_name, (255, 255, 255))

            # 1. 绘制检测边界方框
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

            # 2. 绘制上方分类文本与置信度数值
            label = f"{det.class_name}: {det.confidence:.2f}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(output, (x1, y1 - h - 10), (x1 + w, y1), color, -1)
            cv2.putText(output, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return output

    def get_3d_positions(self, detections: List[Detection],
                          depth_image: np.ndarray) -> List[np.ndarray]:
        """
        结合相机深度图 (Depth Map)，粗略估算目标在车体局域坐标系下的 3D 物理位置。

        Args:
            detections: 检测结果列表
            depth_image: 对齐后的单通道深度距离图像，形状为 (H, W)

        Returns:
            由目标的 3D 局域坐标 [X向距离, Y向距离, Z向距离] 组成的列表
        """
        positions = []

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            # 计算目标的 2D 包围框中心像素坐标
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            # 获取中心点的测量深度值
            if 0 <= cy < depth_image.shape[0] and 0 <= cx < depth_image.shape[1]:
                depth = depth_image[cy, cx]
                # 近似估算 3D 投影坐标 (实际高精度场景通常需要结合相机内参矩阵 FX, FY, CX, CY 计算)
                x_3d = cx * depth / 1000.0
                y_3d = cy * depth / 1000.0
                z_3d = depth
                positions.append(np.array([x_3d, y_3d, z_3d]))
            else:
                positions.append(np.zeros(3))

        return positions
