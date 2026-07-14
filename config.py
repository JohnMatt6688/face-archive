# -*- coding: utf-8 -*-
"""
配置文件：集中管理所有魔法数字和可配置参数
"""
from dataclasses import dataclass
from typing import Tuple


@dataclass
class Config:
    """全局配置类"""
    
    # ==================== 图像相关 ====================
    IMAGE_EXTS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
    
    # ==================== 人脸检测 ====================
    FACE_MODEL_NAME: str = "buffalo_l"  # InsightFace 模型名称
    FACE_DET_SIZE: Tuple[int, int] = (640, 640)  # 检测输入分辨率
    MIN_DET_SCORE: float = 0.5  # 人脸检测置信度阈值
    
    # ==================== 聚类算法 ====================
    CLUSTER_THRESHOLD: float = 0.55  # 聚类相似度阈值
    CLUSTER_MIN_SAMPLES: int = 3  # 最小人脸样本数（少于该值跳过聚类）
    MAX_EMBEDDINGS_KEPT: int = 40  # 每个身份保留的最大特征向量数
    
    # ==================== 采样策略 ====================
    SAMPLE_MIN: int = 50  # 每人随机抽样最小张数
    SAMPLE_MAX: int = 100  # 每人随机抽样最大张数
    
    # ==================== 匹配识别 ====================
    MATCH_THRESHOLD: float = 0.45  # 归档匹配相似度阈值
    
    # ==================== 性能优化 ====================
    BATCH_SIZE: int = 32  # 批量推理批次大小
    USE_GPU: bool = True  # 是否使用 GPU 加速
    
    # ==================== 文件处理 ====================
    PRESERVE_EXIF: bool = True  # 是否保留 EXIF 元数据
    TAG_FILENAME: bool = True  # 是否在输出文件名前加人物姓名标签
    COPY_MODE: str = "copy"  # "copy" 或 "move"
    
    # ==================== 缓存与增量 ====================
    ENABLE_CACHE: bool = True  # 是否启用文件哈希缓存
    CACHE_FILE: str = ".face_cache.json"  # 缓存文件名
    
    # ==================== 去重策略 ====================
    ALLOW_DUPLICATES: bool = False  # 是否允许同一照片出现在多个人物文件夹
    
    # ==================== 界面与日志 ====================
    LOG_LEVEL: str = "INFO"  # 日志级别：DEBUG, INFO, WARNING, ERROR
    SHOW_PROGRESS_BAR: bool = True  # 是否显示进度条
    SHOW_ETA: bool = True  # 是否显示预计剩余时间


# 默认配置实例
DEFAULT_CONFIG = Config()
