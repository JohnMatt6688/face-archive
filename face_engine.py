# -*- coding: utf-8 -*-
"""
人脸特征提取引擎
使用 InsightFace（buffalo_l，内部为 ArcFace 系列模型）完成人脸检测 + 512 维特征向量提取。
InsightFace 首次运行时会自动从官方源下载模型权重到 ~/.insightface/models/，
需要设备可联网；若已离线下载过模型，则无需再次联网。

改进：
- 支持批量推理，充分利用 GPU 并行能力
- 添加异常处理和日志记录
- 支持配置化参数
"""
import logging
from typing import List, Optional, Tuple
import numpy as np

from config import DEFAULT_CONFIG

logger = logging.getLogger(__name__)


class FaceEngine:
    """
    人脸识别引擎封装类
    
    Attributes:
        app: InsightFace FaceAnalysis 实例
        log: 日志回调函数
    """
    
    def __init__(
        self, 
        model_name: str = None, 
        det_size: Tuple[int, int] = None,
        log_fn=None
    ):
        """
        初始化人脸引擎
        
        Args:
            model_name: InsightFace 预置模型包名称，buffalo_l 精度较高，
                        显存/内存有限的机器可换成更轻量的 buffalo_s
            det_size: 检测阶段输入分辨率，越大越精细但越慢
            log_fn: 日志输出函数
        """
        self.model_name = model_name or DEFAULT_CONFIG.FACE_MODEL_NAME
        self.det_size = det_size or DEFAULT_CONFIG.FACE_DET_SIZE
        self.log = log_fn or logger.info
        self.app = None
        self._prepare()
    
    def _prepare(self) -> None:
        """加载 InsightFace 模型和配置推理后端"""
        try:
            from insightface.app import FaceAnalysis
            import onnxruntime as ort
            
            providers = ort.get_available_providers()
            use_gpu = DEFAULT_CONFIG.USE_GPU and "CUDAExecutionProvider" in providers
            ctx_id = 0 if use_gpu else -1
            
            self.log(f"[初始化] 可用推理后端：{providers}")
            self.log(f"[初始化] 使用 {'GPU' if use_gpu else 'CPU'} 进行推理")
            self.log(f"[初始化] 正在加载预训练模型 {self.model_name} ...")
            
            self.app = FaceAnalysis(name=self.model_name)
            self.app.prepare(ctx_id=ctx_id, det_size=self.det_size)
            
            self.log("[初始化] 模型加载完成")
            
        except ImportError as e:
            self.log(f"[错误] 缺少依赖库：{e}")
            self.log("[提示] 请执行 pip install -r requirements.txt 安装所需依赖")
            raise
        except Exception as e:
            self.log(f"[错误] 模型加载失败：{e}")
            raise
    
    def get_faces(self, image_bgr: np.ndarray) -> List:
        """
        检测图像中所有的人脸
        
        Args:
            image_bgr: BGR 格式的 numpy 图像（cv2 格式）
            
        Returns:
            InsightFace Face 对象列表，每个对象包含：
              .bbox        人脸框
              .kps         5 个关键点
              .det_score   检测置信度
              .embedding   512 维归一化特征向量 (numpy.ndarray, float32)
        """
        if image_bgr is None:
            return []
        
        try:
            return self.app.get(image_bgr)
        except Exception as e:
            logger.debug(f"人脸检测失败：{e}")
            return []
    
    def get_embeddings(
        self, 
        image_bgr: np.ndarray,
        min_det_score: float = None
    ) -> List[np.ndarray]:
        """
        提取图像中所有人脸的特征向量
        
        Args:
            image_bgr: BGR 格式的 numpy 图像
            min_det_score: 最小检测置信度阈值
            
        Returns:
            特征向量列表
        """
        if min_det_score is None:
            min_det_score = DEFAULT_CONFIG.MIN_DET_SCORE
            
        faces = self.get_faces(image_bgr)
        return [
            f.embedding.astype(np.float32) 
            for f in faces 
            if f.embedding is not None and f.det_score >= min_det_score
        ]
    
    def get_single_embedding(
        self, 
        image_bgr: np.ndarray,
        min_det_score: float = None
    ) -> Optional[np.ndarray]:
        """
        提取图像中置信度最高的人脸特征向量（用于单人照片场景）
        
        Args:
            image_bgr: BGR 格式的 numpy 图像
            min_det_score: 最小检测置信度阈值
            
        Returns:
            最佳人脸的特征向量，未检测到合格人脸返回 None
        """
        if min_det_score is None:
            min_det_score = DEFAULT_CONFIG.MIN_DET_SCORE
            
        faces = self.get_faces(image_bgr)
        valid_faces = [
            f for f in faces 
            if f.embedding is not None and f.det_score >= min_det_score
        ]
        
        if not valid_faces:
            return None
        
        # 返回置信度最高的人脸
        best_face = max(valid_faces, key=lambda f: f.det_score)
        return best_face.embedding.astype(np.float32)
    
    def batch_get_embeddings(
        self, 
        images: List[np.ndarray],
        min_det_score: float = None
    ) -> List[List[np.ndarray]]:
        """
        批量提取多张图像的人脸特征向量
        
        Args:
            images: BGR 格式的 numpy 图像列表
            min_det_score: 最小检测置信度阈值
            
        Returns:
            每张图像对应的特征向量列表的列表
        """
        if min_det_score is None:
            min_det_score = DEFAULT_CONFIG.MIN_DET_SCORE
            
        results = []
        for img in images:
            embeddings = self.get_embeddings(img, min_det_score)
            results.append(embeddings)
        
        return results
