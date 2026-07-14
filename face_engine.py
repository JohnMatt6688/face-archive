# -*- coding: utf-8 -*-
"""
人脸特征提取引擎
使用 InsightFace（buffalo_l，内部为 ArcFace 系列模型）完成人脸检测 + 512 维特征向量提取。
InsightFace 首次运行时会自动从官方源下载模型权重到 ~/.insightface/models/，
需要设备可联网；若已离线下载过模型，则无需再次联网。
"""
import numpy as np


class FaceEngine:
    def __init__(self, model_name="buffalo_l", det_size=(640, 640), log_fn=print):
        """
        model_name: InsightFace 预置模型包名称，buffalo_l 精度较高，
                    显存/内存有限的机器可换成更轻量的 buffalo_s。
        det_size:   检测阶段输入分辨率，越大越精细但越慢。
        """
        self.log = log_fn
        self._prepare(model_name, det_size)

    def _prepare(self, model_name, det_size):
        from insightface.app import FaceAnalysis
        import onnxruntime as ort

        providers = ort.get_available_providers()
        use_gpu = "CUDAExecutionProvider" in providers
        ctx_id = 0 if use_gpu else -1

        self.log(f"[初始化] 可用推理后端: {providers}")
        self.log(f"[初始化] 使用 {'GPU' if use_gpu else 'CPU'} 进行推理")
        self.log(f"[初始化] 正在加载预训练模型 {model_name} ...")

        self.app = FaceAnalysis(name=model_name)
        self.app.prepare(ctx_id=ctx_id, det_size=det_size)

        self.log("[初始化] 模型加载完成")

    def get_faces(self, image_bgr):
        """
        输入：BGR 格式的 numpy 图像（cv2 格式）
        输出：InsightFace Face 对象列表，每个对象包含：
              .bbox        人脸框
              .kps         5 个关键点
              .det_score   检测置信度
              .embedding   512 维归一化特征向量 (numpy.ndarray, float32)
        """
        if image_bgr is None:
            return []
        return self.app.get(image_bgr)

    def get_embeddings(self, image_bgr):
        """仅返回图像中所有人脸的特征向量列表（去掉其他附加信息）"""
        faces = self.get_faces(image_bgr)
        return [f.embedding.astype(np.float32) for f in faces if f.embedding is not None]
