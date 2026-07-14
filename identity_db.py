# -*- coding: utf-8 -*-
"""
人物身份数据库（文件夹存储版）

存储方式：
  models_dir/
    ├── 人物A.pkl     { "name": "人物A", "embeddings": [np.ndarray, ...] }
    ├── 人物B.pkl
    └── 人物C.pkl

每个人物单独保存为一个模型文件，符合“所有人脸模型保存到一个单独的文件夹”的要求，
也方便单独增删、备份、迁移某一个人物的模型，而不影响其他人物。

关于“模型微调”的实现原理说明见 auto_pipeline.py 顶部注释。
"""
import os
import re
import pickle
import numpy as np

from utils import cosine_similarity


def _safe_filename(name):
    """将人物姓名转换为安全的文件名（去除路径分隔符等非法字符）"""
    name = name.strip()
    name = re.sub(r'[\\/:*?"<>|]', "_", name)
    return name


class IdentityDB:
    def __init__(self, models_dir="models"):
        self.models_dir = models_dir
        os.makedirs(self.models_dir, exist_ok=True)
        # name -> List[np.ndarray]
        self.identities = {}
        self.load()

    # ------------------------------------------------------------ 持久化
    def _path_for(self, name):
        return os.path.join(self.models_dir, _safe_filename(name) + ".pkl")

    def load(self):
        """从 models_dir 中扫描所有 .pkl 文件，加载为内存中的身份字典"""
        self.identities = {}
        if not os.path.isdir(self.models_dir):
            return
        for fn in os.listdir(self.models_dir):
            if not fn.lower().endswith(".pkl"):
                continue
            fp = os.path.join(self.models_dir, fn)
            try:
                with open(fp, "rb") as f:
                    data = pickle.load(f)
                name = data.get("name", os.path.splitext(fn)[0])
                embeddings = [np.asarray(e, dtype=np.float32) for e in data.get("embeddings", [])]
                self.identities[name] = embeddings
            except Exception:
                continue

    def set_models_dir(self, models_dir):
        """切换模型文件夹并重新加载"""
        self.models_dir = models_dir
        os.makedirs(self.models_dir, exist_ok=True)
        self.load()

    # ------------------------------------------------------------ 增删改查
    def add_person(self, name, embeddings, overwrite=True):
        """
        注册/更新一个人物，并立即写入独立的模型文件 models_dir/姓名.pkl
        overwrite: True 覆盖该人物已有模型；False 则与已有记录合并追加
        """
        embeddings = [np.asarray(e, dtype=np.float32) for e in embeddings]
        if overwrite or name not in self.identities:
            self.identities[name] = embeddings
        else:
            self.identities[name].extend(embeddings)

        with open(self._path_for(name), "wb") as f:
            pickle.dump({"name": name, "embeddings": self.identities[name]}, f)

    def remove_person(self, name):
        if name in self.identities:
            del self.identities[name]
        fp = self._path_for(name)
        if os.path.exists(fp):
            os.remove(fp)

    def list_people(self):
        """返回 {姓名: 已注册样本数量}"""
        return {name: len(embs) for name, embs in self.identities.items()}

    def match(self, embedding, threshold=0.45):
        """
        将输入的人脸特征向量与库中所有人物比对，返回最相似的人物。
        返回: (matched_name or None, best_score)
        """
        best_name, best_score = None, -1.0
        for name, embs in self.identities.items():
            for e in embs:
                score = cosine_similarity(embedding, e)
                if score > best_score:
                    best_score = score
                    best_name = name
        if best_name is not None and best_score >= threshold:
            return best_name, best_score
        return None, best_score
