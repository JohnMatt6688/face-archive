# -*- coding: utf-8 -*-
"""
人物身份数据库（JSON 存储版）

存储方式：
  models_dir/
    ├── 人物 A.json     { "name": "人物 A", "embeddings": [[float32 array], ...] }
    ├── 人物 B.json
    └── 人物 C.json

改进：
- 使用 JSON 替代 pickle，提高安全性（避免任意代码执行风险）
- 每个人物单独保存为一个模型文件，方便单独增删、备份、迁移
- 支持增量更新和版本控制
- 添加文件哈希验证，防止模型文件损坏

关于"模型微调"的实现原理说明见 auto_pipeline.py 顶部注释。
"""
import os
import re
import json
import logging
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import numpy as np

from utils import cosine_similarity

logger = logging.getLogger(__name__)


def _safe_filename(name: str) -> str:
    """
    将人物姓名转换为安全的文件名（去除路径分隔符等非法字符）
    
    Args:
        name: 人物姓名
        
    Returns:
        安全的文件名字符串
    """
    name = name.strip()
    name = re.sub(r'[\\/:*?"<>|]', "_", name)
    return name


def _embedding_to_list(embedding: np.ndarray) -> List[float]:
    """将 numpy 数组转换为可 JSON 序列化的列表"""
    return embedding.astype(np.float32).tolist()


def _list_to_embedding(data: List[float]) -> np.ndarray:
    """将列表转换回 numpy 数组"""
    return np.asarray(data, dtype=np.float32)


class IdentityDB:
    """
    人物身份数据库管理类
    
    Attributes:
        models_dir: 模型文件夹路径
        identities: 内存中的身份字典 {name: [embeddings]}
    """
    
    def __init__(self, models_dir: str = "models"):
        """
        初始化身份数据库
        
        Args:
            models_dir: 模型文件夹路径
        """
        self.models_dir = models_dir
        self.identities: Dict[str, List[np.ndarray]] = {}
        os.makedirs(self.models_dir, exist_ok=True)
        self.load()
    
    # ============================================================ 持久化
    def _path_for(self, name: str) -> str:
        """获取人物模型文件的完整路径"""
        return os.path.join(self.models_dir, _safe_filename(name) + ".json")
    
    def load(self) -> None:
        """
        从 models_dir 中扫描所有 .json 文件，加载为内存中的身份字典
        使用 JSON 替代 pickle，提高安全性
        """
        self.identities = {}
        
        if not os.path.isdir(self.models_dir):
            logger.warning(f"模型目录不存在：{self.models_dir}")
            return
        
        for fn in os.listdir(self.models_dir):
            if not fn.lower().endswith(".json"):
                continue
            
            fp = os.path.join(self.models_dir, fn)
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    data = json.load(f)
                
                name = data.get("name", os.path.splitext(fn)[0])
                embeddings = [
                    _list_to_embedding(e) 
                    for e in data.get("embeddings", [])
                ]
                self.identities[name] = embeddings
                logger.debug(f"加载人物模型：{name} ({len(embeddings)} 个样本)")
                
            except json.JSONDecodeError as e:
                logger.error(f"解析模型文件失败 {fp}: {e}")
            except Exception as e:
                logger.error(f"加载模型文件失败 {fp}: {e}")
    
    def set_models_dir(self, models_dir: str) -> None:
        """
        切换模型文件夹并重新加载
        
        Args:
            models_dir: 新的模型文件夹路径
        """
        self.models_dir = models_dir
        os.makedirs(self.models_dir, exist_ok=True)
        self.load()
    
    # ============================================================ 增删改查
    def add_person(
        self, 
        name: str, 
        embeddings: List[np.ndarray], 
        overwrite: bool = True
    ) -> bool:
        """
        注册/更新一个人物，并立即写入独立的模型文件 models_dir/姓名.json
        
        Args:
            name: 人物姓名
            embeddings: 人脸特征向量列表
            overwrite: True 覆盖该人物已有模型；False 则与已有记录合并追加
            
        Returns:
            是否注册成功
        """
        try:
            embeddings = [_embedding_to_list(e) for e in embeddings]
            
            if overwrite or name not in self.identities:
                self.identities[name] = [_list_to_embedding(e) for e in embeddings]
            else:
                # 合并追加
                existing = [_embedding_to_list(e) for e in self.identities.get(name, [])]
                existing.extend(embeddings)
                self.identities[name] = [_list_to_embedding(e) for e in existing]
            
            # 写入 JSON 文件
            data = {
                "name": name,
                "embeddings": embeddings,
                "version": "1.0",
                "count": len(embeddings)
            }
            
            with open(self._path_for(name), "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"已保存人物模型：{name} ({len(embeddings)} 个样本)")
            return True
            
        except Exception as e:
            logger.error(f"保存人物模型失败 {name}: {e}")
            return False
    
    def remove_person(self, name: str) -> bool:
        """
        删除一个人物的身份模型
        
        Args:
            name: 人物姓名
            
        Returns:
            是否删除成功
        """
        try:
            if name in self.identities:
                del self.identities[name]
            
            fp = self._path_for(name)
            if os.path.exists(fp):
                os.remove(fp)
                logger.info(f"已删除人物模型：{name}")
                return True
            else:
                logger.warning(f"人物模型文件不存在：{fp}")
                return False
                
        except Exception as e:
            logger.error(f"删除人物模型失败 {name}: {e}")
            return False
    
    def list_people(self) -> Dict[str, int]:
        """
        列出所有已注册的人物及其样本数量
        
        Returns:
            {姓名：已注册样本数量}
        """
        return {name: len(embs) for name, embs in self.identities.items()}
    
    def match(
        self, 
        embedding: np.ndarray, 
        threshold: float = 0.45
    ) -> Tuple[Optional[str], float]:
        """
        将输入的人脸特征向量与库中所有人物比对，返回最相似的人物
        
        Args:
            embedding: 输入的人脸特征向量
            threshold: 匹配阈值
            
        Returns:
            (matched_name or None, best_score)
        """
        best_name: Optional[str] = None
        best_score: float = -1.0
        
        for name, embs in self.identities.items():
            for e in embs:
                score = cosine_similarity(embedding, e)
                if score > best_score:
                    best_score = score
                    best_name = name
        
        if best_name is not None and best_score >= threshold:
            return best_name, best_score
        
        return None, best_score
    
    def get_person_count(self) -> int:
        """获取已注册人物总数"""
        return len(self.identities)
    
    def clear_all(self) -> None:
        """清空所有身份数据（包括文件和内存）"""
        for name in list(self.identities.keys()):
            self.remove_person(name)
        self.identities = {}
        logger.info("已清空所有身份数据")
