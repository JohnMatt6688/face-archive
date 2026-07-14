# -*- coding: utf-8 -*-
"""
通用工具函数
提供文件处理、图像操作、相似度计算等基础功能
支持 EXIF 保留、文件哈希缓存、增量更新等高级特性
"""
import os
import json
import hashlib
import logging
from typing import List, Optional, Dict, Any
from pathlib import Path

import numpy as np
import cv2

try:
    from PIL import Image
    from PIL.ExifTags import TAGS
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

from config import DEFAULT_CONFIG, Config

# 配置日志系统
logger = logging.getLogger(__name__)

IMAGE_EXTS = DEFAULT_CONFIG.IMAGE_EXTS


def setup_logging(level: str = "INFO", log_file: Optional[str] = None) -> None:
    """
    配置日志系统
    
    Args:
        level: 日志级别 (DEBUG, INFO, WARNING, ERROR)
        log_file: 可选的日志文件路径，不指定则输出到控制台
    """
    log_level = getattr(logging, level.upper(), logging.INFO)
    
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding='utf-8'))
    
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=handlers
    )


def compute_file_hash(filepath: str) -> str:
    """
    计算文件的 SHA256 哈希值，用于增量更新检测
    
    Args:
        filepath: 文件路径
        
    Returns:
        文件的十六进制哈希字符串
    """
    sha256_hash = hashlib.sha256()
    try:
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                sha256_hash.update(chunk)
        return sha256_hash.hexdigest()
    except Exception as e:
        logger.error(f"计算文件哈希失败 {filepath}: {e}")
        return ""


def load_cache(cache_file: str) -> Dict[str, Any]:
    """
    加载缓存文件
    
    Args:
        cache_file: 缓存文件路径
        
    Returns:
        缓存字典，包含文件哈希和对应的处理结果
    """
    if not os.path.exists(cache_file):
        return {}
    try:
        with open(cache_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"加载缓存失败 {cache_file}: {e}")
        return {}


def save_cache(cache: Dict[str, Any], cache_file: str) -> bool:
    """
    保存缓存到文件
    
    Args:
        cache: 缓存字典
        cache_file: 缓存文件路径
        
    Returns:
        是否保存成功
    """
    try:
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        logger.error(f"保存缓存失败 {cache_file}: {e}")
        return False


def imread_unicode(path: str) -> Optional[np.ndarray]:
    """
    使用 cv2 读取图片，兼容包含中文 / 特殊字符的文件路径。
    Windows 下 cv2.imread 对非 ASCII 路径经常读取失败，因此改用二进制读入再解码。
    
    Args:
        path: 图片文件路径
        
    Returns:
        BGR 格式的 numpy 数组，读取失败返回 None
    """
    try:
        with open(path, "rb") as f:
            data = f.read()
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        logger.debug(f"读取图片失败 {path}: {e}")
        return None


def extract_exif(image_path: str) -> Dict[str, Any]:
    """
    提取图片的 EXIF 元数据
    
    Args:
        image_path: 图片文件路径
        
    Returns:
        EXIF 信息字典
    """
    if not PIL_AVAILABLE:
        return {}
    
    try:
        with Image.open(image_path) as img:
            exif_data = img._getexif()
            if not exif_data:
                return {}
            
            exif_dict = {}
            for tag_id, value in exif_data.items():
                tag = TAGS.get(tag_id, tag_id)
                # 跳过二进制数据
                if isinstance(value, bytes):
                    continue
                exif_dict[tag] = value
            return exif_dict
    except Exception as e:
        logger.debug(f"提取 EXIF 失败 {image_path}: {e}")
        return {}


def preserve_exif_on_copy(src_path: str, dest_path: str) -> bool:
    """
    复制图片时保留 EXIF 元数据
    
    Args:
        src_path: 源文件路径
        dest_path: 目标文件路径
        
    Returns:
        是否复制成功
    """
    if not PIL_AVAILABLE or not DEFAULT_CONFIG.PRESERVE_EXIF:
        # 回退到普通复制
        try:
            import shutil
            shutil.copy2(src_path, dest_path)
            return True
        except Exception as e:
            logger.error(f"复制文件失败：{e}")
            return False
    
    try:
        with Image.open(src_path) as img:
            exif = img.info.get('exif')
            img.save(dest_path, exif=exif if exif else b'')
        return True
    except Exception as e:
        logger.error(f"保留 EXIF 复制失败：{e}")
        # 回退到普通复制
        try:
            import shutil
            shutil.copy2(src_path, dest_path)
            return True
        except Exception:
            return False


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    计算两个向量的余弦相似度
    
    Args:
        a: 第一个向量
        b: 第二个向量
        
    Returns:
        余弦相似度值 (范围 [-1, 1])
    """
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)


def list_images(folder: str, recursive: bool = True) -> List[str]:
    """
    递归或扁平遍历文件夹，返回所有图片文件的完整路径列表
    
    Args:
        folder: 文件夹路径
        recursive: 是否递归遍历子文件夹
        
    Returns:
        图片文件路径列表
    """
    result = []
    folder_path = Path(folder)
    
    if not folder_path.exists():
        logger.warning(f"文件夹不存在：{folder}")
        return result
    
    if recursive:
        iterator = folder_path.rglob('*')
    else:
        iterator = folder_path.glob('*')
    
    for file_path in iterator:
        if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTS:
            result.append(str(file_path))
    
    return sorted(result)


def get_relative_path(file_path: str, base_folder: str) -> str:
    """
    获取文件相对于基准文件夹的相对路径
    
    Args:
        file_path: 文件完整路径
        base_folder: 基准文件夹路径
        
    Returns:
        相对路径字符串
    """
    return os.path.relpath(file_path, base_folder)
