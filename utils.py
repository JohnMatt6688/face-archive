# -*- coding: utf-8 -*-
"""
通用工具函数
"""
import os
import numpy as np
import cv2

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def imread_unicode(path):
    """
    使用 cv2 读取图片，兼容包含中文 / 特殊字符的文件路径。
    Windows 下 cv2.imread 对非 ASCII 路径经常读取失败，因此改用二进制读入再解码。
    """
    try:
        with open(path, "rb") as f:
            data = f.read()
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def cosine_similarity(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)


def list_images(folder):
    """递归遍历文件夹，返回所有图片文件的完整路径列表"""
    result = []
    for root, _, files in os.walk(folder):
        for fn in files:
            if fn.lower().endswith(IMAGE_EXTS):
                result.append(os.path.join(root, fn))
    return result
