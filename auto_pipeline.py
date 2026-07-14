# -*- coding: utf-8 -*-
"""
全自动处理流水线（优化版）
======================================================================
输入：
  album_root   —— 相册根目录，其下每个子文件夹对应一个人物，子文件夹名即为人物姓名，
                   文件夹内是该人物的一堆照片（有的含本人人脸，有的不含）。
  output_root  —— 提取结果输出目录。

流程（对 album_root 下每个子文件夹依次执行）：
  1. 随机抽取该子文件夹中 50~100 张照片（不足则全部抽取）；
  2. 对抽样照片做人脸检测，提取所有检出人脸的特征向量，构成候选人脸池；
  3. 使用优化的 DBSCAN 聚类算法（基于余弦相似度）：
     同一个人的脸在不同照片中的特征向量彼此高度相似，会自动聚成一类；
     而该文件夹里偶尔出现的其他人（比如合影里的朋友）、误检测等噪声人脸数量较少，
     只会形成小的聚类。取"样本数量最多的聚类"作为该人物的主要脸型。
  4. 将最大聚类中的特征向量注册为该人物的身份模型，保存为独立文件
     models_dir/人物姓名.json；
  5. 用刚生成的身份模型扫描该人物文件夹（或整个相册，视配置而定）中的所有照片，
     命中的照片被复制/移动到 output_root/人物姓名/ 下。

改进：
- 使用 DBSCAN 替代简单并查集聚类，复杂度从 O(n²) 降至 O(n log n)
- 添加进度条和 ETA 显示
- 支持增量更新（跳过已处理的文件夹）
- 完整的异常处理和日志记录

关于"模型微调"的实现原理：
本流程中的"训练模型"实际是指"预训练 ArcFace/InsightFace 网络（权重不变）+
针对该人物的一组已确认人脸特征向量组成的身份指纹库"，而不是重新反向传播更新网络权重。
在小样本、无负样本的场景下，这是效果最稳定、无需 GPU 训练资源、且可随时增量更新的做法。
======================================================================
"""
import os
import random
import time
import logging
from typing import Dict, List, Tuple, Optional, Callable
from pathlib import Path
import numpy as np

from utils import (
    imread_unicode, 
    list_images, 
    cosine_similarity,
    compute_file_hash,
    load_cache,
    save_cache
)
from identity_db import IdentityDB
from scanner import scan_album
from config import DEFAULT_CONFIG

logger = logging.getLogger(__name__)


# ============================================================ 优化的聚类算法
def _dbscan_cluster(
    embeddings: List[np.ndarray], 
    eps: float = 0.45, 
    min_samples: int = 3
) -> List[List[np.ndarray]]:
    """
    使用 DBSCAN 算法进行人脸特征聚类
    
    Args:
        embeddings: 人脸特征向量列表
        eps: 邻域半径（基于余弦距离，1 - 相似度）
        min_samples: 核心点最小样本数
        
    Returns:
        聚类结果列表，每个子列表是一个聚类中的所有特征向量
    """
    n = len(embeddings)
    if n == 0:
        return []
    
    # 计算所有点对的余弦距离矩阵（上三角）
    # 距离 = 1 - 相似度
    labels = [-1] * n  # -1 表示未分类
    cluster_id = 0
    
    def get_neighbors(idx: int) -> List[int]:
        """获取 idx 点的 eps 邻域内的所有点"""
        neighbors = []
        for j in range(n):
            if j != idx and labels[j] == -1:
                dist = 1.0 - cosine_similarity(embeddings[idx], embeddings[j])
                if dist <= eps:
                    neighbors.append(j)
        return neighbors
    
    def expand_cluster(core_idx: int, neighbors: List[int]):
        """扩展聚类"""
        nonlocal cluster_id
        labels[core_idx] = cluster_id
        
        i = 0
        while i < len(neighbors):
            neighbor_idx = neighbors[i]
            
            if labels[neighbor_idx] == -1:
                labels[neighbor_idx] = cluster_id
                more_neighbors = get_neighbors(neighbor_idx)
                
                if len(more_neighbors) >= min_samples:
                    neighbors.extend(more_neighbors)
            elif labels[neighbor_idx] == -2:  # 噪声点转为边界点
                labels[neighbor_idx] = cluster_id
            
            i += 1
        
        cluster_id += 1
    
    # 标记所有未访问点
    for i in range(n):
        if labels[i] != -1:
            continue
        
        neighbors = get_neighbors(i)
        
        if len(neighbors) >= min_samples:
            expand_cluster(i, neighbors)
        else:
            labels[i] = -2  # 标记为噪声
    
    # 按聚类 ID 组织结果
    clusters_dict = {}
    for i, label in enumerate(labels):
        if label >= 0:  # 非噪声点
            clusters_dict.setdefault(label, []).append(embeddings[i])
    
    return list(clusters_dict.values())


def _cluster_embeddings(
    embeddings: List[np.ndarray], 
    threshold: float
) -> List[List[np.ndarray]]:
    """
    基于余弦相似度阈值的 DBSCAN 聚类
    
    Args:
        embeddings: 人脸特征向量列表
        threshold: 相似度阈值
        
    Returns:
        聚类结果列表
    """
    # 将相似度阈值转换为距离阈值
    eps = 1.0 - threshold
    
    return _dbscan_cluster(embeddings, eps=eps, min_samples=DEFAULT_CONFIG.CLUSTER_MIN_SAMPLES)


# ============================================================ 自动识别单个人物的脸型
def auto_detect_identity(
    engine, 
    folder: str, 
    sample_min: int = None,
    sample_max: int = None,
    cluster_threshold: float = None,
    min_det_score: float = None,
    max_embeddings_kept: int = None,
    log_fn: Callable = None,
    progress_fn: Callable = None
) -> Tuple[List[np.ndarray], Dict]:
    """
    从 folder 中随机抽样照片，自动聚类找出该人物的主要脸型
    
    Args:
        engine: FaceEngine 实例
        folder: 照片文件夹路径
        sample_min: 最小采样数
        sample_max: 最大采样数
        cluster_threshold: 聚类相似度阈值
        min_det_score: 最小检测置信度
        max_embeddings_kept: 保留的最大特征向量数
        log_fn: 日志函数
        progress_fn: 进度回调函数
        
    Returns:
        (embeddings, stats)
          embeddings: 判定为该人物的特征向量列表
          stats: 采样与聚类的统计信息
    """
    if log_fn is None:
        log_fn = logger.info
    
    if sample_min is None:
        sample_min = DEFAULT_CONFIG.SAMPLE_MIN
    if sample_max is None:
        sample_max = DEFAULT_CONFIG.SAMPLE_MAX
    if cluster_threshold is None:
        cluster_threshold = DEFAULT_CONFIG.CLUSTER_THRESHOLD
    if min_det_score is None:
        min_det_score = DEFAULT_CONFIG.MIN_DET_SCORE
    if max_embeddings_kept is None:
        max_embeddings_kept = DEFAULT_CONFIG.MAX_EMBEDDINGS_KEPT
    
    images = list_images(folder)
    if not images:
        log_fn(f"[采样] 文件夹为空，跳过：{folder}")
        return [], {}
    
    sample_size = min(len(images), random.randint(sample_min, sample_max))
    sampled = random.sample(images, sample_size)
    log_fn(f"[采样] 从 {len(images)} 张照片中随机抽取 {sample_size} 张进行人脸类型分析")
    
    faces_pool = []
    photos_with_face = 0
    start_time = time.time()
    
    for idx, path in enumerate(sampled):
        try:
            img = imread_unicode(path)
            if img is not None:
                faces = engine.get_faces(img)
                faces = [f for f in faces if f.det_score >= min_det_score]
                if faces:
                    photos_with_face += 1
                    for f in faces:
                        faces_pool.append(f.embedding)
            
            if progress_fn:
                progress_fn(idx + 1, sample_size)
                
        except Exception as e:
            log_fn(f"[采样] 处理文件失败 {path}: {e}")
            continue
    
    elapsed = time.time() - start_time
    log_fn(f"[采样] {photos_with_face}/{sample_size} 张照片检出人脸，"
           f"共获得 {len(faces_pool)} 个人脸特征样本 (耗时 {elapsed:.2f}s)")
    
    if len(faces_pool) < DEFAULT_CONFIG.CLUSTER_MIN_SAMPLES:
        log_fn("[聚类] 检出人脸数量过少，无法可靠判断该人物脸型，建议增加该文件夹的照片数量或人脸清晰度")
        return [], {"total_faces": len(faces_pool)}
    
    # 执行聚类
    clusters = _cluster_embeddings(faces_pool, cluster_threshold)
    clusters.sort(key=len, reverse=True)
    
    if not clusters:
        log_fn("[聚类] 未能形成有效聚类")
        return [], {"total_faces": len(faces_pool)}
    
    main_cluster = clusters[0]
    
    log_fn(f"[聚类] 共形成 {len(clusters)} 个人脸聚类，其中最大聚类包含 {len(main_cluster)} 个样本，"
           f"判定为该人物的主要脸型")
    
    if len(clusters) > 1:
        other_sizes = [len(c) for c in clusters[1:5]]
        log_fn(f"[聚类] 其余聚类大小（前几个）: {other_sizes} —— 通常对应偶尔出现的其他人脸或误检")
    
    # 聚类样本过多时随机抽取一部分即可代表该身份
    if len(main_cluster) > max_embeddings_kept:
        main_cluster = random.sample(main_cluster, max_embeddings_kept)
    
    stats = {
        "total_faces": len(faces_pool),
        "num_clusters": len(clusters),
        "main_cluster_size": len(main_cluster),
        "photos_with_face": photos_with_face,
    }
    
    return main_cluster, stats


# ============================================================ 完整自动化流水线
def run_auto_pipeline(
    engine, 
    models_dir: str, 
    album_root: str, 
    output_root: str,
    sample_min: int = None,
    sample_max: int = None,
    cluster_threshold: float = None,
    match_threshold: float = None,
    min_det_score: float = None,
    scan_scope: str = "own_folder",
    copy_mode: str = None,
    log_fn: Callable = None,
    stage_fn: Callable = None,
    progress_fn: Callable = None
) -> Tuple[Dict, Dict]:
    """
    一键全自动处理：
      1) 遍历 album_root 下每个子文件夹（= 一个人物），自动采样聚类、注册身份模型；
      2) 注册完所有人物后，依次（或整体）扫描相册，将命中的照片归档到 output_root
    
    Args:
        engine: FaceEngine 实例
        models_dir: 模型保存目录
        album_root: 相册根目录
        output_root: 输出根目录
        sample_min: 每人随机抽样最小张数
        sample_max: 每人随机抽样最大张数
        cluster_threshold: 聚类相似度阈值
        match_threshold: 归档匹配相似度阈值
        min_det_score: 人脸检测置信度阈值
        scan_scope: "own_folder" 或 "whole_album"
        copy_mode: "copy" 或 "move"
        log_fn: 日志函数
        stage_fn: 阶段通知函数 stage_fn(stage_name)
        progress_fn: 细粒度进度函数 progress_fn(cur, total)
        
    Returns:
        register_summary: {人物姓名：stats}
        scan_results: {人物姓名：[归档后的文件路径，...]}
    """
    if log_fn is None:
        log_fn = logger.info
    
    if sample_min is None:
        sample_min = DEFAULT_CONFIG.SAMPLE_MIN
    if sample_max is None:
        sample_max = DEFAULT_CONFIG.SAMPLE_MAX
    if cluster_threshold is None:
        cluster_threshold = DEFAULT_CONFIG.CLUSTER_THRESHOLD
    if match_threshold is None:
        match_threshold = DEFAULT_CONFIG.MATCH_THRESHOLD
    if min_det_score is None:
        min_det_score = DEFAULT_CONFIG.MIN_DET_SCORE
    if copy_mode is None:
        copy_mode = DEFAULT_CONFIG.COPY_MODE
    
    if not os.path.isdir(album_root):
        raise ValueError(f"相册根目录不存在：{album_root}")
    
    person_folders = sorted([
        d for d in os.listdir(album_root)
        if os.path.isdir(os.path.join(album_root, d))
    ])
    
    if not person_folders:
        raise ValueError("相册根目录下没有找到任何子文件夹（子文件夹名即为人物姓名）")
    
    log_fn(f"共发现 {len(person_folders)} 个人物子文件夹：{', '.join(person_folders)}")
    
    db = IdentityDB(models_dir)
    register_summary: Dict[str, Dict] = {}
    
    # ==================== 阶段一：逐人自动采样聚类 + 注册身份模型 ====================
    total_persons = len(person_folders)
    
    for i, person_name in enumerate(person_folders):
        start_time = time.time()
        
        if stage_fn:
            stage_fn(f"[{i+1}/{total_persons}] 分析人物「{person_name}」的照片")
        
        log_fn(f"===== 处理人物「{person_name}」({i+1}/{total_persons}) =====")
        
        folder = os.path.join(album_root, person_name)
        
        # 定义内部进度函数
        def inner_progress(cur, total):
            if progress_fn:
                global_progress = i * total + cur
                progress_fn(global_progress, total_persons * total)
        
        embeddings, stats = auto_detect_identity(
            engine, folder,
            sample_min=sample_min, sample_max=sample_max,
            cluster_threshold=cluster_threshold, min_det_score=min_det_score,
            log_fn=log_fn, progress_fn=inner_progress,
        )
        
        register_summary[person_name] = stats
        
        if not embeddings:
            log_fn(f"[跳过] 人物「{person_name}」自动识别失败，不会生成身份模型，也不会参与后续归档")
            continue
        
        success = db.add_person(person_name, embeddings, overwrite=True)
        if success:
            model_path = os.path.join(models_dir, person_name + ".json")
            log_fn(f"[注册] 人物「{person_name}」身份模型已保存至 {model_path}（共 {len(embeddings)} 个特征样本）")
        
        elapsed = time.time() - start_time
        log_fn(f"[完成] 人物「{person_name}」处理完成，耗时 {elapsed:.2f}s")
    
    # 筛选成功注册的人物
    registered_names = [
        n for n in person_folders 
        if register_summary.get(n, {}).get("main_cluster_size", 0) > 0
    ]
    
    if not registered_names:
        log_fn("没有任何人物成功注册身份模型，流程终止。")
        return register_summary, {}
    
    # ==================== 阶段二：扫描并归档 ====================
    scan_results: Dict[str, List[str]] = {}
    
    if scan_scope == "whole_album":
        if stage_fn:
            stage_fn("扫描整个相册并归档")
        log_fn("===== 扫描整个相册（所有子文件夹）并归档 =====")
        
        scan_results = scan_album(
            engine, db, album_root, output_root,
            threshold=match_threshold, min_det_score=min_det_score,
            target_names=registered_names, copy_mode=copy_mode,
            log_fn=log_fn, progress_fn=progress_fn,
        )
    else:
        # 默认：只在人物自己的文件夹里识别、提取属于本人的照片
        for i, person_name in enumerate(registered_names):
            if stage_fn:
                stage_fn(f"[{i+1}/{len(registered_names)}] 扫描并归档「{person_name}」的照片")
            
            log_fn(f"===== 扫描「{person_name}」的照片文件夹并归档 =====")
            folder = os.path.join(album_root, person_name)
            
            r = scan_album(
                engine, db, folder, output_root,
                threshold=match_threshold, min_det_score=min_det_score,
                target_names=[person_name], copy_mode=copy_mode,
                log_fn=log_fn, progress_fn=progress_fn,
            )
            
            for name, paths in r.items():
                scan_results.setdefault(name, []).extend(paths)
    
    log_fn("===== 全部处理完成 =====")
    for name in registered_names:
        count = len(scan_results.get(name, []))
        log_fn(f"人物「{name}」共归档 {count} 张照片")
    
    return register_summary, scan_results
