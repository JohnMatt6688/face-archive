# -*- coding: utf-8 -*-
"""
全自动处理流水线
======================================================================
输入：
  album_root   —— 相册根目录，其下每个子文件夹对应一个人物，子文件夹名即为人物姓名，
                   文件夹内是该人物的一堆照片（有的含本人人脸，有的不含）。
  output_root  —— 提取结果输出目录。

流程（对 album_root 下每个子文件夹依次执行）：
  1. 随机抽取该子文件夹中 50~100 张照片（不足则全部抽取）；
  2. 对抽样照片做人脸检测，提取所有检出人脸的特征向量，构成候选人脸池；
  3. 对候选人脸池做无监督聚类（基于余弦相似度的并查集聚类）：
     同一个人的脸在不同照片中的特征向量彼此高度相似，会自动聚成一类；
     而该文件夹里偶尔出现的其他人（比如合影里的朋友）、误检测等噪声人脸数量较少，
     只会形成小的聚类。取“样本数量最多的聚类”作为该人物的主要脸型 —— 这一步就是
     从一堆混杂照片中自动、无监督地找出目标人物人脸的核心逻辑。
  4. 将最大聚类中的特征向量注册为该人物的身份模型，保存为独立文件
     models_dir/人物姓名.pkl；
  5. 用刚生成的身份模型扫描该人物文件夹（或整个相册，视配置而定）中的所有照片，
     命中的照片被复制/移动到 output_root/人物姓名/ 下。

对 album_root 下所有子文件夹重复以上步骤，全程只需要用户提供两个路径。

关于“模型微调”的实现原理：
本流程中的“训练模型”实际是指“预训练 ArcFace/InsightFace 网络（权重不变）+
针对该人物的一组已确认人脸特征向量组成的身份指纹库”，而不是重新反向传播更新网络权重。
在小样本、无负样本的场景下，这是效果最稳定、无需 GPU 训练资源、且可随时增量更新的做法。
详见 identity_db.py 顶部说明。
======================================================================
"""
import os
import random

import numpy as np

from utils import imread_unicode, list_images, cosine_similarity
from identity_db import IdentityDB
from scanner import scan_album


# ---------------------------------------------------------------- 聚类
def _cluster_embeddings(embeddings, threshold):
    """
    基于余弦相似度阈值的并查集聚类。
    两个人脸特征向量相似度 >= threshold 时认为属于同一个人，做 union。
    返回：List[List[np.ndarray]]，每个子列表是一个聚类中的所有特征向量。
    """
    n = len(embeddings)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(n):
        for j in range(i + 1, n):
            if cosine_similarity(embeddings[i], embeddings[j]) >= threshold:
                union(i, j)

    groups = {}
    for i in range(n):
        r = find(i)
        groups.setdefault(r, []).append(embeddings[i])
    return list(groups.values())


# ---------------------------------------------------------------- 自动识别单个人物的脸型
def auto_detect_identity(engine, folder, sample_min=50, sample_max=100,
                          cluster_threshold=0.55, min_det_score=0.5,
                          max_embeddings_kept=40,
                          log_fn=print, progress_fn=None):
    """
    从 folder 中随机抽样照片，自动聚类找出该人物的主要脸型。
    返回：(embeddings, stats)
      embeddings: List[np.ndarray]，判定为该人物的特征向量（用于注册身份模型）
      stats: dict，采样与聚类的统计信息，便于在日志/界面中展示
    """
    images = list_images(folder)
    if not images:
        log_fn(f"[采样] 文件夹为空，跳过: {folder}")
        return [], {}

    sample_size = min(len(images), random.randint(sample_min, sample_max))
    sampled = random.sample(images, sample_size)
    log_fn(f"[采样] 从 {len(images)} 张照片中随机抽取 {sample_size} 张进行人脸类型分析")

    faces_pool = []
    photos_with_face = 0
    for idx, path in enumerate(sampled):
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

    log_fn(f"[采样] {photos_with_face}/{sample_size} 张照片检出人脸，"
           f"共获得 {len(faces_pool)} 个人脸特征样本")

    if len(faces_pool) < 3:
        log_fn("[聚类] 检出人脸数量过少，无法可靠判断该人物脸型，建议增加该文件夹的照片数量或人脸清晰度")
        return [], {"total_faces": len(faces_pool)}

    clusters = _cluster_embeddings(faces_pool, cluster_threshold)
    clusters.sort(key=len, reverse=True)
    main_cluster = clusters[0]

    log_fn(f"[聚类] 共形成 {len(clusters)} 个人脸聚类，其中最大聚类包含 {len(main_cluster)} 个样本，"
           f"判定为该人物的主要脸型")

    if len(clusters) > 1:
        other_sizes = [len(c) for c in clusters[1:5]]
        log_fn(f"[聚类] 其余聚类大小（前几个）: {other_sizes} —— 通常对应偶尔出现的其他人脸或误检")

    # 聚类样本过多时随机抽取一部分即可代表该身份，避免模型文件过大、匹配变慢
    if len(main_cluster) > max_embeddings_kept:
        main_cluster = random.sample(main_cluster, max_embeddings_kept)

    stats = {
        "total_faces": len(faces_pool),
        "num_clusters": len(clusters),
        "main_cluster_size": len(main_cluster),
    }
    return main_cluster, stats


# ---------------------------------------------------------------- 完整自动化流水线
def run_auto_pipeline(engine, models_dir, album_root, output_root,
                       sample_min=50, sample_max=100,
                       cluster_threshold=0.55, match_threshold=0.45,
                       min_det_score=0.5,
                       scan_scope="own_folder",  # "own_folder" 或 "whole_album"
                       copy_mode="copy",
                       log_fn=print,
                       stage_fn=None,      # stage_fn(stage_name) 通知当前处理到哪个阶段/人物
                       progress_fn=None):  # progress_fn(cur, total) 细粒度进度
    """
    一键全自动处理：
      1) 遍历 album_root 下每个子文件夹（= 一个人物），自动采样聚类、注册身份模型；
      2) 注册完所有人物后，依次（或整体）扫描相册，将命中的照片归档到 output_root。

    返回：
      register_summary: {人物姓名: stats}
      scan_results: {人物姓名: [归档后的文件路径, ...]}
    """
    if not os.path.isdir(album_root):
        raise ValueError(f"相册根目录不存在: {album_root}")

    person_folders = sorted([
        d for d in os.listdir(album_root)
        if os.path.isdir(os.path.join(album_root, d))
    ])
    if not person_folders:
        raise ValueError("相册根目录下没有找到任何子文件夹（子文件夹名即为人物姓名）")

    log_fn(f"共发现 {len(person_folders)} 个人物子文件夹: {', '.join(person_folders)}")

    db = IdentityDB(models_dir)
    register_summary = {}

    # ---------------- 阶段一：逐人自动采样聚类 + 注册身份模型 ----------------
    for i, person_name in enumerate(person_folders):
        if stage_fn:
            stage_fn(f"[{i+1}/{len(person_folders)}] 分析人物「{person_name}」的照片")
        log_fn(f"===== 处理人物「{person_name}」({i+1}/{len(person_folders)}) =====")

        folder = os.path.join(album_root, person_name)
        embeddings, stats = auto_detect_identity(
            engine, folder,
            sample_min=sample_min, sample_max=sample_max,
            cluster_threshold=cluster_threshold, min_det_score=min_det_score,
            log_fn=log_fn, progress_fn=progress_fn,
        )
        register_summary[person_name] = stats

        if not embeddings:
            log_fn(f"[跳过] 人物「{person_name}」自动识别失败，不会生成身份模型，也不会参与后续归档")
            continue

        db.add_person(person_name, embeddings, overwrite=True)
        log_fn(f"[注册] 人物「{person_name}」身份模型已保存至 "
                f"{os.path.join(models_dir, person_name + '.pkl')}（共 {len(embeddings)} 个特征样本）")

    registered_names = [n for n in person_folders if register_summary.get(n, {}).get("main_cluster_size", 0) > 0]
    if not registered_names:
        log_fn("没有任何人物成功注册身份模型，流程终止。")
        return register_summary, {}

    # ---------------- 阶段二：扫描并归档 ----------------
    scan_results = {}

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
