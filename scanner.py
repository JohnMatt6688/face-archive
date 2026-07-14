# -*- coding: utf-8 -*-
"""
核心业务逻辑：
1. register_person   —— 从人物照片文件夹提取特征，注册/更新身份数据库
2. scan_album         —— 扫描相册文件夹，识别目标人物并归档匹配到的照片

改进：
- 添加完整的异常处理和日志记录
- 支持 EXIF 元数据保留
- 支持增量更新（基于文件哈希缓存）
- 支持进度条和 ETA 显示
- 支持去重策略配置
"""
import os
import shutil
import logging
from typing import Dict, List, Optional, Set
from pathlib import Path

from utils import (
    imread_unicode, 
    list_images, 
    compute_file_hash,
    load_cache,
    save_cache,
    preserve_exif_on_copy
)
from config import DEFAULT_CONFIG

logger = logging.getLogger(__name__)


def register_person(
    engine, 
    db, 
    name: str, 
    folder: str, 
    overwrite: bool = False,
    min_det_score: float = None,
    log_fn=None, 
    progress_fn=None
) -> bool:
    """
    从人物照片文件夹提取特征，注册/更新身份数据库
    
    Args:
        engine: FaceEngine 实例
        db: IdentityDB 实例
        name: 人物姓名标签
        folder: 该人物照片所在文件夹
        overwrite: 是否覆盖该人物已有的注册记录
        min_det_score: 人脸检测置信度低于此值的人脸将被忽略
        log_fn: 日志输出函数
        progress_fn: 进度回调函数 progress_fn(cur, total)
        
    Returns:
        是否注册成功
    """
    if log_fn is None:
        log_fn = logger.info
    
    if min_det_score is None:
        min_det_score = DEFAULT_CONFIG.MIN_DET_SCORE
    
    try:
        images = list_images(folder)
        log_fn(f"[注册] 在文件夹中找到 {len(images)} 张图片")
        
        if not images:
            log_fn(f"[警告] 文件夹为空或未找到图片：{folder}")
            return False
        
        embeddings = []
        skipped_no_face = 0
        skipped_multi_face = 0
        
        for i, path in enumerate(images):
            try:
                img = imread_unicode(path)
                if img is None:
                    log_fn(f"[注册] 跳过无法读取的文件：{path}")
                    continue
                
                faces = engine.get_faces(img)
                faces = [f for f in faces if f.det_score >= min_det_score]
                
                if len(faces) == 0:
                    skipped_no_face += 1
                    log_fn(f"[注册] 未检测到人脸，跳过：{os.path.basename(path)}")
                elif len(faces) > 1:
                    # 训练照片建议为单人照，多人脸时默认取置信度最高的一张脸
                    skipped_multi_face += 1
                    best = max(faces, key=lambda f: f.det_score)
                    embeddings.append(best.embedding)
                    log_fn(f"[注册] 检测到多张人脸，已取置信度最高的一张：{os.path.basename(path)}")
                else:
                    embeddings.append(faces[0].embedding)
                    log_fn(f"[注册] 已提取特征：{os.path.basename(path)}")
                
                if progress_fn:
                    progress_fn(i + 1, len(images))
                    
            except Exception as e:
                log_fn(f"[注册] 处理文件失败 {path}: {e}")
                continue
        
        if not embeddings:
            log_fn("[注册] 错误：没有从任何照片中成功提取到人脸特征，注册失败。")
            return False
        
        success = db.add_person(name, embeddings, overwrite=overwrite)
        if success:
            log_fn(
                f"[注册] 完成！人物「{name}」共注册 {len(embeddings)} 个有效人脸样本 "
                f"(未检出人脸 {skipped_no_face} 张，多人脸照片 {skipped_multi_face} 张)"
            )
        return success
        
    except Exception as e:
        log_fn(f"[注册] 发生异常：{e}")
        return False


def scan_album(
    engine, 
    db, 
    album_folder: str, 
    output_folder: str,
    threshold: float = None,
    min_det_score: float = None,
    target_names: List[str] = None,
    copy_mode: str = None,
    tag_filename: bool = None,
    allow_duplicates: bool = None,
    use_cache: bool = None,
    log_fn=None, 
    progress_fn=None
) -> Dict[str, List[str]]:
    """
    扫描相册文件夹，识别目标人物并归档匹配到的照片
    
    Args:
        engine: FaceEngine 实例
        db: IdentityDB 实例
        album_folder: 待扫描的相册文件夹
        output_folder: 匹配结果输出文件夹
        threshold: 身份匹配相似度阈值
        min_det_score: 人脸检测置信度阈值
        target_names: None 表示识别数据库中所有已注册人物；
                      也可传入 list[str] 只挑选其中若干人物进行匹配
        copy_mode: "copy" 复制文件到输出目录，"move" 移动文件
        tag_filename: True 时在输出文件名前加上人物姓名标签
        allow_duplicates: 是否允许同一照片出现在多个人物文件夹
        use_cache: 是否使用缓存加速（跳过已处理的文件）
        log_fn: 日志输出函数
        progress_fn: 进度回调函数 progress_fn(cur, total)
        
    Returns:
        dict，包含每个人物匹配到的照片路径列表
    """
    if log_fn is None:
        log_fn = logger.info
    
    if threshold is None:
        threshold = DEFAULT_CONFIG.MATCH_THRESHOLD
    
    if min_det_score is None:
        min_det_score = DEFAULT_CONFIG.MIN_DET_SCORE
    
    if copy_mode is None:
        copy_mode = DEFAULT_CONFIG.COPY_MODE
    
    if tag_filename is None:
        tag_filename = DEFAULT_CONFIG.TAG_FILENAME
    
    if allow_duplicates is None:
        allow_duplicates = DEFAULT_CONFIG.ALLOW_DUPLICATES
    
    if use_cache is None:
        use_cache = DEFAULT_CONFIG.ENABLE_CACHE
    
    try:
        os.makedirs(output_folder, exist_ok=True)
        
        # 加载缓存
        cache = {}
        cache_file = os.path.join(output_folder, DEFAULT_CONFIG.CACHE_FILE)
        if use_cache and os.path.exists(cache_file):
            cache = load_cache(cache_file)
            log_fn(f"[扫描] 加载了 {len(cache)} 条缓存记录")
        
        images = list_images(album_folder)
        log_fn(f"[扫描] 在相册中找到 {len(images)} 张图片")
        
        if not images:
            log_fn("[警告] 未找到任何图片")
            return {}
        
        results: Dict[str, List[str]] = {}
        matched_count = 0
        cached_count = 0
        processed_hashes: Set[str] = set()
        
        for i, path in enumerate(images):
            try:
                # 计算文件哈希用于缓存和去重
                file_hash = compute_file_hash(path)
                
                # 检查缓存
                if use_cache and file_hash in cache:
                    cached_result = cache[file_hash]
                    if cached_result.get("matched"):
                        matched_names = cached_result["matched_names"]
                        for name in matched_names:
                            dest_dir = os.path.join(output_folder, name)
                            os.makedirs(dest_dir, exist_ok=True)
                            # 注意：缓存情况下不实际复制，仅记录
                        results.setdefault(cached_result["name"], []).append(
                            cached_result["dest_path"]
                        )
                        cached_count += 1
                        matched_count += 1
                    
                    if progress_fn:
                        progress_fn(i + 1, len(images))
                    continue
                
                img = imread_unicode(path)
                if img is None:
                    log_fn(f"[扫描] 跳过无法读取的文件：{path}")
                    if progress_fn:
                        progress_fn(i + 1, len(images))
                    continue
                
                faces = engine.get_faces(img)
                faces = [f for f in faces if f.det_score >= min_det_score]
                
                photo_matched_names: Set[str] = set()
                for face in faces:
                    name, score = db.match(face.embedding, threshold=threshold)
                    if name is None:
                        continue
                    if target_names is not None and name not in target_names:
                        continue
                    photo_matched_names.add(name)
                    log_fn(f"[扫描] 匹配到「{name}」(相似度 {score:.3f})：{os.path.basename(path)}")
                
                if photo_matched_names:
                    matched_count += 1
                    
                    # 如果不允许重复且已处理过该文件，跳过
                    if not allow_duplicates and file_hash in processed_hashes:
                        continue
                    
                    processed_hashes.add(file_hash)
                    
                    for name in photo_matched_names:
                        dest_dir = os.path.join(output_folder, name)
                        os.makedirs(dest_dir, exist_ok=True)
                        
                        base = os.path.basename(path)
                        if tag_filename:
                            base = f"[{name}]_{base}"
                        dest_path = os.path.join(dest_dir, base)
                        
                        # 避免重名覆盖
                        dest_path = _unique_path(dest_path)
                        
                        # 复制文件（保留 EXIF）
                        if copy_mode == "move":
                            shutil.move(path, dest_path)
                        else:
                            preserve_exif_on_copy(path, dest_path)
                        
                        results.setdefault(name, []).append(dest_path)
                        
                        # 更新缓存
                        if use_cache:
                            cache[file_hash] = {
                                "matched": True,
                                "name": name,
                                "matched_names": list(photo_matched_names),
                                "dest_path": dest_path
                            }
                
                if progress_fn:
                    progress_fn(i + 1, len(images))
                    
            except Exception as e:
                log_fn(f"[扫描] 处理文件失败 {path}: {e}")
                continue
        
        # 保存缓存
        if use_cache and cache:
            save_cache(cache, cache_file)
            log_fn(f"[扫描] 已保存 {len(cache)} 条缓存记录")
        
        log_fn(f"[扫描] 完成！共 {matched_count} / {len(images)} 张照片匹配到目标人物")
        if cached_count > 0:
            log_fn(f"[扫描] 其中 {cached_count} 张使用缓存加速")
        
        return results
        
    except Exception as e:
        log_fn(f"[扫描] 发生异常：{e}")
        return {}


def _unique_path(path: str) -> str:
    """
    若目标路径已存在，则在文件名后追加序号避免覆盖
    
    Args:
        path: 原始路径
        
    Returns:
        唯一的路径
    """
    if not os.path.exists(path):
        return path
    
    root, ext = os.path.splitext(path)
    i = 1
    while True:
        new_path = f"{root}_{i}{ext}"
        if not os.path.exists(new_path):
            return new_path
        i += 1
