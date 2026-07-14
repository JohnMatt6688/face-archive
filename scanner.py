# -*- coding: utf-8 -*-
"""
核心业务逻辑：
1. register_person   —— 从人物照片文件夹提取特征，注册/更新身份数据库
2. scan_album         —— 扫描相册文件夹，识别目标人物并归档匹配到的照片
"""
import os
import shutil

from utils import imread_unicode, list_images


def register_person(engine, db, name, folder, overwrite=False,
                     min_det_score=0.5, log_fn=print, progress_fn=None):
    """
    engine: FaceEngine 实例
    db:     IdentityDB 实例
    name:   人物姓名标签
    folder: 该人物照片所在文件夹
    overwrite: 是否覆盖该人物已有的注册记录
    min_det_score: 人脸检测置信度低于此值的人脸将被忽略（过滤误检/模糊人脸）
    """
    images = list_images(folder)
    log_fn(f"[注册] 在文件夹中找到 {len(images)} 张图片")

    embeddings = []
    skipped_no_face = 0
    skipped_multi_face = 0

    for i, path in enumerate(images):
        img = imread_unicode(path)
        if img is None:
            log_fn(f"[注册] 跳过无法读取的文件: {path}")
            continue

        faces = engine.get_faces(img)
        faces = [f for f in faces if f.det_score >= min_det_score]

        if len(faces) == 0:
            skipped_no_face += 1
            log_fn(f"[注册] 未检测到人脸，跳过: {os.path.basename(path)}")
        elif len(faces) > 1:
            # 训练照片建议为单人照，多人脸时默认取置信度最高的一张脸，
            # 避免把画面中其他路人误注册进该人物身份
            skipped_multi_face += 1
            best = max(faces, key=lambda f: f.det_score)
            embeddings.append(best.embedding)
            log_fn(f"[注册] 检测到多张人脸，已取置信度最高的一张: {os.path.basename(path)}")
        else:
            embeddings.append(faces[0].embedding)
            log_fn(f"[注册] 已提取特征: {os.path.basename(path)}")

        if progress_fn:
            progress_fn(i + 1, len(images))

    if not embeddings:
        log_fn("[注册] 错误：没有从任何照片中成功提取到人脸特征，注册失败。")
        return False

    db.add_person(name, embeddings, overwrite=overwrite)
    log_fn(
        f"[注册] 完成！人物「{name}」共注册 {len(embeddings)} 个有效人脸样本 "
        f"(未检出人脸 {skipped_no_face} 张，多人脸照片 {skipped_multi_face} 张)"
    )
    return True


def scan_album(engine, db, album_folder, output_folder,
                threshold=0.45, min_det_score=0.5, target_names=None,
                copy_mode="copy", tag_filename=True,
                log_fn=print, progress_fn=None):
    """
    engine: FaceEngine 实例
    db:     IdentityDB 实例
    album_folder:  待扫描的相册文件夹
    output_folder: 匹配结果输出文件夹
    threshold:     身份匹配相似度阈值
    min_det_score: 人脸检测置信度阈值
    target_names:  None 表示识别数据库中所有已注册人物；
                   也可传入 list[str] 只挑选其中若干人物进行匹配
    copy_mode:     "copy" 复制文件到输出目录，"move" 移动文件
    tag_filename:  True 时在输出文件名前加上人物姓名标签，避免同名文件覆盖并方便区分

    返回：dict，包含每个人物匹配到的照片路径列表，例如 {"张三": ["xxx.jpg", ...]}
    """
    os.makedirs(output_folder, exist_ok=True)

    images = list_images(album_folder)
    log_fn(f"[扫描] 在相册中找到 {len(images)} 张图片")

    results = {}
    matched_count = 0

    for i, path in enumerate(images):
        img = imread_unicode(path)
        if img is None:
            log_fn(f"[扫描] 跳过无法读取的文件: {path}")
            if progress_fn:
                progress_fn(i + 1, len(images))
            continue

        faces = engine.get_faces(img)
        faces = [f for f in faces if f.det_score >= min_det_score]

        photo_matched_names = set()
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
            for name in photo_matched_names:
                dest_dir = os.path.join(output_folder, name)
                os.makedirs(dest_dir, exist_ok=True)

                base = os.path.basename(path)
                if tag_filename:
                    base = f"[{name}]_{base}"
                dest_path = os.path.join(dest_dir, base)
                # 避免重名覆盖
                dest_path = _unique_path(dest_path)

                if copy_mode == "move":
                    shutil.move(path, dest_path)
                else:
                    shutil.copy2(path, dest_path)

                results.setdefault(name, []).append(dest_path)

        if progress_fn:
            progress_fn(i + 1, len(images))

    log_fn(f"[扫描] 完成！共 {matched_count} / {len(images)} 张照片匹配到目标人物")
    return results


def _unique_path(path):
    """若目标路径已存在，则在文件名后追加序号避免覆盖"""
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    i = 1
    while True:
        new_path = f"{root}_{i}{ext}"
        if not os.path.exists(new_path):
            return new_path
        i += 1
