# -*- coding: utf-8 -*-
"""
人脸识别相册归档工具 —— 图形界面主程序

功能：
  0. 一键自动化处理（自动采样聚类 + 批量注册 + 批量扫描归档）
  1. 手动：人物注册
  2. 手动：相册扫描与归档（可指定使用哪些已训练好的人物模型）
  3. 已注册人物管理 / 模型库切换与复用

运行方式：
  python main.py
"""
import os
import sys
import threading
import queue
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk, filedialog, messagebox

from face_engine import FaceEngine
from identity_db import IdentityDB
from scanner import register_person, scan_album
from auto_pipeline import run_auto_pipeline

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODELS_DIR = os.path.join(APP_DIR, "models")

# ---------------------------------------------------------------- 配色与字体
COLOR_BG = "#f3f5fa"          # 全局背景
COLOR_HEADER_1 = "#2b3467"    # 顶部横幅渐变起点（深靛蓝）
COLOR_HEADER_2 = "#4859a8"    # 顶部横幅渐变终点
COLOR_ACCENT = "#4a63e0"      # 主强调色（按钮/进度条）
COLOR_ACCENT_DARK = "#3a4fc0"
COLOR_TEXT = "#1f2430"
COLOR_MUTED = "#6b7280"
COLOR_CARD = "#ffffff"
COLOR_BORDER = "#e3e6ef"
COLOR_CONSOLE_BG = "#1c1f2b"
COLOR_CONSOLE_FG = "#d7dce8"
COLOR_CONSOLE_ACCENT = "#7ee0c3"


def _pick_font_family():
    families = set(tkfont.families())
    candidates = ["Microsoft YaHei UI", "PingFang SC", "Noto Sans CJK SC",
                  "Source Han Sans SC", "Segoe UI", "Helvetica"]
    for c in candidates:
        if c in families:
            return c
    return "TkDefaultFont"


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("人脸识别相册归档工具")
        self.geometry("960x720")
        self.minsize(860, 620)
        self.configure(bg=COLOR_BG)

        self.font_family = _pick_font_family()
        self.font_base = (self.font_family, 10)
        self.font_bold = (self.font_family, 10, "bold")
        self.font_title = (self.font_family, 17, "bold")
        self.font_subtitle = (self.font_family, 10)
        self.font_console = ("Consolas", 10) if sys.platform.startswith("win") else ("Menlo", 11)

        self.log_queue = queue.Queue()
        self.engine = None  # 延迟加载，避免启动时卡界面
        self.db = IdentityDB(DEFAULT_MODELS_DIR)
        self.models_dir_var = tk.StringVar(value=DEFAULT_MODELS_DIR)

        self._setup_style()
        self._build_ui()
        self._poll_log_queue()

        # 后台线程加载模型，避免阻塞界面
        threading.Thread(target=self._init_engine, daemon=True).start()

    # ---------------------------------------------------------- 视觉样式
    def _setup_style(self):
        style = ttk.Style(self)
        for theme in ("clam",):
            try:
                style.theme_use(theme)
                break
            except tk.TclError:
                pass

        style.configure(".", font=self.font_base, background=COLOR_BG, foreground=COLOR_TEXT)
        style.configure("TFrame", background=COLOR_BG)
        style.configure("Card.TFrame", background=COLOR_CARD)
        style.configure("TLabel", background=COLOR_BG, foreground=COLOR_TEXT, font=self.font_base)
        style.configure("Card.TLabel", background=COLOR_CARD, foreground=COLOR_TEXT, font=self.font_base)
        style.configure("Muted.TLabel", background=COLOR_BG, foreground=COLOR_MUTED, font=self.font_base)
        style.configure("CardMuted.TLabel", background=COLOR_CARD, foreground=COLOR_MUTED, font=self.font_base)
        style.configure("CardTitle.TLabel", background=COLOR_CARD, foreground=COLOR_TEXT, font=self.font_bold)
        style.configure("Status.TLabel", background=COLOR_BG, foreground=COLOR_ACCENT_DARK, font=self.font_bold)

        style.configure("TButton", font=self.font_base, padding=(10, 6))
        style.configure("Accent.TButton", font=self.font_bold, padding=(14, 8),
                        background=COLOR_ACCENT, foreground="white")
        style.map("Accent.TButton",
                  background=[("active", COLOR_ACCENT_DARK), ("disabled", "#9aa5e8")],
                  foreground=[("disabled", "white")])

        style.configure("TEntry", padding=5, fieldbackground="white")
        style.configure("TSpinbox", padding=4, fieldbackground="white")

        style.configure("TCheckbutton", background=COLOR_CARD, font=self.font_base)
        style.configure("TRadiobutton", background=COLOR_CARD, font=self.font_base)

        style.configure("TNotebook", background=COLOR_BG, borderwidth=0, tabmargins=(6, 8, 6, 0))
        style.configure("TNotebook.Tab", font=self.font_bold, padding=(16, 10),
                        background="#e6e9f5", foreground=COLOR_MUTED, borderwidth=0)
        style.map("TNotebook.Tab",
                  background=[("selected", COLOR_CARD)],
                  foreground=[("selected", COLOR_ACCENT_DARK)])

        style.configure("Horizontal.TProgressbar", troughcolor="#e3e6ef",
                        background=COLOR_ACCENT, bordercolor="#e3e6ef",
                        lightcolor=COLOR_ACCENT, darkcolor=COLOR_ACCENT, thickness=12)

        style.configure("Vertical.TScrollbar", background="#dfe2ee")
        style.configure("TScale", background=COLOR_CARD)
        style.configure("TLabelframe", background=COLOR_CARD, bordercolor=COLOR_BORDER, relief="solid")
        style.configure("TLabelframe.Label", background=COLOR_CARD, foreground=COLOR_TEXT, font=self.font_bold)

    def _card(self, parent, title=None):
        """创建一张带边框、白底的“卡片”容器，内部用于放置一组相关控件"""
        outer = tk.Frame(parent, bg=COLOR_BORDER)
        outer.pack(fill="x", padx=14, pady=(0, 14))
        inner = tk.Frame(outer, bg=COLOR_CARD)
        inner.pack(fill="both", expand=True, padx=1, pady=1)
        card = ttk.Frame(inner, style="Card.TFrame", padding=(16, 14))
        card.pack(fill="both", expand=True)
        if title:
            ttk.Label(card, text=title, style="CardTitle.TLabel").grid(
                row=0, column=0, columnspan=4, sticky="w", pady=(0, 10))
        return card

    # ---------------------------------------------------------- 初始化模型
    def _init_engine(self):
        self._log("正在加载预训练人脸识别模型，请稍候（首次运行需联网下载模型权重）...")
        try:
            self.engine = FaceEngine(log_fn=self._log)
            self._log("模型就绪，可以开始注册人物或扫描相册。")
            self._set_engine_status("● 模型已就绪", "#1ea672")
        except Exception as e:
            self._log(f"模型加载失败: {e}")
            self._log("请确认已执行 pip install -r requirements.txt 且网络可访问模型下载源。")
            self._set_engine_status("● 模型加载失败", "#e0503c")

    def _set_engine_status(self, text, color):
        if hasattr(self, "engine_status_label"):
            self.engine_status_label.configure(text=text, fg=color)

    # ---------------------------------------------------------- UI 构建
    def _build_ui(self):
        self._build_header()
        self._build_model_bar()

        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=0, pady=(4, 0))

        self.tab_auto = ttk.Frame(notebook, style="TFrame")
        self.tab_register = ttk.Frame(notebook, style="TFrame")
        self.tab_scan = ttk.Frame(notebook, style="TFrame")
        self.tab_manage = ttk.Frame(notebook, style="TFrame")

        notebook.add(self.tab_auto, text="⚡ 一键自动化处理")
        notebook.add(self.tab_register, text="① 手动·人物注册")
        notebook.add(self.tab_scan, text="② 手动·扫描归档")
        notebook.add(self.tab_manage, text="③ 模型库管理")

        self._build_auto_tab()
        self._build_register_tab()
        self._build_scan_tab()
        self._build_manage_tab()

        self._build_log_area()

    def _build_header(self):
        header = tk.Frame(self, bg=COLOR_HEADER_1, height=76)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        title_box = tk.Frame(header, bg=COLOR_HEADER_1)
        title_box.pack(side="left", padx=22, pady=10)
        tk.Label(title_box, text="人脸识别相册归档工具", bg=COLOR_HEADER_1, fg="white",
                 font=self.font_title).pack(anchor="w")
        tk.Label(title_box, text="预训练 ArcFace / InsightFace 模型 · 自动采样聚类 · 批量识别归档",
                 bg=COLOR_HEADER_1, fg="#c7cef0", font=self.font_subtitle).pack(anchor="w", pady=(2, 0))

        status_box = tk.Frame(header, bg=COLOR_HEADER_1)
        status_box.pack(side="right", padx=22)
        self.engine_status_label = tk.Label(status_box, text="● 模型加载中...", bg=COLOR_HEADER_1,
                                             fg="#f5c94e", font=self.font_bold)
        self.engine_status_label.pack(anchor="e")

    def _build_model_bar(self):
        """全局模型库路径条：切换/刷新后，所有页签共享同一个人物模型库，实现模型的“二次利用”"""
        bar = tk.Frame(self, bg="#e9ecf7", height=44)
        bar.pack(fill="x", side="top")
        bar.pack_propagate(False)

        inner = ttk.Frame(bar, style="TFrame")
        inner.pack(fill="both", expand=True, padx=14, pady=6)
        inner.configure(style="TFrame")

        tk.Label(inner, text="当前模型库：", bg=COLOR_BG, fg=COLOR_TEXT, font=self.font_bold).pack(side="left")
        ttk.Entry(inner, textvariable=self.models_dir_var, width=52, state="readonly").pack(side="left", padx=(4, 8))
        ttk.Button(inner, text="更换模型库…", command=self._choose_models_dir_global).pack(side="left", padx=3)
        ttk.Button(inner, text="↻ 刷新", command=self._refresh_all_person_lists).pack(side="left", padx=3)
        self.model_count_label = ttk.Label(inner, text="", style="Muted.TLabel")
        self.model_count_label.pack(side="left", padx=10)

    def _choose_models_dir_global(self):
        folder = filedialog.askdirectory(title="选择已有的模型文件夹（复用之前训练好的人物模型）")
        if folder:
            self.models_dir_var.set(folder)
            self.db.set_models_dir(folder)
            self._log(f"已切换模型库为: {folder}")
            self._refresh_all_person_lists()

    def _build_log_area(self):
        outer = tk.Frame(self, bg=COLOR_BORDER)
        outer.pack(fill="both", expand=False, padx=14, pady=(10, 14))
        inner = tk.Frame(outer, bg=COLOR_CONSOLE_BG)
        inner.pack(fill="both", expand=True, padx=1, pady=1)

        title_row = tk.Frame(inner, bg=COLOR_CONSOLE_BG)
        title_row.pack(fill="x", padx=12, pady=(8, 0))
        tk.Label(title_row, text="▶ 运行日志", bg=COLOR_CONSOLE_BG, fg=COLOR_CONSOLE_ACCENT,
                 font=self.font_bold).pack(side="left")

        body = tk.Frame(inner, bg=COLOR_CONSOLE_BG)
        body.pack(fill="both", expand=True, padx=12, pady=(4, 10))

        self.log_text = tk.Text(body, height=10, state="disabled", wrap="word",
                                 bg=COLOR_CONSOLE_BG, fg=COLOR_CONSOLE_FG,
                                 insertbackground=COLOR_CONSOLE_FG, relief="flat",
                                 font=self.font_console, padx=4, pady=2)
        self.log_text.pack(fill="both", expand=True, side="left")
        scrollbar = ttk.Scrollbar(body, command=self.log_text.yview)
        scrollbar.pack(side="right", fill="y")
        self.log_text["yscrollcommand"] = scrollbar.set

    # ============================================================
    # Tab 0: 一键自动化处理
    # ============================================================
    def _build_auto_tab(self):
        f = self.tab_auto
        wrap = ttk.Frame(f, style="TFrame")
        wrap.pack(fill="both", expand=True)

        intro = self._card(wrap)
        desc = (
            "适用场景：相册根目录下每个子文件夹对应一个人物（子文件夹名 = 人物姓名），文件夹内是该人物的一堆照片，\n"
            "有的含本人人脸，有的不含。只需指定相册根目录和输出目录，程序会自动为每个人物随机抽样、识别其主要脸型、\n"
            "生成身份模型，并批量识别、归档所有属于该人物的照片。"
        )
        ttk.Label(intro, text=desc, justify="left", style="CardMuted.TLabel").grid(
            row=1, column=0, columnspan=4, sticky="w")

        paths = self._card(wrap, title="路径设置")
        pad = {"padx": 6, "pady": 6}

        ttk.Label(paths, text="相册根目录：", style="Card.TLabel").grid(row=1, column=0, sticky="w", **pad)
        self.auto_album_var = tk.StringVar()
        ttk.Entry(paths, textvariable=self.auto_album_var, width=52).grid(row=1, column=1, sticky="w", **pad)
        ttk.Button(paths, text="选择文件夹", command=self._choose_auto_album).grid(row=1, column=2, **pad)

        ttk.Label(paths, text="提取结果输出目录：", style="Card.TLabel").grid(row=2, column=0, sticky="w", **pad)
        self.auto_output_var = tk.StringVar()
        ttk.Entry(paths, textvariable=self.auto_output_var, width=52).grid(row=2, column=1, sticky="w", **pad)
        ttk.Button(paths, text="选择文件夹", command=self._choose_auto_output).grid(row=2, column=2, **pad)

        ttk.Label(paths, text="模型保存文件夹：", style="Card.TLabel").grid(row=3, column=0, sticky="w", **pad)
        ttk.Entry(paths, textvariable=self.models_dir_var, width=52).grid(row=3, column=1, sticky="w", **pad)
        ttk.Button(paths, text="选择文件夹", command=self._choose_models_dir_global).grid(row=3, column=2, **pad)
        ttk.Label(paths, text="（与顶部“当前模型库”共用，训练好的模型可在②页签中直接复用）",
                  style="CardMuted.TLabel").grid(row=4, column=1, sticky="w", padx=6)

        params = self._card(wrap, title="参数设置")

        ttk.Label(params, text="每人随机抽样张数区间：", style="Card.TLabel").grid(row=1, column=0, sticky="w", **pad)
        sample_frame = ttk.Frame(params, style="Card.TFrame")
        sample_frame.grid(row=1, column=1, sticky="w", **pad)
        self.auto_sample_min_var = tk.IntVar(value=50)
        self.auto_sample_max_var = tk.IntVar(value=100)
        ttk.Spinbox(sample_frame, from_=10, to=500, textvariable=self.auto_sample_min_var, width=6).pack(side="left")
        ttk.Label(sample_frame, text=" 至 ", style="Card.TLabel").pack(side="left")
        ttk.Spinbox(sample_frame, from_=10, to=1000, textvariable=self.auto_sample_max_var, width=6).pack(side="left")
        ttk.Label(sample_frame, text=" 张（照片不足时自动全部使用）", style="CardMuted.TLabel").pack(side="left")

        ttk.Label(params, text="扫描范围：", style="Card.TLabel").grid(row=2, column=0, sticky="w", **pad)
        self.auto_scope_var = tk.StringVar(value="own_folder")
        scope_frame = ttk.Frame(params, style="Card.TFrame")
        scope_frame.grid(row=2, column=1, columnspan=2, sticky="w", **pad)
        ttk.Radiobutton(scope_frame, text="仅在本人所在子文件夹内识别提取（推荐）",
                         variable=self.auto_scope_var, value="own_folder").pack(anchor="w")
        ttk.Radiobutton(scope_frame, text="扫描整个相册（含其他人物子文件夹，可发现串场照片）",
                         variable=self.auto_scope_var, value="whole_album").pack(anchor="w")

        ttk.Label(params, text="聚类相似度阈值：", style="Card.TLabel").grid(row=3, column=0, sticky="w", **pad)
        self.auto_cluster_th_var = tk.DoubleVar(value=0.55)
        ttk.Scale(params, from_=0.3, to=0.8, orient="horizontal", variable=self.auto_cluster_th_var,
                  length=220).grid(row=3, column=1, sticky="w", **pad)
        self.auto_cluster_th_label = tk.StringVar(value="0.55")
        ttk.Label(params, textvariable=self.auto_cluster_th_label, style="Card.TLabel").grid(
            row=3, column=2, sticky="w", **pad)
        self.auto_cluster_th_var.trace_add(
            "write", lambda *a: self.auto_cluster_th_label.set(f"{self.auto_cluster_th_var.get():.2f}"))

        ttk.Label(params, text="归档匹配相似度阈值：", style="Card.TLabel").grid(row=4, column=0, sticky="w", **pad)
        self.auto_match_th_var = tk.DoubleVar(value=0.45)
        ttk.Scale(params, from_=0.2, to=0.8, orient="horizontal", variable=self.auto_match_th_var,
                  length=220).grid(row=4, column=1, sticky="w", **pad)
        self.auto_match_th_label = tk.StringVar(value="0.45")
        ttk.Label(params, textvariable=self.auto_match_th_label, style="Card.TLabel").grid(
            row=4, column=2, sticky="w", **pad)
        self.auto_match_th_var.trace_add(
            "write", lambda *a: self.auto_match_th_label.set(f"{self.auto_match_th_var.get():.2f}"))

        self.auto_move_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(params, text="移动文件（默认是复制，勾选后将从原相册中移走）",
                         variable=self.auto_move_var).grid(row=5, column=0, columnspan=3, sticky="w", **pad)

        run_card = self._card(wrap)
        self.auto_stage_var = tk.StringVar(value="尚未开始")
        ttk.Label(run_card, textvariable=self.auto_stage_var, style="Status.TLabel").grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(0, 8))
        self.auto_progress = ttk.Progressbar(run_card, length=600, mode="determinate")
        self.auto_progress.grid(row=2, column=0, columnspan=3, sticky="w", pady=(0, 10))
        ttk.Button(run_card, text="▶ 开始一键自动化处理", style="Accent.TButton",
                   command=self._start_auto_pipeline).grid(row=3, column=0, sticky="w")

    def _choose_auto_album(self):
        folder = filedialog.askdirectory(title="选择相册根目录（其下每个子文件夹对应一个人物）")
        if folder:
            self.auto_album_var.set(folder)

    def _choose_auto_output(self):
        folder = filedialog.askdirectory(title="选择提取结果输出目录")
        if folder:
            self.auto_output_var.set(folder)

    def _start_auto_pipeline(self):
        if self.engine is None:
            messagebox.showwarning("提示", "模型仍在加载中，请稍候再试。")
            return

        album_root = self.auto_album_var.get().strip()
        output_root = self.auto_output_var.get().strip()
        models_dir = self.models_dir_var.get().strip() or DEFAULT_MODELS_DIR

        if not album_root or not os.path.isdir(album_root):
            messagebox.showwarning("提示", "请选择有效的相册根目录。")
            return
        if not output_root:
            messagebox.showwarning("提示", "请选择提取结果输出目录。")
            return

        sample_min = self.auto_sample_min_var.get()
        sample_max = self.auto_sample_max_var.get()
        if sample_min > sample_max:
            sample_min, sample_max = sample_max, sample_min

        cluster_th = self.auto_cluster_th_var.get()
        match_th = self.auto_match_th_var.get()
        scope = self.auto_scope_var.get()
        copy_mode = "move" if self.auto_move_var.get() else "copy"

        self.auto_progress["value"] = 0
        self.auto_stage_var.set("正在启动...")

        def progress_fn(cur, total):
            self.auto_progress["maximum"] = max(total, 1)
            self.auto_progress["value"] = cur

        def stage_fn(text):
            self.auto_stage_var.set(text)
            self.auto_progress["value"] = 0

        def task():
            try:
                self.db.set_models_dir(models_dir)
                self.models_dir_var.set(models_dir)
                reg_summary, scan_results = run_auto_pipeline(
                    self.engine, models_dir, album_root, output_root,
                    sample_min=sample_min, sample_max=sample_max,
                    cluster_threshold=cluster_th, match_threshold=match_th,
                    scan_scope=scope, copy_mode=copy_mode,
                    log_fn=self._log, stage_fn=stage_fn, progress_fn=progress_fn,
                )
                self._refresh_all_person_lists()

                lines = []
                for name in reg_summary:
                    count = len(scan_results.get(name, []))
                    lines.append(f"{name}: 归档 {count} 张")
                summary_text = "\n".join(lines) if lines else "没有人物成功处理"
                self.auto_stage_var.set("全部完成")
                messagebox.showinfo("自动化处理完成", summary_text)
            except Exception as e:
                self._log(f"自动化处理发生错误: {e}")
                self.auto_stage_var.set("发生错误，请查看日志")
                messagebox.showerror("错误", str(e))

        threading.Thread(target=task, daemon=True).start()

    # ============================================================
    # Tab 1: 手动·人物注册
    # ============================================================
    def _build_register_tab(self):
        f = self.tab_register
        wrap = ttk.Frame(f, style="TFrame")
        wrap.pack(fill="both", expand=True)

        card = self._card(wrap, title="注册新人物 / 更新已有人物的模型")
        pad = {"padx": 6, "pady": 6}

        ttk.Label(card, text="人物姓名：", style="Card.TLabel").grid(row=1, column=0, sticky="w", **pad)
        self.reg_name_var = tk.StringVar()
        ttk.Entry(card, textvariable=self.reg_name_var, width=30).grid(row=1, column=1, sticky="w", **pad)

        ttk.Label(card, text="照片文件夹：", style="Card.TLabel").grid(row=2, column=0, sticky="w", **pad)
        self.reg_folder_var = tk.StringVar()
        ttk.Entry(card, textvariable=self.reg_folder_var, width=52).grid(row=2, column=1, sticky="w", **pad)
        ttk.Button(card, text="选择文件夹", command=self._choose_reg_folder).grid(row=2, column=2, **pad)

        self.reg_overwrite_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(card, text="覆盖该人物已有的注册记录（不勾选则为增量追加）",
                         variable=self.reg_overwrite_var).grid(row=3, column=0, columnspan=3, sticky="w", **pad)

        self.reg_progress = ttk.Progressbar(card, length=500, mode="determinate")
        self.reg_progress.grid(row=4, column=0, columnspan=3, sticky="w", pady=(8, 10))

        ttk.Button(card, text="▶ 开始注册 / 训练", style="Accent.TButton",
                   command=self._start_register).grid(row=5, column=0, sticky="w")

    def _choose_reg_folder(self):
        folder = filedialog.askdirectory(title="选择人物照片文件夹")
        if folder:
            self.reg_folder_var.set(folder)

    def _start_register(self):
        if self.engine is None:
            messagebox.showwarning("提示", "模型仍在加载中，请稍候再试。")
            return
        name = self.reg_name_var.get().strip()
        folder = self.reg_folder_var.get().strip()
        if not name:
            messagebox.showwarning("提示", "请输入人物姓名。")
            return
        if not folder or not os.path.isdir(folder):
            messagebox.showwarning("提示", "请选择有效的照片文件夹。")
            return

        overwrite = self.reg_overwrite_var.get()
        self.reg_progress["value"] = 0

        def progress_fn(cur, total):
            self.reg_progress["maximum"] = max(total, 1)
            self.reg_progress["value"] = cur

        def task():
            try:
                ok = register_person(
                    self.engine, self.db, name, folder,
                    overwrite=overwrite, log_fn=self._log, progress_fn=progress_fn
                )
                if ok:
                    self._log(f"人物「{name}」注册成功，已保存至 {self.db.models_dir}")
                self._refresh_all_person_lists()
            except Exception as e:
                self._log(f"注册过程发生错误: {e}")

        threading.Thread(target=task, daemon=True).start()

    # ============================================================
    # Tab 2: 手动·相册扫描与归档（可指定使用哪些人物模型）
    # ============================================================
    def _build_scan_tab(self):
        f = self.tab_scan
        wrap = ttk.Frame(f, style="TFrame")
        wrap.pack(fill="both", expand=True)

        card_top = ttk.Frame(wrap, style="TFrame")
        card_top.pack(fill="both", expand=True)

        left = self._card_inline(card_top, title="① 选择要识别的人物（复用已训练模型）", side="left", width_ratio=0.38)
        right = self._card_inline(card_top, title="② 扫描设置", side="left", width_ratio=0.62)

        # ---- 左侧：人物多选列表 ----
        list_frame = tk.Frame(left, bg=COLOR_CARD)
        list_frame.grid(row=1, column=0, columnspan=3, sticky="nsew", pady=(0, 8))
        left.grid_rowconfigure(1, weight=1)
        left.grid_columnconfigure(0, weight=1)

        self.scan_person_listbox = tk.Listbox(
            list_frame, height=12, selectmode="multiple",
            bg="white", fg=COLOR_TEXT, relief="flat", highlightthickness=1,
            highlightbackground=COLOR_BORDER, font=self.font_base, activestyle="none",
            selectbackground=COLOR_ACCENT, selectforeground="white",
        )
        self.scan_person_listbox.pack(fill="both", expand=True, side="left")
        sb = ttk.Scrollbar(list_frame, command=self.scan_person_listbox.yview)
        sb.pack(side="right", fill="y")
        self.scan_person_listbox["yscrollcommand"] = sb.set

        btn_row = ttk.Frame(left, style="Card.TFrame")
        btn_row.grid(row=2, column=0, columnspan=3, sticky="w")
        ttk.Button(btn_row, text="全选", command=self._scan_select_all).pack(side="left", padx=(0, 6))
        ttk.Button(btn_row, text="全不选", command=self._scan_select_none).pack(side="left", padx=6)
        ttk.Button(btn_row, text="↻ 刷新", command=self._refresh_all_person_lists).pack(side="left", padx=6)

        ttk.Label(left, text="不勾选任何人物则默认识别全部已注册人物。",
                  style="CardMuted.TLabel", wraplength=280).grid(
            row=3, column=0, columnspan=3, sticky="w", pady=(8, 0))

        # ---- 右侧：扫描参数 ----
        pad = {"padx": 6, "pady": 6}
        ttk.Label(right, text="待扫描相册文件夹：", style="Card.TLabel").grid(row=1, column=0, sticky="w", **pad)
        self.scan_album_var = tk.StringVar()
        ttk.Entry(right, textvariable=self.scan_album_var, width=38).grid(row=1, column=1, sticky="w", **pad)
        ttk.Button(right, text="选择", command=self._choose_album_folder).grid(row=1, column=2, **pad)

        ttk.Label(right, text="结果输出文件夹：", style="Card.TLabel").grid(row=2, column=0, sticky="w", **pad)
        self.scan_output_var = tk.StringVar()
        ttk.Entry(right, textvariable=self.scan_output_var, width=38).grid(row=2, column=1, sticky="w", **pad)
        ttk.Button(right, text="选择", command=self._choose_output_folder).grid(row=2, column=2, **pad)

        ttk.Label(right, text="识别相似度阈值：", style="Card.TLabel").grid(row=3, column=0, sticky="w", **pad)
        self.scan_threshold_var = tk.DoubleVar(value=0.45)
        ttk.Scale(right, from_=0.2, to=0.8, orient="horizontal", variable=self.scan_threshold_var,
                  length=200).grid(row=3, column=1, sticky="w", **pad)
        self.threshold_label_var = tk.StringVar(value="0.45")
        ttk.Label(right, textvariable=self.threshold_label_var, style="Card.TLabel").grid(
            row=3, column=2, sticky="w", **pad)
        self.scan_threshold_var.trace_add(
            "write", lambda *a: self.threshold_label_var.set(f"{self.scan_threshold_var.get():.2f}"))

        self.scan_move_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(right, text="移动文件（默认是复制，勾选后将从原相册中移走）",
                         variable=self.scan_move_var).grid(row=4, column=0, columnspan=3, sticky="w", **pad)

        self.scan_progress = ttk.Progressbar(right, length=420, mode="determinate")
        self.scan_progress.grid(row=5, column=0, columnspan=3, sticky="w", pady=(10, 10))

        ttk.Button(right, text="▶ 开始扫描并归档", style="Accent.TButton",
                   command=self._start_scan).grid(row=6, column=0, sticky="w", **pad)

    def _card_inline(self, parent, title, side="left", width_ratio=0.5):
        """在同一行内并排放置的卡片（用于扫描页签左右两栏布局）"""
        outer = tk.Frame(parent, bg=COLOR_BORDER)
        outer.pack(side=side, fill="both", expand=True, padx=8, pady=(0, 14))
        inner = tk.Frame(outer, bg=COLOR_CARD)
        inner.pack(fill="both", expand=True, padx=1, pady=1)
        card = ttk.Frame(inner, style="Card.TFrame", padding=(16, 14))
        card.pack(fill="both", expand=True)
        ttk.Label(card, text=title, style="CardTitle.TLabel").grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 10))
        return card

    def _scan_select_all(self):
        self.scan_person_listbox.select_set(0, tk.END)

    def _scan_select_none(self):
        self.scan_person_listbox.select_clear(0, tk.END)

    def _refresh_scan_person_list(self):
        self.scan_person_listbox.delete(0, tk.END)
        self._scan_person_names = []
        for name, count in self.db.list_people().items():
            self.scan_person_listbox.insert(tk.END, f"{name}   （样本 {count}）")
            self._scan_person_names.append(name)

    def _get_selected_scan_names(self):
        sel = self.scan_person_listbox.curselection()
        if not sel:
            return None  # 未勾选任何人物 => 识别全部
        return [self._scan_person_names[i] for i in sel]

    def _choose_album_folder(self):
        folder = filedialog.askdirectory(title="选择待识别的相册文件夹")
        if folder:
            self.scan_album_var.set(folder)

    def _choose_output_folder(self):
        folder = filedialog.askdirectory(title="选择结果输出文件夹")
        if folder:
            self.scan_output_var.set(folder)

    def _start_scan(self):
        if self.engine is None:
            messagebox.showwarning("提示", "模型仍在加载中，请稍候再试。")
            return
        album = self.scan_album_var.get().strip()
        output = self.scan_output_var.get().strip()
        if not album or not os.path.isdir(album):
            messagebox.showwarning("提示", "请选择有效的相册文件夹。")
            return
        if not output:
            messagebox.showwarning("提示", "请选择结果输出文件夹。")
            return
        if not self.db.identities:
            messagebox.showwarning("提示", "当前模型库中没有任何已注册人物，请先训练/注册，或在顶部切换到已有模型库。")
            return

        target_names = self._get_selected_scan_names()
        threshold = self.scan_threshold_var.get()
        copy_mode = "move" if self.scan_move_var.get() else "copy"
        self.scan_progress["value"] = 0

        def progress_fn(cur, total):
            self.scan_progress["maximum"] = max(total, 1)
            self.scan_progress["value"] = cur

        def task():
            try:
                results = scan_album(
                    self.engine, self.db, album, output,
                    threshold=threshold, target_names=target_names, copy_mode=copy_mode,
                    log_fn=self._log, progress_fn=progress_fn
                )
                summary = "，".join(f"{k}: {len(v)} 张" for k, v in results.items()) or "无匹配结果"
                self._log(f"归档完成 —— {summary}")
                messagebox.showinfo("完成", f"扫描完成！\n{summary}")
            except Exception as e:
                self._log(f"扫描过程发生错误: {e}")

        threading.Thread(target=task, daemon=True).start()

    # ============================================================
    # Tab 3: 模型库管理
    # ============================================================
    def _build_manage_tab(self):
        f = self.tab_manage
        wrap = ttk.Frame(f, style="TFrame")
        wrap.pack(fill="both", expand=True)

        card = self._card(wrap, title="当前模型库中的已注册人物")

        list_frame = tk.Frame(card, bg=COLOR_CARD)
        list_frame.grid(row=1, column=0, columnspan=3, sticky="nsew", pady=(0, 10))
        card.grid_rowconfigure(1, weight=1)
        card.grid_columnconfigure(0, weight=1)

        self.manage_listbox = tk.Listbox(
            list_frame, height=15, bg="white", fg=COLOR_TEXT, relief="flat",
            highlightthickness=1, highlightbackground=COLOR_BORDER, font=self.font_base,
            activestyle="none", selectbackground=COLOR_ACCENT, selectforeground="white",
        )
        self.manage_listbox.pack(fill="both", expand=True, side="left")
        sb = ttk.Scrollbar(list_frame, command=self.manage_listbox.yview)
        sb.pack(side="right", fill="y")
        self.manage_listbox["yscrollcommand"] = sb.set

        btn_row = ttk.Frame(card, style="Card.TFrame")
        btn_row.grid(row=2, column=0, columnspan=3, sticky="w")
        ttk.Button(btn_row, text="↻ 刷新列表", command=self._refresh_all_person_lists).pack(side="left", padx=(0, 8))
        ttk.Button(btn_row, text="删除选中人物", command=self._delete_selected_person).pack(side="left", padx=8)

        self._refresh_all_person_lists()

    def _refresh_all_person_lists(self):
        """刷新模型库路径条、管理页签列表、扫描页签的人物多选列表 —— 保证三处始终一致，
        这样任何一处训练/注册出的人物模型都能在扫描页签里被立刻选中复用。"""
        self.db.load()
        people = self.db.list_people()

        self.manage_listbox.delete(0, tk.END)
        for name, count in people.items():
            self.manage_listbox.insert(tk.END, f"{name}    （已注册样本：{count}）")

        if hasattr(self, "scan_person_listbox"):
            self._refresh_scan_person_list()

        if hasattr(self, "model_count_label"):
            self.model_count_label.configure(text=f"共 {len(people)} 个已注册人物")

    def _delete_selected_person(self):
        sel = self.manage_listbox.curselection()
        if not sel:
            return
        text = self.manage_listbox.get(sel[0])
        name = text.split("    ")[0]
        if messagebox.askyesno("确认", f"确定要删除人物「{name}」的注册记录吗？"):
            self.db.remove_person(name)
            self._refresh_all_person_lists()
            self._log(f"已删除人物「{name}」的注册记录")

    # ---------------------------------------------------------- 日志相关
    def _log(self, msg):
        self.log_queue.put(str(msg))

    def _poll_log_queue(self):
        try:
            while True:
                msg = self.log_queue.get_nowait()
                self.log_text.configure(state="normal")
                self.log_text.insert(tk.END, msg + "\n")
                self.log_text.see(tk.END)
                self.log_text.configure(state="disabled")
        except queue.Empty:
            pass
        self.after(150, self._poll_log_queue)


if __name__ == "__main__":
    app = App()
    app.mainloop()
