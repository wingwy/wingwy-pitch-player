# -*- coding: utf-8 -*-
"""独立音高播放器：播放列表 / 排序 / 拖放 / 实时曲线。音高准备在后台静默进行。"""
from __future__ import annotations

import os
from importlib.util import find_spec
from pathlib import Path
import queue
import re
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(BASE, "vendor")
if os.path.isdir(VENDOR) and VENDOR not in sys.path:
    sys.path.insert(0, VENDOR)

import config as CFG
from config import OPEN_FILETYPES, note_to_hz, px
from audio_eq import CUSTOM, EQ_LIMIT, FLAT, PRESETS
from audio_player import AudioPlayer
from file_identity import file_id, file_stamp
from grade_batch import GradeBatch
from grade_store import GradeStore, playlist_grade
from harmony_gate import filter_harmony
from harmony_suspect import ROLES as SUSPECT_ROLES, suspect_frames
from lyrics_lrc import LyricTimeline, read_sidecar
from pitch_analysis import AnalysisJob, pitch_store
from pitch_canvas import PitchCanvas
from pitch_display import STYLES as CURVE_STYLES
from pitch_distribution import PitchDistribution
from pitch_edit import (PitchEdits, applicable_suspects, export_record, harmony_at_level, harmony_without_suspects,
                        manual_mask, working_tracks)
from pitch_file import EXT as PCH_EXT, FRAME_SEC as PCH_STEP, matching_audio, write_pitch
from pitch_separation import SEP_SR
from pitch_shift import KEY_VALUES, LIMIT as TRANSPOSE_LIMIT, key_label
from pitch_store import duration_ms, read_stamped_pitch
from pitch_theme import PALETTES
from player_environment import RuntimeTasks
from player_options import FieldHelp, PlayerOptions
from player_ui import (BG, CYAN, DIM, EDGE, FIELD, ICE, RED, TEXT, VIOLET, GradeTreeview,
                       LineSlider, SpaceSkin, StarBanner, dark_notice, font)
from song_overview import RATING_LEGEND, lead_for_rating, prepare_track, rate_melody, summarize
import f0_engine
import playlist_io
from stem_cache import LABELS as STEM_LABELS, StemBundle, StemWorkspace, export_stems

try:
    from tkinterdnd2 import TkinterDnD, DND_FILES
    HAS_DND = True
except Exception:
    HAS_DND = False

PLAYLIST_FILTER = [("播放列表", "*.m3u8 *.m3u")]
PCH_FILTER = [("音高播放器音高文件", "*.pch")]
GRADE_COLUMNS = {"grade_male": ("男生", "male"), "grade_female": ("女生", "female")}


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.v = {}
        self.tracks = []            # dict: path/title/dur/status
        self.current_path = ""
        self.sort_col = None
        self.sort_reverse = False
        self._grade_column = "grade_male"
        self._shuffle = playlist_io.ShuffleQueue()
        self.job = None
        self._done_sig = ""
        self._pending_job = None
        self._auto_timer = None
        self._source_stamp = None
        self._stem_paths = {}
        self._stem_role = "mix"
        self._stem_request = None
        self._stem_recipe = ""
        self._stem_workspace = StemWorkspace()
        self._saved_stems = {}
        self._saving_stems = set()
        self._pitch_record = None
        self._pitch_file = None  # (path, stamp) of the loaded or saved PCH
        self._pitch_edits = None
        self._edit_mode = tk.BooleanVar(master=root, value=False)
        self._edit_tool = "pan"
        self._record_grade = None
        self._prepared_tracks = None
        self._grade_pending = []
        self._grade_running = False
        self._grade_stop = threading.Event()
        self._grade_update = None
        self._grade_update_started = False
        self._raw_harmony = None
        self._suspect_job = None
        self._suspect_mask = None
        self._suspect_split = None
        self._suspect_problem = ""
        self._pending_pitch_export = None
        self.suspect_status = tk.StringVar(master=root, value="")
        self._lyrics = LyricTimeline()
        self._settings_win = None
        self._eq_save_id = None
        self._harmony_combo = None
        self._model_controls = {}
        self._method_combo = None
        self.player = AudioPlayer()
        self._tick_id = None
        self._scrubbing = False
        self._was_playing = False
        self._closed = False
        self._ui_pump_id = None
        self.ui_q = queue.Queue()
        self._runtime_tasks = RuntimeTasks(self)
        self._log_buf = []
        self._drag_iid = None
        self._drop_iid = None
        self._ui_last = 0.0

        self._init_vars()
        self.skin = SpaceSkin(root)
        root.iconphoto(True, self.skin.artwork(64), self.skin.artwork(32), self.skin.artwork(16))
        self._build_layout()
        self._bind_list()
        self._bind_keys()
        self._bind_traces()
        self.apply_view_settings()
        self.pitch_canvas.set_display_style(self.v["curve_style"].get())
        self.pitch_canvas.set_preview(self.v["preview_ahead"].get())
        self._sync_pitch_mode()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._set_status("就绪 · 添加音频即可播放")
        self._pump_ui()
        self.player.set_volume(self.v["volume"].get() / 100.0)
        self.apply_equalizer(store=False)
        self.scale_vol.set(self.v["volume"].get())
        self.lbl_vol.configure(text=f"{int(self.v['volume'].get())}%")
        if playlist_io.LAST_PLAYLIST.is_file():
            self.load_playlist(playlist_io.LAST_PLAYLIST, restore=True)
        if not os.environ.get("PLAYER_SMOKE") and not self.v["runtime_intro_seen"].get():
            root.after(0, self._show_runtime_intro)

    # -- 基础 -------------------------------------------------------------
    def _init_vars(self):
        settings = {**CFG.DEFAULTS, **CFG.load_settings()}
        fallback = ("pyin" if CFG.PACKAGED and not (os.path.isfile(f0_engine.RMVPE_WEIGHT) and find_spec("torch") is not None)
                    else settings["method"])
        self._methods = {"standard_method": settings.pop("standard_method", fallback),
                         "precise_method": settings.pop("precise_method", "rmvpe")}
        self._changing_method = False
        settings["method"] = self._methods[self._method_key(settings["pitch_mode"])]
        self.eq_gains = settings.pop("eq_gains", FLAT)
        for key, default in settings.items():
            if isinstance(default, bool):
                var = tk.BooleanVar(value=default)
            elif isinstance(default, int):
                var = tk.IntVar(value=default)
            elif isinstance(default, float):
                var = tk.DoubleVar(value=default)
            else:
                var = tk.StringVar(value=default)
            self.v[key] = var
        self.v.pop("file", None)

    def _build_layout(self):
        root = self.root
        root.title(f"{CFG.APP_NAME} V{CFG.APP_VERSION}")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        minw, minh = min(px(1000), sw-px(32)), min(px(650), sh-px(80))
        w, h = max(minw, min(int(sw*.89), px(1550))), max(minh, min(int(sh*.87), px(880)))
        root.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 5)}")
        root.minsize(minw, minh)
        self.header = StarBanner(root, self.skin, CFG.APP_NAME, CFG.APP_ENGLISH)
        self.header.pack(fill="x")
        self.btn_settings = ttk.Button(self.header, text="设置", image=self.skin.icon("settings", size=15),
                                       compound="left", style="Header.TButton", command=self.open_settings)
        self.mode_badge = ttk.Label(self.header, style="Badge.TLabel", width=11, anchor="center")
        title = "关闭歌词" if self.v["show_lyrics"].get() else "显示歌词"
        self.btn_lyrics = ttk.Button(self.header, text=title, style="Header.TButton", command=self.toggle_lyrics)
        self.btn_runtime = ttk.Button(self.header, image=self.skin.icon("alert", ICE, 14), compound="left",
                                      style="Header.Alert.TButton", command=lambda: self.open_settings("runtime"))
        self._show_runtime_prompt()
        self._build_dock(root)  # 先给底栏留空间，缩窗时优先缩曲线而不是裁播放键。

        outer = ttk.Frame(root, style="Shell.TFrame", padding=(px(12), px(11), px(12), px(7)))
        outer.pack(fill="both", expand=True, side="top")
        outer.rowconfigure(0, weight=1)
        outer.columnconfigure(0, weight=1)

        main = ttk.PanedWindow(outer, orient="horizontal", style="Space.TPanedwindow")
        main.grid(row=0, column=0, sticky="nsew")

        left = ttk.Frame(main, padding=(px(11), px(9), px(11), px(8)))
        main.add(left, weight=0)
        library = ttk.Frame(left)
        library.pack(fill="x", pady=(0, px(8)))
        ttk.Label(library, text="播放列表", style="Heading.TLabel").pack(side="left")
        self.lbl_library = ttk.Label(library, text="0 首", style="Hint.TLabel")
        self.lbl_library.pack(side="right")
        bar = self.library_tools = ttk.Frame(left)
        bar.pack(fill="x", pady=(0, px(5)))
        self.library_help = FieldHelp(root, self.skin)
        for slot, (label, icon, action, help_text) in enumerate((
                ("添加音乐", "file-add", self.add_files, "添加音乐 / 打开音高文件"),
                ("打开列表", "open-folder", self.open_playlist, "打开播放列表…"),
                ("保存列表", "save", self.export_playlist, "保存播放列表…"),
                ("移除", "cross", self.remove_selected, "移除所选曲目（不删除文件）"),
                ("清空", "trash", self.clear_list, "清空播放列表（不删除文件）"),
                ("随机播放", "shuffle", self._toggle_shuffle, "随机播放 · 本轮不重复，不改变列表顺序"),
                ("更新等级", "refresh", self._toggle_grade_update, "更新当前播放列表等级：已测直接匹配，未测精细测音；再点停止。"))):
            button = ttk.Button(bar, text=label, image=self.skin.icon(icon, size=18), compound="image",
                                style="Library.TButton", command=action)
            bar.columnconfigure(slot, weight=1, uniform="list-tools")
            button.grid(row=0, column=slot, sticky="nsew", padx=(0, px(2) if slot < 6 else 0))
            self.library_help.attach(button, icon, help_text, keyboard=True)
            if icon == "shuffle":
                self.shuffle_toggle = button
            elif icon == "refresh":
                self.btn_grade_update = button
                button.state(["disabled"])
        self._sync_shuffle_icon()

        self.order_bar = ttk.Frame(left)
        self.order_bar.pack(fill="x", pady=(0, px(5)))
        self.btn_loop = ttk.Button(self.order_bar, textvariable=self.v["loop_mode"], width=7,
                                   style="Order.TButton", command=self.cycle_loop)
        self.btn_sort_name = ttk.Button(self.order_bar, text="按名称", width=7, style="Order.TButton",
                                        command=lambda: self.sort_by("title"))
        self.btn_sort_grade = ttk.Button(self.order_bar, text="按等级", width=7, style="Order.TButton",
                                         command=lambda: self.sort_by(self._grade_column))
        self.library_help.attach(self.btn_sort_grade, "grade-sort",
                                 "按发光符号对应的等级排序；再点一次切换升降序。列表中前男后女。\n" + RATING_LEGEND,
                                 keyboard=True)
        self.grade_choices = {}
        for column, (label, icon) in GRADE_COLUMNS.items():
            button = ttk.Button(self.order_bar, text=label, compound="image", image=self.skin.icon(icon, size=15),
                                style="Order.TButton", command=lambda c=column: self.sort_by(c))
            self.library_help.attach(button, column, f"按{label}等级排序", keyboard=True)
            self.grade_choices[column] = button
        for slot, button in enumerate((self.btn_loop, self.btn_sort_name, self.btn_sort_grade, *self.grade_choices.values())):
            self.order_bar.columnconfigure(slot, weight=2 if slot < 3 else 1, uniform="list-order")
            button.grid(row=0, column=slot, sticky="nsew", padx=(0, px(4) if slot < 2 else px(2) if slot < 4 else 0))
        self._sync_grade_choice()
        self.grade_feedback = ttk.Label(left, style="Hint.TLabel", width=1, anchor="w")

        ttk.Label(left, text="拖入音频或 .pch · 双击曲目播放", style="Hint.TLabel").pack(side="bottom", anchor="w", pady=(px(8), 0))
        tree_frame = self._library_tree_frame = ttk.Frame(left)
        tree_frame.pack(fill="both", expand=True)
        cols = ("no", "title", "grade", "dur")
        self.tree = GradeTreeview(tree_frame, columns=cols, show="headings", selectmode="extended", height=7)
        for key, text, width, anchor in (("no", "#", 29, "center"), ("title", "曲目", 130, "w"),
                                         ("grade", "等级", 43, "center"), ("dur", "时长", 54, "center")):
            self.tree.heading(key, text=text, anchor=anchor, command=lambda c=key: self.sort_by(
                c if c != "grade" else self._grade_column))
            self.tree.column(key, width=px(width), anchor=anchor, stretch=key == "title")
        self.tree.pack(fill="both", expand=True, side="left")
        sb = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        sb.pack(side="right", fill="y")
        self.tree.configure(yscrollcommand=lambda *args: (sb.set(*args), self.tree.refresh_grade_cells()))
        self.tree.tag_configure("current", foreground=VIOLET, background="#26264a")
        self.tree.tag_configure("playing", foreground="#e6dbff", background="#312752")
        self.tree.tag_configure("working", foreground="#f4bc78")

        right = ttk.Frame(main, padding=(px(9), px(7), px(9), px(6)))
        main.add(right, weight=1)
        tools = self._curve_toolbar = ttk.Frame(right)
        tools.pack(fill="x", pady=(0, px(6)))
        self._view_tools = ttk.Frame(tools)
        self._view_tools.pack(side="left")
        ttk.Checkbutton(self._view_tools, text="播放高亮", variable=self.v["reveal"],
                        command=self.on_reveal_toggle).pack(side="left")
        ttk.Checkbutton(self._view_tools, text="自动跟随", variable=self.v["follow"],
                        command=self.on_follow_toggle).pack(side="left", padx=(px(8), 0))
        ttk.Button(self._view_tools, text="全曲视图", style="Ghost.TButton",
                   command=self.pitch_canvas_reset).pack(side="left", padx=(px(8), 0))
        self.edit_toggle = ttk.Checkbutton(tools, text="编辑模式", variable=self._edit_mode, command=self._toggle_editor)
        self.edit_toggle.pack(side="left", padx=(px(8), 0))
        self.curve_legend = ttk.Frame(tools)
        self.curve_legend.pack(side="right")
        self.lbl_lead = ttk.Label(self.curve_legend, text="━ 主旋律", foreground=CYAN, style="Hint.TLabel")
        self.lbl_harmony = ttk.Label(self.curve_legend, style="Hint.TLabel")
        self.check_lead = ttk.Checkbutton(self.curve_legend, text="主旋律", variable=self.v["show_lead"],
                                         style="Lead.TCheckbutton", command=self.on_track_visibility)
        self.check_harmony = ttk.Checkbutton(self.curve_legend, text="和声", variable=self.v["show_harmony"],
                                            style="Harmony.TCheckbutton", command=self.on_track_visibility)
        for control in (self.check_lead, self.check_harmony):
            control.bind("<Return>", lambda event: event.widget.invoke())

        self.edit_bar = ttk.Frame(tools)
        self._build_edit_bar()
        self.pitch_canvas = PitchCanvas(right, on_seek=self.seek, on_edit=self._apply_edit,
                                       theme=self.v["plot_theme"].get(), height=px(300))
        self.pitch_canvas.ambient.set_playback(lambda: (self.player.playing and not self._scrubbing, self.player.listened_seconds))
        voice_bar = self._voice_bar = ttk.Frame(right)
        voice_bar.pack(side="bottom", fill="x", pady=(px(7), 0))
        voice_bar.columnconfigure(1, weight=1)
        actions = self._voice_actions = ttk.Frame(voice_bar)
        actions.grid(row=1, column=0, sticky="w")
        self.save_stems_toggle = ttk.Checkbutton(actions, text="总是保存分离音轨", variable=self.v["save_stems"],
                                                 command=self.on_save_stems_toggle)
        self.save_stems_toggle.pack(side="left")
        exports = self._voice_exports = ttk.Frame(actions)
        exports.pack(side="left", padx=(px(10), 0))
        self.btn_export_pitch = ttk.Button(exports, text="导出音高文件…", style="Ghost.TButton", command=self.choose_export_pitch)
        self.btn_export_pitch.state(["disabled"])
        self.btn_export_pitch.pack(side="right")
        self.btn_export_stems = ttk.Button(exports, text="导出 WAV…", style="Ghost.TButton", command=self.choose_export_stems)
        self.btn_export_stems.pack(side="right", padx=(0, px(7)))
        self.stem_bar = ttk.Frame(voice_bar)
        self.stem_bar.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, px(4)))
        ttk.Label(self.stem_bar, text="试听音轨", style="Hint.TLabel").pack(side="left", padx=(0, px(9)))
        self.stem_buttons = {role: ttk.Button(self.stem_bar, text=label, command=lambda r=role: self.listen_to(r))
                             for role, label in STEM_LABELS.items()}
        self.pitch_distribution = PitchDistribution(voice_bar, self.v["plot_theme"].get())
        self._overview_layout = None
        voice_bar.bind("<Configure>", self._place_song_distribution)
        self.pitch_canvas.pack(fill="both", expand=True)
        self._sync_edit_ui()

        footer = ttk.Frame(outer, style="Shell.TFrame")
        footer.grid(row=1, column=0, sticky="ew", pady=(px(7), 0))
        self.btn_remeasure = ttk.Button(footer, text="重新测音", style="Shell.TButton", command=self.remeasure)
        self.btn_remeasure.pack(side="right")
        self.log_checkbox = ttk.Checkbutton(footer, text="显示日志", variable=self.v["show_log"],
                                            command=self.toggle_log_panel)
        self.log_checkbox.pack(side="right", padx=(px(8), px(8)))
        self.curve_style_combo = ttk.Combobox(footer, textvariable=self.v["curve_style"], width=7,
                                              state="readonly", values=CURVE_STYLES)
        self.curve_style_combo.pack(side="right")
        self.curve_style_combo.bind("<<ComboboxSelected>>", self.on_display_style)
        ttk.Label(footer, text="曲线", style="Shell.TLabel").pack(side="right", padx=(px(8), px(4)))
        self.theme_combo = ttk.Combobox(footer, textvariable=self.v["plot_theme"], width=6,
                                        state="readonly", values=tuple(PALETTES))
        self.theme_combo.pack(side="right")
        self.theme_combo.bind("<<ComboboxSelected>>", self.on_plot_theme)
        ttk.Label(footer, text="画布", style="Shell.TLabel").pack(side="right", padx=(px(8), px(4)))
        transpose = ttk.Frame(footer, style="Shell.TFrame")
        transpose.pack(side="right", padx=(px(6), px(12)))
        ttk.Label(transpose, text="试听移调", style="Shell.TLabel").pack(side="left", padx=(0, px(4)))
        self.btn_key_down = ttk.Button(transpose, text="−", width=2, style="Shell.TButton",
                                       command=lambda: self.set_transpose(self.player.transpose-1))
        self.btn_key_down.pack(side="left")
        self.transpose_combo = ttk.Combobox(transpose, values=KEY_VALUES, width=7, state="readonly", justify="center")
        self.transpose_combo.set(key_label(0))
        self.transpose_combo.pack(side="left", padx=px(2))
        self.transpose_combo.bind("<<ComboboxSelected>>", lambda _e: self.set_transpose(self.transpose_combo.get()))
        self.btn_key_up = ttk.Button(transpose, text="+", width=2, style="Shell.TButton",
                                     command=lambda: self.set_transpose(self.player.transpose+1))
        self.btn_key_up.pack(side="left")
        self.lbl_status = ttk.Label(footer, text="", style="Status.TLabel", anchor="w", width=1)
        self.lbl_status.pack(side="left", fill="x", expand=True)

        self.log_panel = ttk.Frame(outer)
        log_scroll = ttk.Scrollbar(self.log_panel, orient="vertical")
        log_scroll.pack(side="right", fill="y")
        self.log_text = tk.Text(self.log_panel, height=5, wrap="word", state="disabled", undo=False,
                                bg=FIELD, fg=TEXT, selectbackground="#413568", selectforeground=TEXT,
                                highlightthickness=1, highlightbackground=EDGE, highlightcolor=CYAN,
                                padx=px(9), pady=px(4), borderwidth=0, relief="flat", exportselection=False, font=font(11),
                                yscrollcommand=log_scroll.set)
        self.log_text.pack(side="left", fill="x", expand=True)
        log_scroll.configure(command=self.log_text.yview)
        self.toggle_log_panel(save=False)

    def _build_dock(self, root):
        dock = ttk.Frame(root, style="Dock.TFrame", padding=(px(17), px(8), px(17), px(7)))
        dock.pack(fill="x", side="bottom")
        for i, minimum, weight in ((0, 188, 1), (1, 360, 4), (2, 203, 1)):
            dock.columnconfigure(i, minsize=px(minimum), weight=weight)
        now = ttk.Frame(dock, style="Dock.TFrame")
        now.grid(row=0, column=0, sticky="w")
        ttk.Label(now, image=self.skin.artwork(47), style="Dock.TLabel").pack(side="left", padx=(0, px(11)))
        meta = ttk.Frame(now, style="Dock.TFrame")
        meta.pack(side="left")
        self.lbl_curve = ttk.Label(meta, text="等待播放", style="Now.TLabel", width=17)
        self.lbl_curve.pack(anchor="w")
        self.lbl_track_meta = ttk.Label(meta, style="Dock.TLabel")
        self.lbl_track_meta.pack(anchor="w", pady=(px(3), 0))

        center = ttk.Frame(dock, style="Dock.TFrame")
        center.grid(row=0, column=1, sticky="ew", padx=(px(8), px(10)))
        transport = ttk.Frame(center, style="Dock.TFrame")
        transport.pack(anchor="center", pady=(0, px(2)))
        for key, label, command in (("prev", "上一首", self.prev_track), ("play", "播放", self.toggle_play),
                                    ("next", "下一首", self.next_track), ("stop", "停止", self.stop_play)):
            primary = key == "play"
            btn = ttk.Button(transport, text=label, image=self.skin.icon(key, BG if primary else TEXT, 20 if primary else 17),
                             style="Play.TButton" if primary else "Transport.TButton", command=command)
            btn.pack(side="left", padx=px(4))
            if primary:
                self.btn_play = btn
        progress = ttk.Frame(center, style="Dock.TFrame")
        progress.pack(fill="x")
        self.lbl_time = ttk.Label(progress, text="0:00.0", width=7, style="Clock.TLabel", anchor="e")
        self.lbl_time.pack(side="left")
        self.scale_pos = LineSlider(progress, length=220, step=5, command=self.on_scale_move,
                                    begin=self.on_scrub_start, end=self.on_scrub_end)
        self.scale_pos.pack(side="left", fill="x", expand=True, padx=px(5))
        self.lbl_duration = ttk.Label(progress, text="0:00.0", width=7, style="Clock.TLabel")
        self.lbl_duration.pack(side="left")

        sound = ttk.Frame(dock, style="Dock.TFrame")
        sound.grid(row=0, column=2, sticky="e")
        eqbar = ttk.Frame(sound, style="Dock.TFrame")
        eqbar.pack(anchor="e")
        self.lbl_eq_state = ttk.Label(eqbar, style="Dock.TLabel", width=9, anchor="e")
        self.lbl_eq_state.pack(side="left", padx=px(7))
        self.btn_eq = ttk.Button(eqbar, text="均衡器", image=self.skin.icon("eq", size=15), compound="left",
                                 style="Dock.Accent.TButton", command=lambda: self.open_settings("eq"))
        self.btn_eq.pack(side="right")
        volume = ttk.Frame(sound, style="Dock.TFrame")
        volume.pack(anchor="e", pady=(px(3), 0))
        ttk.Label(volume, image=self.skin.icon("volume", size=16), style="Dock.TLabel").pack(side="left")
        self.scale_vol = LineSlider(volume, length=105, maximum=100, color=CYAN, step=2, command=self.on_volume)
        self.scale_vol.pack(side="left", padx=px(3))
        self.lbl_vol = ttk.Label(volume, text="80%", style="Clock.TLabel", width=5, anchor="e")
        self.lbl_vol.pack(side="left")

    # -- 列表 -------------------------------------------------------------
    def _bind_list(self):
        self.tree.bind("<Double-Button-1>", lambda e: self.on_tree_activate())
        self.tree.bind("<<GradeCellActivate>>", lambda e: self.on_tree_activate())
        self.tree.bind("<ButtonPress-1>", self.on_drag_start, add="+")
        self.tree.bind("<B1-Motion>", self.on_drag_motion, add="+")
        self.tree.bind("<ButtonRelease-1>", self.on_drag_end, add="+")
        if HAS_DND:
            try:
                self.tree.drop_target_register(DND_FILES)
                self.tree.dnd_bind("<<Drop>>", self.on_drop_files)
            except Exception as exc:
                self._log(f"[提示] 拖放注册失败：{exc}")

    def add_files(self):
        paths = filedialog.askopenfilenames(parent=self.root, title="打开音频、MP4 或音高文件", filetypes=OPEN_FILETYPES)
        if paths:
            self.open_inputs(paths)

    def open_inputs(self, paths, *, autoplay=True):
        audio, pitches = [], []
        for item in map(Path, paths):
            (pitches if item.suffix.lower() == PCH_EXT else audio).append(item)
        if audio:
            self.add_paths(audio, autoplay=autoplay and not pitches)
        for item in pitches:
            self.open_pitch_file(item, autoplay=autoplay)

    def save_last_playlist(self):
        try:
            playlist_io.save_playlist(playlist_io.LAST_PLAYLIST, self.track_order(), portable_only=True)
        except OSError as exc:
            self._log(f"[播放列表] 自动保存失败：{exc}")

    def export_playlist(self):
        path = filedialog.asksaveasfilename(parent=self.root, title="保存播放列表", defaultextension=".m3u8",
                                           initialfile="播放列表.m3u8", filetypes=PLAYLIST_FILTER)
        if path:
            try:
                paths = self.track_order()
                playlist_io.save_playlist(path, paths)
                self._set_status(f"已保存 {len(paths)} 首到 {path}")
            except OSError as exc:
                self._set_status(f"保存播放列表失败：{exc}")

    def open_playlist(self):
        path = filedialog.askopenfilename(parent=self.root, title="打开播放列表", filetypes=PLAYLIST_FILTER)
        if path:
            self.load_playlist(path)

    def load_playlist(self, path, restore=False):
        try:
            original = playlist_io.read_playlist(path)
        except (OSError, ValueError) as exc:
            self._set_status(f"读取播放列表失败：{exc}")
            return
        paths = [p for p in original if os.path.isfile(p)]
        missing = len(original) - len(paths)
        if original and not paths:
            self._set_status(f"播放列表中 {missing} 首文件找不到。")
            return
        if not self.clear_list(save=False):
            return
        self.add_paths(paths, autoplay=False, save=False)
        if not restore:
            self.save_last_playlist()
        text = f"已{'恢复' if restore else '打开'}播放列表 · {len(paths)} 首"
        if missing:
            text += f" · 找不到 {missing} 首（已跳过）"
        self._set_status(text)

    def add_paths(self, paths, *, autoplay=True, save=True):
        from audio_decode import probe_duration
        added = []
        existing = {os.path.normcase(t["path"]) for t in self.tracks}
        for path in paths:
            path = os.path.abspath(path)
            if not os.path.isfile(path) or os.path.normcase(path) in existing:
                continue
            existing.add(os.path.normcase(path))
            dur = probe_duration(path)
            track = {"path": path, "title": os.path.basename(path), "dur": dur, "status": "待准备",
                     "grade": None, "grade_epoch": 0}
            self.tracks.append(track)
            added.append(track)
        if not added:
            return
        if self._grade_update is None:
            self.grade_feedback.pack_forget()
        self.rebuild_tree()
        self._set_status(f"已添加 {len(added)} 首，共 {len(self.tracks)} 首")
        if not self.current_path:
            self.load_track(added[0]["path"], autoplay=autoplay, prepare=autoplay)
        self._grade_pending.extend(t for t in added if t["path"] != self.current_path)
        self._start_grade_scan()
        if save:
            self.save_last_playlist()

    def on_drop_files(self, event):
        try:
            paths = self.root.tk.splitlist(event.data)
        except Exception:
            paths = re.findall(r'\{([^}]+)\}|(\S+)', event.data)
            paths = [a or b for a, b in paths]
        self.open_inputs([p for p in paths if os.path.isfile(p)])

    def ordered_tracks(self):
        items = list(self.tracks)
        if self.sort_col in GRADE_COLUMNS:
            attr = GRADE_COLUMNS[self.sort_col][1]
            ranked = [t for t in items if t.get("grade") is not None]
            ranked.sort(key=lambda t: getattr(t["grade"], attr).tenths, reverse=self.sort_reverse)
            return ranked + [t for t in items if t.get("grade") is None]
        if self.sort_col:
            def key(t):
                v = t.get(self.sort_col, "")
                return (v.lower() if isinstance(v, str) else v)
            items.sort(key=key, reverse=self.sort_reverse)
        return items

    def track_order(self):
        return [t["path"] for t in self.ordered_tracks()]

    def rebuild_tree(self):
        stale = set(self.tree.get_children())
        self.lbl_library.configure(text=f"{len(self.tracks)} 首")
        # 复用行，排序或暂停时不会清除当前选择。
        for i, t in enumerate(self.ordered_tracks(), 1):
            path = t["path"]
            current = path == self.current_path
            tags = (("playing" if self.player.playing else "current"),) if current else ()
            grade = t.get("grade")
            values = ("▶" if current else i, os.path.splitext(t["title"])[0], grade.letters if grade else "",
                      self._fmt_clock(t["dur"]))
            if path in stale:
                self.tree.move(path, "", i - 1)
                self.tree.item(path, values=values, tags=tags)
                stale.remove(path)
            else:
                self.tree.insert("", i - 1, iid=path, values=values, tags=tags)
        if stale:
            self.tree.delete(*stale)
        self.tree.refresh_grade_cells()
        indicator = (" ↓" if self.sort_reverse else " ↑") if self.sort_col == "title" else ""
        self.btn_sort_name.configure(text="按名称" + indicator)
        self._sync_grade_choice()
        if self._grade_update is None:
            self.btn_grade_update.state(["!disabled" if self.tracks else "disabled"])

    def _sync_grade_choice(self):
        arrow = (" ↓" if self.sort_reverse else " ↑") if self.sort_col in GRADE_COLUMNS else ""
        self.btn_sort_grade.configure(text="按等级" + arrow)
        for column, button in self.grade_choices.items():
            active = self._grade_column == column
            button.configure(style="Order.Selected.TButton" if active else "Order.TButton",
                             image=self.skin.icon(GRADE_COLUMNS[column][1], ICE if active else DIM, 15))

    def sort_by(self, col):
        if col in GRADE_COLUMNS:
            self._grade_column = col
        if col == "no":
            self.sort_col, self.sort_reverse = None, False
        elif self.sort_col == col:
            self.sort_reverse = not self.sort_reverse
        else:
            self.sort_col, self.sort_reverse = col, col in GRADE_COLUMNS
        self.rebuild_tree()
        self.save_last_playlist()
        label = f"{GRADE_COLUMNS[col][0]}等级" if col in GRADE_COLUMNS else {"title": "名称", "dur": "时长"}.get(col)
        direction = "降序" if self.sort_reverse else "升序"
        self._set_status(f"按{label}{direction}排列" if label else "已恢复手动顺序")

    def _start_grade_scan(self):
        if self._grade_running or self._grade_update is not None or not self._grade_pending or self._closed:
            return
        pending, self._grade_pending = self._grade_pending, []
        live = {id(t) for t in self.tracks}
        batch = [(t, t["path"], t["dur"], t["grade_epoch"]) for t in pending if id(t) in live]
        if not batch:
            return
        self._grade_running = True
        store = pitch_store()
        minimum_ms = self._minimum_note_ms()

        def scan():
            found = []
            try:
                try:
                    rows = store.rows()
                except OSError:
                    rows = []
                db = GradeStore(store.directory, minimum_ms)
                for track, path, duration, epoch in batch:
                    if self._grade_stop.is_set():
                        break
                    try:
                        grade, stamp = playlist_grade(store, db, path, duration, rows)
                    except (OSError, ValueError):
                        continue
                    if grade is not None:
                        found.append((track, path, epoch, stamp, grade))
            finally:
                self.post(self._finish_grade_scan, found)

        threading.Thread(target=scan, name="PitchPlaylistGrades", daemon=True).start()

    def _finish_grade_scan(self, found):
        self._grade_running = False
        live = {id(t) for t in self.tracks}
        changed = False
        for track, path, epoch, stamp, grade in found:
            if id(track) not in live or track["grade_epoch"] != epoch:
                continue  # Actual playback or a newer PCH result takes precedence.
            try:
                if file_stamp(path) != stamp:
                    continue
            except OSError:
                continue
            if track["grade"] != grade:
                track["grade"] = grade
                changed = True
        if changed:
            self._grades_changed()
        self._maybe_start_grade_update()
        self._start_grade_scan()

    def _toggle_grade_update(self):
        if self._grade_update is not None:
            self._cancel_grade_update()
            return
        if not self.tracks:
            return
        if self._runtime_tasks.running == "install":
            self._set_status("请先等组件安装完成，再更新等级。")
            return
        originals = tuple(self.ordered_tracks())
        method = self._methods["precise_method"]
        batch = GradeBatch(pitch_store(), ((t["path"], t["dur"]) for t in originals),
                           {**self.params(), "method": method}, self.ival("chunk", 20),
                           minimum_ms=self._minimum_note_ms(),
                           save_stems=self.v["save_stems"].get(), log=lambda s: self.post(self._log, s))
        self._grade_update = batch, originals
        self.btn_grade_update.configure(text="停止更新", image=self.skin.icon("stop", ICE, 18), style="Library.Update.TButton")
        self.grade_feedback.pack(fill="x", pady=(0, px(4)), before=self._library_tree_frame)
        self._grade_feedback("等待当前任务完成…" if self.job or self._grade_running else "正在检查歌单…")
        self._maybe_start_grade_update()

    def _grade_feedback(self, text):
        self.grade_feedback.configure(text=text)

    def _maybe_start_grade_update(self):
        if self._grade_update is None or self._grade_update_started or self.job or self._grade_running or self._closed:
            return
        batch, originals = self._grade_update
        self._grade_update_started = True

        def progress(index, stage):
            self.post(self._grade_update_progress, batch, index, len(originals), stage)

        def found(index, entry, stamp, grade):
            self.post(self._grade_update_found, batch, originals[index], entry, stamp, grade)

        def run():
            try:
                self.post(self._finish_grade_update, batch, batch.run(progress, found))
            except Exception as exc:
                self.post(self._log, f"[更新等级] {exc}")
                self.post(self._finish_grade_update, batch, None, f"更新等级未完成 · {exc}")

        threading.Thread(target=run, name="PitchGradeUpdate", daemon=False).start()

    def _grade_update_progress(self, batch, index, total, stage):
        if self._grade_update and self._grade_update[0] is batch and not batch.stopping.is_set():
            self._grade_feedback(f"更新 {index + 1}/{total} · {stage}")

    def _grade_update_found(self, batch, track, entry, stamp, grade):
        if (not self._grade_update or self._grade_update[0] is not batch
                or not any(t is track for t in self.tracks)):
            return
        audio = track["path"]
        try:
            if file_stamp(audio) != stamp:
                return
        except OSError:
            return
        if audio == self.current_path and self.player.ok and self._source_stamp == stamp:
            old = self._pitch_record
            if (entry[2].mode == "precise" and (old is None or old.mode != "precise")
                    and not self._edit_mode.get() and not self._has_unsaved_edits()):
                self._apply_pitch_file(*entry, preserve_view=True)
                self._set_track_status(audio, "音高文件")
                return
            if old is not None and old.mode == "precise":
                return  # Keep the explicitly opened curve, if different from the library copy.
        if batch.minimum_ms != self._minimum_note_ms():
            self._grade_pending.append(track)  # Reuse the finished PCH under the new threshold.
            return
        self._set_track_grade(audio, grade)

    def _cancel_grade_update(self):
        if self._grade_update is None:
            return
        batch, _ = self._grade_update
        batch.cancel()
        if self._grade_update_started:
            self.btn_grade_update.state(["disabled"])
            self._grade_feedback("正在停止 · 已完成的保留")
        else:
            self._finish_grade_update(batch, None, "已取消等级更新")

    def _finish_grade_update(self, batch, result, error=""):
        if not self._grade_update or self._grade_update[0] is not batch:
            return
        self._grade_update, self._grade_update_started = None, False
        self.btn_grade_update.configure(text="更新等级", image=self.skin.icon("refresh", size=18), style="Library.TButton")
        self.btn_grade_update.state(["!disabled" if self.tracks else "disabled"])
        if result is None:
            text = compact = error
        else:
            prefix = "已停止" if result.cancelled else "更新完成"
            total = len(batch.tracks)
            finished = result.matched + result.measured + result.failed
            rated = finished - result.ungraded - result.failed
            compact = f"{prefix} · 有等级 {rated}/{total}"
            text = (f"{prefix} {finished}/{total} · 匹配 {result.matched} · 新测 {result.measured}"
                    f" · 无等级 {result.ungraded} · 失败 {result.failed}")
        if self.tracks:
            self._grade_feedback(compact)
        else:
            self.grade_feedback.pack_forget()
        self._set_status(text)
        self._log(f"[更新等级] {text}")
        self._start_grade_scan()
        self._update_suspect_harmony()

    def _set_track_grade(self, path, grade):
        for track in self.tracks:
            if track["path"] == path:
                track["grade_epoch"] = track.get("grade_epoch", 0) + 1
                if track.get("grade") != grade:
                    track["grade"] = grade
                    self._grades_changed()
                break

    def _grades_changed(self):
        self.rebuild_tree()
        if self.sort_col in GRADE_COLUMNS:
            self.save_last_playlist()

    def on_drag_start(self, event):
        self._drag_iid = self.tree.identify_row(event.y) or None
        self._drop_iid = None

    def on_drag_motion(self, event):
        if not self._drag_iid:
            return
        target = self.tree.identify_row(event.y)
        if target and target != self._drag_iid:
            if self._drop_iid and self._drop_iid != target:
                self.tree.item(self._drop_iid, tags=())
            self._drop_iid = target
            self.tree.item(target, tags=("working",))

    def on_drag_end(self, _event):
        if self._drag_iid and self._drop_iid and self._drag_iid != self._drop_iid:
            self.tracks = self.ordered_tracks()
            ids = [t["path"] for t in self.tracks]
            try:
                src, dst = ids.index(self._drag_iid), ids.index(self._drop_iid)
                item = self.tracks.pop(src)
                self.tracks.insert(dst, item)
                self.sort_col = None
                self.rebuild_tree()
                self.save_last_playlist()
                self._set_status("列表顺序已更新")
            except ValueError:
                pass
        if self._drop_iid:
            self.tree.item(self._drop_iid, tags=())
        self._drag_iid = self._drop_iid = None

    def on_tree_activate(self):
        sel = self.tree.selection()
        if sel:
            self.load_track(sel[0], autoplay=True)

    def remove_selected(self):
        sel = set(self.tree.selection())
        if not sel:
            return
        if self.current_path in sel and not self._allow_discard_edits():
            return
        self.tracks = [t for t in self.tracks if t["path"] not in sel]
        if not self.tracks:
            self._cancel_grade_update()
        if self._grade_update is None or not self.tracks:
            self.grade_feedback.pack_forget()
        if self.current_path in sel:
            self.stop_play()
            self.current_path = ""
            self._load_lyrics()
            self._reset_stems()
            self._discard_analysis()
            self._retire_stem_workspace()
            self.player.unload()
            self.pitch_canvas.set_song_duration(0.0)
            self.scale_pos.set_maximum(0.0)
            self.lbl_curve.configure(text="等待播放")
            self.update_time(0.0)
        self.rebuild_tree()
        self.save_last_playlist()

    def clear_list(self, save=True):
        if not self._allow_discard_edits():
            return False
        self.stop_play()
        self.tracks = []
        self._cancel_grade_update()
        self.grade_feedback.pack_forget()
        self._shuffle.clear()
        self.sort_col = None
        self.current_path = ""
        self._load_lyrics()
        self._reset_stems()
        self._discard_analysis()
        self._retire_stem_workspace()
        self.player.unload()
        self.pitch_canvas.set_song_duration(0.0)
        self.scale_pos.set_maximum(0.0)
        self.lbl_curve.configure(text="等待播放")
        self.update_time(0.0)
        self.rebuild_tree()
        if save:
            self.save_last_playlist()
        return True

    def cycle_loop(self):
        mode = self.v["loop_mode"]
        modes = CFG.LOOP_MODES
        mode.set(modes[(modes.index(mode.get()) + 1) % len(modes)])
        self._save_settings()

    def _toggle_shuffle(self):
        self.v["shuffle"].set(not self.v["shuffle"].get())
        self.on_shuffle_toggle()

    def _sync_shuffle_icon(self):
        active = self.v["shuffle"].get()
        self.shuffle_toggle.configure(style="Library.ShuffleOn.TButton" if active else "Library.TButton",
                                      image=self.skin.icon("shuffle", VIOLET if active else TEXT, 18))

    def on_shuffle_toggle(self):
        self._shuffle.clear()
        self._sync_shuffle_icon()
        self._save_settings()
        text = "随机播放 · 本轮不重复，列表不改序" if self.v["shuffle"].get() else "按列表顺序播放"
        self._set_status(text)

    def next_track(self, autoplay=True, *, finished=False):
        if finished and (self._edit_mode.get() or self._has_unsaved_edits()):
            self._set_status("播放完毕 · 保留当前音高编辑，不自动切歌。")
            return
        if not self.tracks:
            return
        loop = self.v["loop_mode"].get()
        if finished and loop == "单曲循环":
            self.load_track(self.current_path, autoplay=autoplay)
            return
        ids = self.track_order()
        repeat = loop == "列表循环"
        if self.v["shuffle"].get():
            path = self._shuffle.move(ids, self.current_path, repeat=repeat)
        else:
            i = ids.index(self.current_path) + 1 if self.current_path in ids else 0
            path = ids[i % len(ids)] if i < len(ids) or repeat else None
        if path:
            self.load_track(path, autoplay=autoplay)
        elif finished:
            self.rebuild_tree()
            self._set_status("播放列表已播完")

    def prev_track(self, autoplay=True):
        if not self.tracks:
            return
        ids = self.track_order()
        if self.v["shuffle"].get():
            path = self._shuffle.move(ids, self.current_path, delta=-1)
        else:
            i = ids.index(self.current_path) - 1 if self.current_path in ids else 0
            path = ids[i] if i >= 0 or self.v["loop_mode"].get() == "列表循环" else None
        if path:
            self.load_track(path, autoplay=autoplay)

    def load_track(self, path, autoplay=True, prepare=True, *, pitch=None):
        if not path or not os.path.isfile(path):
            return
        path = os.path.abspath(path)
        stamp = file_stamp(path)
        same = self.current_path == path and self.player.ok and self._source_stamp == stamp
        if (not same or pitch is not None) and not self._allow_discard_edits():
            return
        if same:
            # 列表只有一首时会回到同一曲目，不因重播取消尚未完成的分离。
            self.stop_play()
            self._load_lyrics(path)
            self.seek(0.0)
            if pitch is not None:
                self._discard_analysis()
                self._load_matching_pitch(loaded=pitch)
            elif not self._done_sig and self.job is None:
                self._load_matching_pitch()
            if prepare:
                self.start_analysis(auto=True)
            if autoplay:
                self.toggle_play()
            return
        self.stop_play()
        self.current_path = path
        self._source_stamp = stamp
        self._reset_stems()
        self._discard_analysis()
        self._retire_stem_workspace()
        self.lbl_curve.configure(text=os.path.splitext(os.path.basename(path))[0])
        self.update_time(0.0)
        if self.player.load(path):
            self.pitch_canvas.set_song_duration(self.player.duration)
            self.scale_pos.set_maximum(self.player.duration)
            for track in self.tracks:
                if track["path"] == path:
                    track["dur"] = self.player.duration
                    break
            self.update_time(0.0)
        else:
            self.pitch_canvas.set_song_duration(0.0)
            self._log(f"[播放] 无法载入 {os.path.basename(path)}：{self.player.load_error}")
            self.update_time(0.0)
        self._load_lyrics(path if self.player.ok else None)
        if self._settings_win is not None:
            self._settings_win.eq.refresh()
        self.rebuild_tree()
        self._set_status(f"已选：{os.path.basename(path)}" if self.player.ok else self.player.load_error)
        if not self.player.ok or not self._load_matching_pitch(loaded=pitch):
            self._set_track_grade(path, None)
        if prepare and self.player.ok:
            self.start_analysis(auto=True)
        if autoplay and self.player.ok:
            self.toggle_play()

    # -- 单文件音高 --------------------------------------------------------
    def open_pitch_file(self, path, *, autoplay=True):
        try:
            loaded = read_stamped_pitch(path)
            audio = matching_audio(loaded[0], loaded[2])
        except (OSError, ValueError) as exc:
            self._log(f"[音高文件] {Path(path).name}：{exc}")
            self._set_status(f"打不开音高文件：{exc}")
            return
        if audio is not None:
            self.add_paths([audio], autoplay=False)
            self.load_track(audio, autoplay=autoplay, prepare=False, pitch=loaded)
            return
        if not self._allow_discard_edits():
            return
        self.stop_play()
        self.current_path, self._source_stamp = "", None
        self.player.unload()
        self._reset_stems()
        self._discard_analysis()
        self._retire_stem_workspace()
        self._load_lyrics()
        self.lbl_curve.configure(text=loaded[0].stem)
        self.lbl_track_meta.configure(text="PCH · 无原音频")
        self._apply_pitch_file(*loaded)
        self.scale_pos.set_maximum(loaded[2].duration)
        self.seek(0.0)
        self.rebuild_tree()
        self._set_status("已打开 PCH 曲线 · 同目录无匹配原音频，不能播放声音")

    def _load_matching_pitch(self, *, loaded=None, candidate=None):
        audio = Path(self.current_path)
        store = pitch_store()
        from_store = False
        if loaded is None and candidate is None:
            try:
                loaded = store.find(audio, self.player.duration)
                from_store = loaded is not None
            except (OSError, ValueError) as exc:
                self._log(f"[音高库] 读取索引失败：{exc}")
        try:
            path, stamp, record = loaded if loaded is not None else read_stamped_pitch(candidate or audio.with_suffix(PCH_EXT))
            if not from_store and (duration_ms(record.duration) != duration_ms(self.player.duration)
                                   or record.sha256 != file_id(audio, refresh=True)):
                raise ValueError("同名音高文件不匹配这首歌，未载入。")
            if file_stamp(audio) != self._source_stamp:
                raise OSError("原音频已更改，请重新选择曲目。")
        except FileNotFoundError:
            return False
        except (ValueError, OSError) as exc:
            self._log(f"[音高文件] {exc}")
            self._set_status(str(exc))
            return False
        self._apply_pitch_file(path, stamp, record)
        self._set_track_status(self.current_path, "音高文件")
        label = "已读取音高缓存" if from_store else "已载入音高文件"
        self._set_status(f"{label} · {path.name} · 无需测音")
        self._log(f"[音高文件] 读取 {path.name}，跳过测音。")
        if not from_store:
            try:
                store.save(record, audio_name=audio.name, overwrite=False)
            except (OSError, ValueError) as exc:
                self._log(f"[音高库] 未收录 {path.name}：{exc}")
        return True

    def _minimum_note_ms(self):
        return CFG.NOTE_LENGTHS.get(self.v["note_length"].get(), CFG.DEFAULT_NOTE_MS)

    # -- 手工编辑 ---------------------------------------------------------
    def _build_edit_bar(self):
        self._edit_buttons = {}
        self._edit_widths = None
        self._curve_toolbar.bind("<Configure>", self._layout_edit_bar)
        self._edit_help = FieldHelp(self.root, self.skin)
        self._edit_help.attach(self.edit_toggle, "edit-mode", "编辑模式查看未筛选的两条曲线，暂停自动跟随。"
                               "用「导出音高文件」保存手工修改，不会写入原文件或套用显示平滑及门限。", keyboard=True)
        tools = (
            ("pan", "移动", "pan", TEXT, "拖动画布移动视野；滚轮放大时间轴，Shift+滚轮放大音高轴。"),
            ("erase_lead", "蓝橡皮", "eraser", CYAN, "拖出选框，擦掉框内所有主旋律点；和声不变。"),
            ("erase_harmony", "红橡皮", "eraser", RED, "拖出选框，擦掉框内所有和声点；主旋律不变。"),
            ("pencil_lead", "蓝铅笔", "pencil", CYAN, "自由画主旋律，不吸附半音；同一时刻覆盖蓝轨原音高。"),
            ("pencil_harmony", "红铅笔", "pencil", RED, "自由画和声，不吸附半音；同一时刻覆盖红轨原音高。"),
            ("swap", "反转选框", "swap-box", ICE, "框内蓝红两轨交换。若另一轨同一时刻有音高但在框外，保留原样；请把两条线都框进去。"),
        )
        for tool, text, icon, color, hint in tools:
            button = ttk.Button(self.edit_bar, text=text, image=self.skin.icon(icon, color, 14), compound="left",
                                style="Edit.TButton", command=lambda k=tool: self._select_edit_tool(k))
            button.pack(side="left", padx=(0, px(2)))
            self._edit_help.attach(button, tool, f"{text}：{hint}", keyboard=True)
            self._edit_buttons[tool] = button
        for key, text, shortcut in (("undo", "撤销", "Ctrl+Z"), ("redo", "重做", "Ctrl+Y")):
            button = ttk.Button(self.edit_bar, text=text, image=self.skin.icon(key, size=14), compound="left",
                                style="Edit.TButton", command=lambda k=key: self._edit_history(k == "redo"))
            button.pack(side="left", padx=(0, px(2)))
            self._edit_help.attach(button, key, f"{text}（{shortcut}）；保留最近 20 步。", keyboard=True)
            self._edit_buttons[key] = button

    def _layout_edit_bar(self, _event=None):
        width = self._curve_toolbar.winfo_width()
        if not self.edit_bar.winfo_manager():
            show_view = show_legend = True
        elif width <= 1:
            return
        else:
            buttons = self._edit_buttons.values()
            if self._edit_widths is None:
                # Measure using Tk metrics at this DPI; the selected button has the same geometry.
                self._edit_widths = {}
                for form in ("left", "image"):
                    for button in buttons:
                        button.configure(compound=form)
                    self._edit_widths[form] = sum(b.winfo_reqwidth() + px(2) for b in buttons)
            base = self.edit_toggle.winfo_reqwidth() + px(13)
            view, legend = self._view_tools.winfo_reqwidth(), self.curve_legend.winfo_reqwidth()
            show_view = width >= base + view + self._edit_widths["image"]
            available = width - base - (view if show_view else 0)
            form = "left" if available >= self._edit_widths["left"] else "image"
            show_legend = available >= self._edit_widths[form] + legend
            for button in buttons:
                if str(button.cget("compound")) != form:
                    button.configure(compound=form)
        if show_view and not self._view_tools.winfo_manager():
            self._view_tools.pack(side="left", before=self.edit_toggle)
        elif not show_view and self._view_tools.winfo_manager():
            self._view_tools.pack_forget()
        if show_legend and not self.curve_legend.winfo_manager():
            self.curve_legend.pack(side="right")
        elif not show_legend and self.curve_legend.winfo_manager():
            self.curve_legend.pack_forget()

    def _sync_edit_ui(self):
        record, edits = self._pitch_record, self._pitch_edits
        active = record is not None and edits is not None and self._edit_mode.get()
        both = record is not None and record.harmony is not None
        self.edit_toggle.state(["!disabled" if record is not None else "disabled"])
        if active and not self.edit_bar.winfo_manager():
            self.edit_bar.pack(side="left", padx=(px(5), 0), after=self.edit_toggle)
        elif not active and self.edit_bar.winfo_manager():
            self.edit_bar.pack_forget()
        for key, button in self._edit_buttons.items():
            if key == "undo":
                enabled = active and bool(edits.undo_stack)
            elif key == "redo":
                enabled = active and bool(edits.redo_stack)
            else:
                enabled = active and (both or key not in ("erase_harmony", "pencil_harmony", "swap"))
            button.state(["!disabled" if enabled else "disabled"])
            button.configure(style="Edit.Selected.TButton" if active and key == self._edit_tool else "Edit.TButton")
        self._layout_edit_bar()
        self.check_lead.state(["disabled" if active else "!disabled"])
        self.check_harmony.state(["disabled" if active else "!disabled"])
        self.pitch_canvas.set_editing(self._edit_tool if active else None, edits.tracks if active else None)

    def _toggle_editor(self):
        if self._edit_mode.get() and self._pitch_record is not None:
            if self._pitch_edits is None:
                self._pitch_edits = PitchEdits(self._pitch_record)
            if self.player.playing:
                self.toggle_play()
            self._set_status("编辑模式 · 查看未筛选曲线 · 选工具后在画布拖动，完成后导出 PCH。")
        else:
            self._edit_mode.set(False)
            self._set_status("已退出编辑模式 · 手工修改仍保留，导出音高文件后才会写入。"
                             if self._has_unsaved_edits() else "已退出编辑模式。")
        self._sync_edit_ui()

    def _select_edit_tool(self, tool):
        self._edit_tool = tool
        self._sync_edit_ui()

    def _apply_edit(self, tool, points):
        if not self._edit_mode.get() or self._pitch_edits is None or not points:
            return
        edits = self._pitch_edits
        blocked = 0
        if tool == "swap":
            if len(points) < 2:
                self._set_status("请拖动绘制反转选框。")
                return
            changed, blocked = edits.swap(points[0], points[-1])
        elif tool.startswith("pencil_"):
            changed = edits.pencil(int(tool.endswith("harmony")), points)
        elif tool.startswith("erase_"):
            changed = len(points) >= 2 and edits.erase(int(tool.endswith("harmony")), points[0], points[-1])
        else:
            return
        if changed:
            self._set_pitch_record(self._pitch_record)
        text = "已编辑 · 导出音高文件以保存。" if changed else "未改动音高。"
        if blocked:
            text += f" 有 {blocked} 帧与框外音高冲突而保留；可把两条线都框进去。"
        self._set_status(text)

    def _edit_history(self, redo=False):
        if not self._edit_mode.get() or self._pitch_edits is None:
            return
        self.pitch_canvas.cancel_edit_gesture()
        changed = (self._pitch_edits.redo if redo else self._pitch_edits.undo)()
        if changed:
            self._set_pitch_record(self._pitch_record)
            self._set_status("已重做。" if redo else "已撤销。")

    def _has_unsaved_edits(self):
        return self._pitch_edits is not None and self._pitch_edits.dirty

    def _allow_discard_edits(self):
        return not self._has_unsaved_edits() or messagebox.askyesno(
            "尚未导出的音高编辑", "当前音高修改还没有导出。要放弃修改并继续吗？\n"
            "选「否」可返回并点「导出音高文件」保存。", default=messagebox.NO, parent=self.root)

    def _set_pitch_record(self, record, *, apply_plot=True):
        if record is not self._pitch_record:
            self._clear_suspect_harmony()
            self._pitch_edits = None
            self._edit_mode.set(False)
            self._edit_tool = "pan"
        self._pitch_record = record
        self._sync_edit_ui()
        self._prepared_tracks = self._record_grade = None
        precise = record is not None and record.mode == "precise"
        minimum_ms = self._minimum_note_ms() if precise else None
        if record is not None:
            lead_raw = working_tracks(record, self._pitch_edits)[0]
            harmony = self._filtered_harmony()
        if precise:
            authored = manual_mask(self._pitch_edits, 0)
            lead = prepare_track(lead_for_rating(record, lead_raw, authored=authored), minimum_ms, authored=authored)
            other = self._prepare_harmony(harmony, minimum_ms)
            self._prepared_tracks = (lead, other)
            if self._pitch_edits is not None and self._pitch_edits.revision:
                self._record_grade = rate_melody(lead)
            else:
                self._record_grade = GradeStore(pitch_store().directory, minimum_ms).for_record(record, prepared=lead)
        if apply_plot and record is not None:
            self.pitch_canvas.midi = lead_raw
            self.pitch_canvas.harmony = np.zeros(0) if harmony is None else harmony
            self.pitch_canvas.set_note_tracks(minimum_ms, self._prepared_tracks,
                                              authored=tuple(manual_mask(self._pitch_edits, i) for i in (0, 1)))
            if self._suspect_mask is not None and self.v["hide_suspect_harmony"].get():
                self._describe_suspect_result()
        available = record is not None and bool(self.current_path) and self.player.ok
        if available and not (self._pitch_edits is not None and self._pitch_edits.revision):
            self._set_track_grade(self.current_path, self._record_grade)
        self.btn_export_pitch.state(["!disabled" if record is not None else "disabled"])
        self._sync_harmony_ui()
        self._refresh_song_overview()

    def _refresh_song_overview(self):
        summary = summarize(*self._prepared_tracks, grade=self._record_grade) if self._prepared_tracks is not None else None
        self.pitch_canvas.set_song_overview(summary)
        self.pitch_distribution.set_overview(summary)
        self._place_song_distribution()

    def _place_song_distribution(self, _event=None):
        chart = self.pitch_distribution
        reserved = max(self.stem_bar.winfo_reqwidth(), self._voice_actions.winfo_reqwidth())
        layout = "hidden" if chart.summary is None else (
            "inline" if self._voice_bar.winfo_width() >= reserved + px(232) else "below")
        if layout == self._overview_layout:
            return
        self._overview_layout = layout
        self.stem_bar.grid_configure(columnspan=1 if layout == "inline" else 2)
        chart.grid_forget()
        if layout == "inline":
            chart.grid(row=0, column=1, rowspan=2, sticky="nsew", padx=(px(10), 0))
        elif layout == "below":
            chart.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(px(5), 0))

    def _apply_pitch_file(self, path, stamp, record, *, preserve_view=False):
        self._pitch_file = (path, stamp)
        self._raw_harmony = record.halo if record.levels is not None else None
        self._set_pitch_record(record, apply_plot=False)
        self._done_sig = "pch:" + record.sha256
        pos = self.player.position() if self.player.ok else 0.0
        lead = working_tracks(record, self._pitch_edits)[0]
        harmony = self._filtered_harmony()
        duration = self.player.duration if self.player.ok else record.duration
        canvas = self.pitch_canvas
        view = (canvas.x0, canvas.x1, canvas.y0, canvas.y1) if canvas._user_y_view else (canvas.x0, canvas.x1)
        canvas.set_data(np.arange(record.frames) * PCH_STEP, lead, duration,
                        reveal_from=pos if self.player.ok and self.v["reveal"].get() else None, harmony=harmony,
                        minimum_ms=self._minimum_note_ms() if self._prepared_tracks is not None else None,
                        prepared=self._prepared_tracks)
        if preserve_view:
            canvas.set_view(*view)
        canvas.set_playhead(pos)
        self._update_suspect_harmony()

    def choose_export_pitch(self):
        record = self._pitch_record
        if record is None:
            return
        if self._pending_pitch_export is not None:
            self._set_status("已经选好文件名，疑似和声筛选完成后会自动保存。")
            return
        source = self.current_path
        audio = Path(source) if source and self.player.ok else None
        check = self._needs_suspect_check(record)
        if check and self._suspect_mask is None:
            self._update_suspect_harmony()
            if self._suspect_problem:
                self._set_status(f"未导出 · {self._suspect_problem}")
                return
        name = Path(record.audio_name if audio is None else audio.name)
        store = pitch_store()
        folder = self._pitch_file[0].parent if self._pitch_file is not None else (
            store.directory if store.directory.is_dir() else audio.parent if audio is not None else CFG.DATA_ROOT)
        path = filedialog.asksaveasfilename(parent=self.root, title="导出音高文件", initialdir=str(folder),
                                            initialfile=name.stem + "_导出.pch", defaultextension=PCH_EXT, filetypes=PCH_FILTER)
        if not path:
            return
        target = Path(path)
        if target.suffix.lower() != PCH_EXT:
            self._set_status("请选择 .pch 文件名，未改写其他文件。")
            return
        try:
            if self._pitch_record is not record or source != self.current_path:
                raise OSError("当前曲目已切换，请重新导出。")
            if check and self._suspect_problem:
                raise OSError(self._suspect_problem)
            expected = file_stamp(target) if target.exists() else None
            if expected is not None:
                old = read_stamped_pitch(target)[2]
                if old.sha256 != record.sha256:
                    raise OSError("这个名字已用于另一首歌，请换一个文件名或目录。")
        except (OSError, ValueError) as exc:
            self._set_status(f"导出音高文件失败：{exc}")
            self._log(f"[音高文件] {exc}")
            return
        mask = self._suspect_mask if check else None
        defer = check and mask is None
        edits = self._pitch_edits
        draft = edits.snapshot() if defer and edits is not None else edits
        stamp = self._source_stamp

        def save(reject):
            try:
                if self._pitch_record is not record or self.current_path != source:
                    raise OSError("当前曲目已切换，未导出。")
                if audio is not None and (file_stamp(audio) != stamp or record.sha256 != file_id(audio)):
                    raise OSError("原音频已更改，请重新载入后再导出。")
                out = export_record(record, draft, suspect=reject)
                write_pitch(target, out, audio_name=name.name, expected=expected)
                if self._pitch_file is not None and target.resolve() == self._pitch_file[0].resolve():
                    self._pitch_file = (target.absolute(), file_stamp(target))
            except (OSError, ValueError) as exc:
                self._set_status(f"导出音高文件失败：{exc}")
                self._log(f"[音高文件] {exc}")
            else:
                if edits is not None:
                    edits.saved_revision = draft.revision
                self._set_status(f"已导出音高文件 · {target.name}")
                self._log(f"[音高文件] 已保存：{target}")

        if defer:
            self._pending_pitch_export = save
            self._set_status("已选好文件名 · 正在去除疑似和声，完成后自动保存。")
        else:
            save(mask)

    # -- 分析 -------------------------------------------------------------
    def params(self) -> dict:
        mode = self.v["pitch_mode"].get()
        return {"pitch_mode": mode, **{key: self.v[key].get() for key in CFG.MODEL_FIELDS},
                "method": self.v["method"].get().strip(),
                "fmin": note_to_hz(self.v["low"].get()),
                "fmax": note_to_hz(self.v["high"].get()),
                "start": self.fval("start", 0.0), "end": self.fval("end", 0.0),
                "smooth": self.ival("smooth", 5),
                "octave": bool(self.v["octave"].get())}

    def fval(self, key, default=0.0):
        try:
            return float(self.v[key].get())
        except (TypeError, ValueError, tk.TclError):
            return default

    def ival(self, key, default=0):
        try:
            return int(float(self.v[key].get()))
        except (TypeError, ValueError, OverflowError, tk.TclError):
            return default

    def _discard_analysis(self, *, keep_pitch_file=False):
        if self._auto_timer is not None:
            self.root.after_cancel(self._auto_timer)
            self._auto_timer = None
        self._pending_job = None
        self._done_sig = ""
        self._raw_harmony = None
        if not keep_pitch_file:
            self._pitch_file = None
        self._set_pitch_record(None)
        if self.job:
            self.job.stop()
        self.pitch_canvas.clear()

    def on_param_change(self):
        if not self.current_path:
            return
        if self._pitch_file is not None or self._has_unsaved_edits():
            self._set_status("正在使用 .pch · 点「重新测音」应用新的测音参数")
            return
        self._discard_analysis()
        mode = CFG.PITCH_MODES[self.v["pitch_mode"].get()]
        if self.v["auto"].get():
            self._set_status(f"{mode} · 等待准备…")
            self._auto_timer = self.root.after(900, self.try_auto)
        else:
            self._set_status(f"{mode} · 可在设置中点「立即测音」")

    def try_auto(self):
        self._auto_timer = None
        self.start_analysis(auto=True)

    def _new_job(self, *, mode_override=None, **flags):
        params = self.params()
        if mode_override is not None:
            params["pitch_mode"] = mode_override
        return AnalysisJob(self.current_path, params, log=lambda s: self.post(self._log, s),
                           chunk_sec=self.ival("chunk", 20), workspace=self._stem_workspace, **flags)

    def remeasure(self):
        self.start_analysis(force=True)

    def start_analysis(self, auto=False, *, force=False, stems_only=False):
        if auto and not self.v["auto"].get():
            return
        if not stems_only and self._has_unsaved_edits():
            if not auto:
                self._set_status("请先导出当前编辑，或撤销修改，再重新测音。")
            return
        if self._grade_update is not None:
            if stems_only:
                self._stem_request = None
            if not auto:
                self._set_status("正在更新播放列表等级 · 完成后或点停止，再单独测音或分轨。")
            return
        if not stems_only and not force and self._pitch_file is not None:
            if not auto:
                self._set_status("已载入 .pch，无需测音 · 如需更新请点「重新测音」")
            return
        if not self.current_path or not self.player.ok or not os.path.isfile(self.current_path):
            if not auto:
                self._set_status("请先打开原音频。PCH 文件只包含曲线，不能独立重测。")
            return
        try:
            job = self._new_job(force=force, stems_only=stems_only)
            if job.source_identity_stamp != self._source_stamp:
                raise OSError("原音频已更改，请重新选择曲目。")
        except (OSError, ValueError) as exc:
            self._set_status(f"无法准备音频：{exc}")
            return
        if not stems_only and auto and job.sig == self._done_sig:
            return
        if force and not stems_only:
            job.update_sidecar = self._pitch_file
        active = self.job
        if stems_only:
            # 快速模式只在请求试听/导出时分轨，不改变原曲测音的结果。
            for task in (active, self._pending_job):
                if (task and not task.stopped and task.path == job.path and task.recipe_sig == job.recipe_sig
                        and (task.stems_only or task.mode != "quick")):
                    return
            self._set_status("正在准备伴奏和人声…" if job.recipe == "mdx" else "正在准备主唱和和声音轨…")
            if active is not None:
                if self._pending_job is None:
                    self._pending_job = job
            else:
                self._launch_analysis(job)
            return
        if active and not active.stopped and active.path == job.path:
            if active.stems_only and active.recipe_sig == job.recipe_sig:
                if self._pending_job is None or force or not self._pending_job.force:
                    self._pending_job = job
                return
            if not force and not active.stems_only and active.sig == job.sig:
                return
        self._discard_analysis(keep_pitch_file=job.update_sidecar is not None)
        self._set_status(f"{CFG.PITCH_MODES[job.mode]} · 正在准备…")
        if self.job is not None:
            self._pending_job = job  # 上一任务停在块/阶段边界；只保留最新请求
        else:
            self._launch_analysis(job)

    def _launch_analysis(self, job):
        if not job.stems_only and self._has_unsaved_edits():
            self._set_status("已保留刚才的编辑；如需重测，请先导出。")
            return
        if not job.stems_only and job.update_sidecar is not None and self._pitch_record is not None:
            self._discard_analysis(keep_pitch_file=True)
        self.job = job
        label = "分轨" if job.stems_only else CFG.PITCH_MODES[job.mode]
        task = "重新测音（跳过音高缓存）" if job.force else "准备"
        self._log(f"[{label}] {task}：{os.path.basename(job.path)}")
        if not job.stems_only:
            self._set_track_status(job.path, "准备中")

        def chunk(idx, start, midi, harmony, total, last):
            self.post(self.on_chunk_ui, job, idx, start, midi, harmony, total, last)

        def done(ok, err):
            self.post(self.on_analysis_done, job, ok, err)

        job.start(chunk, done)

    def on_chunk_ui(self, job, idx, start, midi, harmony, total, last):
        if self.job is not job or job.stopped or self.current_path != job.path:
            return
        c = self.pitch_canvas
        if c.times.size != total:
            duration = self.player.duration if self.player.ok else total * f0_engine.FRAME_SEC
            pos = self.player.position()
            c.init_data(total, duration, frame_sec=f0_engine.FRAME_SEC,
                        reveal_from=pos if self.v["reveal"].get() else None, has_harmony=harmony is not None,
                        minimum_ms=self._minimum_note_ms() if job.mode == "precise" else None)
            if harmony is not None and len(harmony) == 3:
                self._raw_harmony = (np.full(total, np.nan), np.full(total, -120.0), np.full(total, -120.0))
            c.set_playhead(pos)
            c.set_follow(self.v["follow"].get())
        if harmony is None:
            c.append_chunk(start, midi)
        elif len(harmony) == 1:
            c.append_chunk(start, midi, harmony[0])
        else:
            stop = start + len(midi)
            for buffer, values in zip(self._raw_harmony, harmony):
                buffer[start:stop] = values
            visible = self._filtered_harmony()
            c.harmony[:] = visible
            c.append_chunk(start, midi, visible[start:stop])
        if not last:
            self._set_status(f"{CFG.PITCH_MODES[job.mode]} · 已准备 {idx + 1}/{job.total_blocks} 块")

    def on_analysis_done(self, job, ok, err):
        if self.job is not job:
            return
        self.job = None
        suspect_split = job is self._suspect_split
        if suspect_split:
            self._suspect_split = None
        if not job.stopped and self.current_path == job.path:
            label = "分轨" if job.stems_only else CFG.PITCH_MODES[job.mode]
            if not job.stems_only:
                self._set_track_status(job.path, "已就绪" if ok else "失败")
            if ok:
                if not job.stems_only:
                    self._done_sig = job.sig
                    self._pitch_file = job.cache_file
                    self._set_pitch_record(job.result)
                    label = CFG.PITCH_MODES[job.result.mode]
                    if job.hits == job.total_blocks:
                        text = "已读取音高缓存"
                    elif job.cache_file is not None:
                        text = f"{'已更新' if job.force else '已保存'}音高文件 · {job.cache_file[0].name}"
                    else:
                        text = "曲线已就绪"
                    if job.update_sidecar is not None and not pitch_store().contains(job.update_sidecar[0]):
                        text = self._replace_pitch_file(job)
                    if job.cache_error is not None:
                        text += " · 音高库写入失败，可手动导出"
                    self._set_status(f"{label} · {text}")
                    self._log(f"[{label}] {text}")
                else:
                    self._set_status("音轨已就绪")
                    self._log("[分轨] 音轨已就绪")
                if job.stems and job.recipe == "precise":
                    self._suspect_problem = ""
                if job.stems and job.recipe_sig == self._new_job(stems_only=True).recipe_sig:
                    self._stem_paths = job.stems
                    self._stem_recipe = job.recipe_sig
                    self._finish_stem_request()
                    if self.v["save_stems"].get():
                        self._save_stem_set(Path(job.path).parent, automatic=True)
                if suspect_split and not job.stems and self._needs_suspect_check(self._pitch_record):
                    self._suspect_failed("未取得精细分轨，请检查分离模型与运行环境。")
            else:
                if job.stems_only or job.mode != "quick":
                    self._stem_request = None
                self._log(f"[{label}] {err}")
                if job.update_sidecar is not None:
                    self._pitch_file = None
                    if self._load_matching_pitch(candidate=job.update_sidecar[0]):
                        err += " · 已保留原 PCH 曲线"
                self._set_status(f"{label}失败：{err}")
                if suspect_split and self._needs_suspect_check(self._pitch_record):
                    self._suspect_failed(f"无法去除疑似和声：{err}")
        pending, self._pending_job = self._pending_job, None
        if pending and pending.path == self.current_path:
            self._launch_analysis(pending)
        elif ok and not job.stopped and not job.stems_only and self._stem_request and not self._stem_paths:
            self.start_analysis(stems_only=True)
        self._update_suspect_harmony()
        self._maybe_start_grade_update()

    def _replace_pitch_file(self, job):
        path, stamp = job.update_sidecar
        try:
            if file_stamp(job.path) != self._source_stamp:
                raise OSError("原音频已更改，未更新音高文件。")
            write_pitch(path, job.result, audio_name=Path(job.path).name, expected=stamp)
            self._pitch_file = (path, file_stamp(path))
        except (OSError, ValueError) as exc:
            self._log(f"[音高文件] 保留原文件；{exc}")
            return "曲线已重测 · 未能更新 .pch，可手动导出"
        return f"已更新音高文件 · {path.name}"

    def _set_track_status(self, path, status):
        for t in self.tracks:
            if t["path"] == path:
                t["status"] = status
                break

    def _filtered_harmony(self):
        gate = self.v["harmony_gate"].get()
        if self._pitch_record is not None:
            harmony = harmony_at_level(self._pitch_record, self._pitch_edits, gate)
            reject = self._suspect_mask if self._needs_suspect_check(self._pitch_record) else None
            return harmony_without_suspects(harmony, reject, self._pitch_edits)
        return filter_harmony(*self._raw_harmony, gate)

    def _prepare_harmony(self, harmony, minimum_ms):
        return prepare_track(harmony if harmony is not None else (), minimum_ms, guard_low=False,
                             authored=manual_mask(self._pitch_edits, 1))

    def _refresh_harmony_view(self):
        if self._prepared_tracks is None:
            return
        harmony = self._filtered_harmony()
        minimum_ms = self._minimum_note_ms()
        # Apply the same pre-trend exclusions to the red curve and the time
        # distribution. Reuse the prepared lead and its existing rating.
        self._prepared_tracks = self._prepared_tracks[0], self._prepare_harmony(harmony, minimum_ms)
        self.pitch_canvas.harmony = np.zeros(0) if harmony is None else harmony
        self.pitch_canvas.set_note_tracks(minimum_ms, self._prepared_tracks)
        self._refresh_song_overview()

    def on_harmony_gate(self, _event=None):
        self._save_settings()
        if self._prepared_tracks is not None:
            self._refresh_harmony_view()
        elif self._raw_harmony is not None:
            self.pitch_canvas.harmony = self._filtered_harmony()
            self.pitch_canvas.set_note_tracks(self._minimum_note_ms())

    def _needs_suspect_check(self, record):
        return (self.v["hide_suspect_harmony"].get() and record is not None
                and record.harmony is not None and not record.suspects_filtered)

    def _stop_suspect_job(self):
        if self._suspect_job is not None:
            self._suspect_job.set()
            self._suspect_job = None

    def _clear_suspect_harmony(self):
        self._stop_suspect_job()
        self._stop_suspect_split()
        self._suspect_mask = None
        self._suspect_problem = ""
        self._pending_pitch_export = None
        self.suspect_status.set("")

    def _stop_suspect_split(self):
        if self._suspect_split is not None and self._stem_request is None:
            self._suspect_split.stop()

    def _suspect_failed(self, text):
        self._suspect_problem = text
        self.suspect_status.set(text)
        if self._pending_pitch_export is not None:
            self._pending_pitch_export = None
            self._set_status(f"未导出 · {text}")

    def on_hide_suspect_harmony(self):
        self._save_settings()
        self._suspect_problem = ""
        if self._suspect_mask is not None:
            self._refresh_harmony_view()
        self._update_suspect_harmony()

    def _update_suspect_harmony(self):
        if not self.v["hide_suspect_harmony"].get():
            self._stop_suspect_job()
            self._stop_suspect_split()
            self.suspect_status.set("")
            if self._pending_pitch_export is not None:
                self._pending_pitch_export = None
                self._set_status("已取消去除疑似和声，未保存等待中的导出。")
            return
        record = self._pitch_record
        if record is None or record.harmony is None:
            self.suspect_status.set("等待精细测音曲线。")
            return
        if record.suspects_filtered:
            self.suspect_status.set("此 PCH 已保存去除疑似和声的结果。")
            return
        if self._suspect_mask is not None:
            self._describe_suspect_result()
            return
        if self._suspect_job is not None:
            return
        if self._suspect_problem:
            self.suspect_status.set(self._suspect_problem)
            return
        if not np.isfinite(record.harmony).any():
            self._accept_suspect_mask(np.zeros(record.frames, dtype=bool))
            return
        if (self.job is not None and not self.job.stopped and self.job.path == self.current_path
                and self.job.recipe == "precise"):
            self.suspect_status.set("正在准备精细分轨，之后自动去除疑似和声。")
            return
        recipe = self._new_job(mode_override="precise", stems_only=True)
        paths = self._stem_paths if self._stem_recipe == recipe.recipe_sig else {}
        workspace = self._stem_workspace
        # Also try the verified bundle when opening a PCH without its source audio.
        duration = self.player.duration if self.player.ok and self.current_path else record.duration
        bundle = StemBundle(record.sha256, recipe.recipe_sig, "precise",
                            max(1, round(duration * SEP_SR)), workspace)
        token = self._suspect_job = threading.Event()
        self.suspect_status.set("正在比对和声、伴奏和主唱…")
        workspace.acquire()

        def worker():
            try:
                files = paths if all(role in paths and paths[role].is_file() for role in SUSPECT_ROLES) else bundle.paths()
                mask = suspect_frames(files, record.harmony, token.is_set) if files else None
                self.post(self._finish_suspect_harmony, token, recipe, mask, "")
            except (OSError, RuntimeError, ValueError) as exc:
                self.post(self._finish_suspect_harmony, token, recipe, None, str(exc))
            finally:
                workspace.release()

        threading.Thread(target=worker, name="pitch-harmony-review", daemon=False).start()

    def _finish_suspect_harmony(self, token, recipe, mask, error):
        if token is not self._suspect_job:
            return
        self._suspect_job = None
        if error:
            self._log(f"[疑似和声] {error}")
            self._suspect_failed(f"无法比对分轨：{error}")
        elif mask is not None:
            self._accept_suspect_mask(mask)
        elif not self.current_path or not self.player.ok:
            self._suspect_failed("缺少原音频和可用分轨。请打开原音频，或取消「去除疑似和声」。")
        elif recipe.path != self.current_path or recipe.source_identity_stamp != self._source_stamp:
            self._suspect_failed("原音频已更改，请重新载入再去除疑似和声。")
        elif self.job is not None or self._pending_job is not None or self._grade_update is not None:
            self.suspect_status.set("等待当前任务结束，随后自动准备分轨。")
        else:
            self._suspect_split = recipe
            self.suspect_status.set("正在自动准备精细分轨，不会重测音高。")
            self._launch_analysis(recipe)

    def _accept_suspect_mask(self, mask):
        self._suspect_mask = mask
        if mask.any():
            self._refresh_harmony_view()
        self._describe_suspect_result()
        save, self._pending_pitch_export = self._pending_pitch_export, None
        if save is not None:
            save(mask)

    def _describe_suspect_result(self):
        has_suspect = applicable_suspects(self._suspect_mask, self._pitch_edits).any()
        self.suspect_status.set("已去除疑似串音 · 红线、和声分布和导出同步。" if has_suspect
                                else "未发现足够明确的串音，保留和声。")

    def on_note_length(self, _event=None):
        self._save_settings()
        for track in self.tracks:
            track["grade_epoch"] += 1
            track["grade"] = None
        record = self._pitch_record
        if record is not None and record.mode == "precise":
            self._set_pitch_record(record)
        elif record is None and self.job is not None and self.job.mode == "precise" and not self.job.stems_only:
            self.pitch_canvas.set_note_tracks(self._minimum_note_ms())
        self.rebuild_tree()
        self._grade_pending = [t for t in self.tracks if t["path"] != self.current_path or t["grade"] is None]
        self._start_grade_scan()  # Reads and re-scores PCHs only; never starts an analysis job.
        self._set_status(f"最短音符时长：{self.v['note_length'].get()} · 用已有曲线更新显示和等级")

    def on_track_visibility(self):
        self._sync_harmony_ui()
        self._save_settings()

    def on_display_style(self, _event=None):
        self.pitch_canvas.set_display_style(self.v["curve_style"].get())
        self._save_settings()

    def on_plot_theme(self, _event=None):
        theme = self.v["plot_theme"].get()
        self.pitch_canvas.set_theme(theme)
        self.pitch_distribution.set_theme(theme)
        self._save_settings()

    # -- 分轨试听 / 导出 ---------------------------------------------------
    def _sync_stem_buttons(self):
        mode = self.v["pitch_mode"].get()
        precise = mode == "precise"
        for role, button in self.stem_buttons.items():
            button.pack_forget()
            label = "全部人声" if precise and role == "vocals" else STEM_LABELS[role]
            button.configure(text=label, style="Accent.TButton" if role == self._stem_role else "Ghost.TButton")
        for role, button in self.stem_buttons.items():
            if precise or role not in ("lead", "harmony"):
                button.pack(side="left", padx=(0, px(4)))
        if self.pitch_distribution.summary is not None:
            self._voice_bar.after_idle(self._place_song_distribution)
        role = "全部人声" if precise and self._stem_role == "vocals" else STEM_LABELS[self._stem_role]
        self.lbl_track_meta.configure(text=f"{CFG.PITCH_MODES[mode]} · {role}" if self.current_path else "空格键播放 / 暂停")
        if self._settings_win is not None:
            self._settings_win.eq.refresh()

    def _reset_stems(self, to_original=False):
        restore_harmony = to_original and self._suspect_mask is not None and self._needs_suspect_check(self._pitch_record)
        self._clear_suspect_harmony()
        if restore_harmony:
            self._refresh_harmony_view()
        self._stem_request = None
        self._stem_paths = {}
        self._stem_recipe = ""
        if to_original and self._stem_role != "mix":
            if not self.player.switch_source():
                self._set_status("无法切回原曲，请重新选择曲目。")
                return
            if self.player.playing:
                self._start_tick()
        self._stem_role = "mix"
        self._sync_stem_buttons()

    def _retire_stem_workspace(self):
        self._stem_workspace.close()
        self._stem_workspace = StemWorkspace()

    def listen_to(self, role):
        if not self.current_path or not self.player.ok:
            self._set_status("请先选择音频。")
        elif role == "mix":
            self._stem_request = None
            self._play_stem(role)
        else:
            self._request_stems("listen", role)

    def _play_stem(self, role):
        if role != self._stem_role:
            if not self.player.switch_source(self._stem_paths[role] if role != "mix" else None):
                self._set_status("无法试听这条音轨，请检查分轨文件或声卡。")
                return
            self._stem_role = role
            self._sync_stem_buttons()
        if self.player.playing:
            self._start_tick()
        else:
            self.toggle_play()
        if self.player.playing:
            self._set_status(f"正在试听：{STEM_LABELS[role]}")

    def choose_export_stems(self):
        if not self.current_path or not self.player.ok:
            self._set_status("请先选择音频。")
            return
        folder = filedialog.askdirectory(parent=self.root, title="选择分轨 WAV 的导出目录", mustexist=True,
                                         initialdir=str(Path(self.current_path).parent))
        if folder:
            self._request_stems("export", folder)

    def _request_stems(self, action, value):
        self._stem_request = (action, value)
        if self._stem_paths and all(p.is_file() for p in self._stem_paths.values()):
            self._finish_stem_request()
        else:
            self.start_analysis(stems_only=True)

    def _finish_stem_request(self):
        request, self._stem_request = self._stem_request, None
        if request is None:
            return
        action, value = request
        if action == "listen":
            self._play_stem(value)
            return
        self._save_stem_set(value)

    def on_save_stems_toggle(self):
        self._save_settings()
        if not self.v["save_stems"].get():
            self._set_status("自动保存分轨已关闭 · 可继续试听或手动导出 WAV")
        elif self._stem_paths:
            self._save_stem_set(Path(self.current_path).parent, automatic=True)
        else:
            self._set_status("分离完成后将 WAV 保存到原曲同目录")

    def _save_stem_set(self, folder, *, automatic=False):
        paths, source = dict(self._stem_paths), self.current_path
        if not paths or not source:
            return
        key = (source, self._source_stamp, self._stem_recipe, os.path.normcase(os.path.abspath(folder)))
        if key in self._saving_stems:
            return
        existing = self._saved_stems.get(key)
        if automatic and existing and all(p.is_file() for p in existing):
            return
        workspace = self._stem_workspace
        workspace.acquire()  # keep the WAVs alive if a track change races the copy
        self._saving_stems.add(key)

        def worker():
            try:
                targets = export_stems(paths, folder, source)
                self.post(self._stem_save_done, key, targets, automatic, None)
            except OSError as exc:
                self.post(self._stem_save_done, key, (), automatic, str(exc))
            finally:
                workspace.release()

        pending = "正在保存分离音轨…" if automatic else "正在导出音轨…"
        self._set_status(pending)
        threading.Thread(target=worker, name="pitch-stems-export", daemon=False).start()

    def _stem_save_done(self, key, targets, automatic, error):
        self._saving_stems.discard(key)
        if error is None:
            self._saved_stems[key] = targets
            action = "已保存" if automatic else "已导出"
            text = f"{action} {len(targets)} 条音轨 · {targets[0].parent}"
        else:
            text = f"保存音轨失败：{error}"
        self._log(f"[分轨] {text}")
        if key[:3] == (self.current_path, self._source_stamp, self._stem_recipe):
            self._set_status(text)

    # -- 播放 -------------------------------------------------------------
    def _load_lyrics(self, path=None):
        try:
            self._lyrics = read_sidecar(path)
        except (OSError, ValueError) as exc:
            self._lyrics = LyricTimeline()
            self._log(f"[歌词] 无法读取同名 LRC：{exc}")
        self._show_lyrics(0.)

    def _show_lyrics(self, seconds):
        lines = self._lyrics.at(seconds) if self.v["show_lyrics"].get() else ("", "")
        self.header.set_lyrics(*lines)

    def toggle_lyrics(self):
        var = self.v["show_lyrics"]
        var.set(not var.get())
        self.btn_lyrics.configure(text="关闭歌词" if var.get() else "显示歌词")
        self.header.layout_actions()
        self._show_lyrics(self.player.position())
        self._save_settings()

    def set_transpose(self, semitones):
        if isinstance(semitones, str):
            semitones = semitones.removesuffix("key")
        try:
            self.player.set_transpose(semitones)
        except (OSError, AttributeError, RuntimeError, ValueError) as exc:
            self._log(f"[试听移调] {exc}")
            self._set_status("移调不可用 · 设置 → 运行环境可安装播放组件" if CFG.PACKAGED else "试听移调不可用，保留当前音调 · 详见日志")
        else:
            key = self.player.transpose
            self._set_status(f"试听移调 {key_label(key)} · 保持原速，曲线仍为原调" if key else "0key · 已恢复原调")
        key = self.player.transpose
        self.transpose_combo.set(key_label(key))
        self.btn_key_down.state(("disabled" if key <= -TRANSPOSE_LIMIT else "!disabled",))
        self.btn_key_up.state(("disabled" if key >= TRANSPOSE_LIMIT else "!disabled",))

    def _show_playback(self, t, force=False):
        c = self.pitch_canvas
        c.set_playhead(t)
        c.set_reveal(t if self.player.ok and self.v["reveal"].get() else None, force=force)
        self._show_lyrics(t)

    def _show_transport_state(self, playing):
        self.btn_play.configure(text="暂停" if playing else "播放",
                                image=self.skin.icon("pause" if playing else "play", BG, 20))
        self.pitch_canvas.ambient.transport_changed()

    def toggle_play(self):
        if not self.current_path or not self.player.ok:
            if self._pitch_file is not None:
                self._set_status("当前仅查看 PCH 曲线 · 播放声音需要同目录匹配的原音频")
                return
            dark_notice(self.root, "无法播放", "请先在左侧选择一首歌。")
            return
        if self.player.playing:
            self.player.pause()
            self._show_transport_state(False)
            pos = self.player.position()
            self._show_playback(pos)
            self.scale_pos.set(pos)
            self.update_time(pos)
            self.rebuild_tree()
            return
        if not self._done_sig and self.job is None and self._auto_timer is None:
            self.start_analysis(auto=True)
        t = self.player.position()
        if t >= self.player.duration - 0.05:
            t = 0.0
        c = self.pitch_canvas
        if c.auto_follow:
            c._ensure_visible(t)
        self._show_playback(t, force=True)
        if self.player.play(t):
            self._show_transport_state(True)
            self.rebuild_tree()
            self._start_tick()
        else:
            self._set_status("播放失败，请检查声卡输出设备。")

    def stop_play(self):
        self.player.stop()
        self._show_transport_state(False)
        if self._tick_id:
            try:
                self.root.after_cancel(self._tick_id)
            except Exception:
                pass
            self._tick_id = None
        if self.pitch_canvas.auto_follow:
            self.pitch_canvas._ensure_visible(0.0)
        self._show_playback(0.0, force=True)
        self.scale_pos.set(0.0)
        self.update_time(0.0)
        self.rebuild_tree()

    def seek(self, t):
        total = self.player.duration or self.pitch_canvas.duration
        t = max(0.0, min(float(t), total))
        self.player.seek_to(t)
        c = self.pitch_canvas
        c._ensure_visible(t)
        self._show_playback(t, force=True)
        if not self._scrubbing:
            self.scale_pos.set(t)
        self.update_time(t)
        if self.player.playing:
            self._start_tick()

    def _start_tick(self):
        if self._tick_id:
            try:
                self.root.after_cancel(self._tick_id)
            except Exception:
                pass
        self._tick_id = None
        self._tick()

    def tick_ms(self) -> int:
        return CFG.clamp_tick(self.v["tick_ms"].get())

    def apply_view_settings(self):
        """把「跟随模式 / 刷新间隔」同步给画布与主循环。"""
        ms = self.tick_ms()
        self.v["tick_ms"].set(f"{ms} ms")
        self.pitch_canvas.set_frame_dt(ms)
        self.pitch_canvas.set_follow_mode(self.v["follow_mode"].get())

    def on_view_setting(self, _event=None):
        self.apply_view_settings()
        self._save_settings()
        if self.player.playing:
            self._start_tick()
        self._set_status(
            f"{self.pitch_canvas.follow_mode}模式 · 每 {self.tick_ms()} ms 刷新一次")

    def _tick(self):
        self._tick_id = None
        if not self.player.playing:
            self._show_transport_state(False)
            return
        pos = self.player.position()
        if pos >= self.player.duration - 0.03:
            self.player.pause()
            self.player.seek_to(self.player.duration)
            self._show_transport_state(False)
            if self.pitch_canvas.auto_follow:
                self.pitch_canvas._ensure_visible(self.player.duration)
            self._show_playback(self.player.duration, force=True)
            self.scale_pos.set(self.player.duration)
            self.update_time(self.player.duration)
            self.next_track(autoplay=True, finished=True)
            return
        moved = False
        if self.v["follow"].get():
            moved = self.pitch_canvas.follow(pos)
        self._show_playback(pos, force=moved)
        # 进度条和时间文字不需要跟曲线一样快，20Hz 足够，省下来的都留给曲线
        now = time.perf_counter()
        if not self._scrubbing and now - self._ui_last >= 0.05:
            self._ui_last = now
            self.scale_pos.set(pos)
            self.update_time(pos)
        self._tick_id = self.root.after(self.tick_ms(), self._tick)

    def on_scrub_start(self, _event=None):
        self._scrubbing = True
        self._was_playing = self.player.playing
        if self.player.playing:
            self.player.pause()
            self._show_transport_state(False)

    def on_scale_move(self, value):
        if not self._scrubbing:
            return
        try:
            t = float(value)
        except (TypeError, ValueError):
            return
        self.pitch_canvas._ensure_visible(t)
        self._show_playback(t, force=True)
        self.update_time(t)

    def on_scrub_end(self, _event=None):
        self._scrubbing = False
        try:
            t = float(self.scale_pos.get())
        except (TypeError, ValueError):
            t = 0.0
        self.player.seek_to(t)
        self.pitch_canvas._ensure_visible(t)
        self._show_playback(t, force=True)
        self.update_time(t)
        if self._was_playing and self.player.play(t):
            self._show_transport_state(True)
            self._start_tick()
        self._was_playing = False

    def on_reveal_toggle(self):
        self._show_playback(self.player.position(), force=True)
        self._save_settings()

    def on_preview_toggle(self):
        self.pitch_canvas.set_preview(self.v["preview_ahead"].get())
        self._save_settings()

    def on_follow_toggle(self):
        self.pitch_canvas.set_follow(self.v["follow"].get())

    def on_volume(self, value):
        try:
            v = float(value)
        except (TypeError, ValueError):
            v = 80.0
        v = max(0.0, min(100.0, v))
        self.player.set_volume(v / 100.0)
        self.scale_vol.set(v)
        self.lbl_vol.configure(text=f"{int(round(v))}%")
        self.v["volume"].set(int(round(v)))

    def choose_eq(self, preset):
        if preset not in PRESETS:
            return
        self.eq_gains = PRESETS[preset]
        self.v["eq_preset"].set(preset)
        if preset != "原声":
            self.v["eq_enabled"].set(True)
        self.apply_equalizer()

    def adjust_eq_band(self, band, value):
        gain = max(-EQ_LIMIT, min(EQ_LIMIT, round(float(value) * 2) / 2))
        if gain == self.eq_gains[band]:
            if self._settings_win is not None:
                self._settings_win.eq.sliders[band].set(gain)
            return
        gains = list(self.eq_gains)
        gains[band] = gain
        self.eq_gains = tuple(gains)
        self.v["eq_preset"].set(CUSTOM)
        self.v["eq_enabled"].set(True)
        self.apply_equalizer(store=False)
        if self._eq_save_id is not None:
            self.root.after_cancel(self._eq_save_id)
        self._eq_save_id = self.root.after(300, self._save_eq_after_drag)

    def _save_eq_after_drag(self):
        self._eq_save_id = None
        self._save_settings()

    def apply_equalizer(self, store=True):
        enabled = self.v["eq_enabled"].get()
        self.player.set_equalizer(enabled, self.eq_gains)
        self.lbl_eq_state.configure(text=self.v["eq_preset"].get() if enabled else "原声旁路")
        if self._settings_win is not None:
            self._settings_win.eq.refresh()
        if store:
            self._save_settings()

    def pitch_canvas_reset(self):
        self.pitch_canvas.reset_view(full=True)

    def _show_runtime_intro(self):
        if not self._closed and not self.v["runtime_intro_seen"].get():
            self.open_settings("runtime")
            self.v["runtime_intro_seen"].set(True)
            self._save_settings()

    def _show_runtime_prompt(self):
        state = self.v["runtime_check_state"].get()
        if self._runtime_tasks.needs_restart():
            text = "运行环境 · 重启启用"
        else:
            text = {"unchecked": "请检测运行环境", "missing": "运行环境 · 有组件未就绪"}.get(state)
        actions = (self.mode_badge, self.btn_lyrics, self.btn_settings)
        if text:
            self.btn_runtime.configure(text=text)
            actions = (self.btn_runtime, *actions)
        else:
            self.btn_runtime.place_forget()
        self.header.set_actions(*actions)

    def _runtime_checked(self, result):
        state = "unchecked"
        if result:
            rows = result["rows"]

            def ready(key):
                return rows.get(key, {}).get("ok", False)

            # 不把可选的 CUDA、分离器或分轨模型当成普通听歌和测音的门槛。
            quick = ready("pyin") or (ready("torch") and ready("rmvpe"))
            state = "ready" if quick and all(ready(k) for k in ("core", "ffmpeg", "transpose")) else "missing"
        if self.v["runtime_check_state"].get() != state:
            self.v["runtime_check_state"].set(state)
            self._save_settings()
        self._show_runtime_prompt()

    def open_settings(self, page="pitch"):
        if self._settings_win is not None and self._settings_win.winfo_exists():
            self._settings_win.select(page)
            self._settings_win.lift()
            return
        self._settings_win = PlayerOptions(self, page)
        self._sync_pitch_mode()

    def close_settings(self):
        win, self._settings_win = self._settings_win, None
        if win is None:
            return
        self.apply_view_settings()
        self._save_settings()
        self._model_controls.clear()
        self._harmony_combo = None
        self._method_combo = None
        win.destroy()

    def _choose_model(self, key):
        label, ext = CFG.MODEL_FIELDS[key]
        current = CFG.model_path(self.v[key].get())
        chosen = filedialog.askopenfilename(parent=self._settings_win, title=f"选择{label}",
                                           initialdir=current.parent if current.parent.is_dir() else CFG.MODEL_DIR,
                                           filetypes=[(f"模型 (*{ext})", f"*{ext}")])
        if chosen:
            self.v[key].set(CFG.model_setting(chosen))

    def _sync_pitch_mode(self):
        mode = self.v["pitch_mode"].get()
        self.mode_badge.configure(text=CFG.PITCH_MODES[mode])
        self._sync_stem_buttons()
        self._sync_harmony_ui()
        if self._method_combo is not None:
            self._method_combo.configure(values=CFG.PRECISE_METHODS if mode == "precise" else CFG.F0_METHODS)
        # These fields configure analysis only. Quick-mode on-demand stems still
        # use the last MDX model selected in background-removal mode.
        editable = CFG.MODE_MODELS[mode]
        for key, widgets in self._model_controls.items():
            for widget in widgets:
                widget.state(["!disabled" if key in editable else "disabled"])

    def _sync_harmony_ui(self):
        record = self._pitch_record
        two_tracks = record.harmony is not None if record is not None else self.v["pitch_mode"].get() == "precise"
        precise = record.mode == "precise" if record is not None else two_tracks
        if self._harmony_combo is not None:
            has_levels = record is None or record.levels is not None
            self._harmony_combo.state(["!disabled" if two_tracks and has_levels else "disabled"])
        if self._settings_win is not None:
            self._settings_win.note_length_combo.state(["!disabled" if precise else "disabled"])
            self._settings_win.suspect_check.state(["!disabled" if two_tracks else "disabled"])
        if two_tracks and not self.check_lead.winfo_manager():
            self.lbl_lead.pack_forget()
            self.lbl_harmony.pack_forget()
            self.check_lead.pack(side="left")
            self.check_harmony.pack(side="left", padx=(px(11), 0))
        elif not two_tracks and not self.lbl_lead.winfo_manager():
            self.check_lead.pack_forget()
            self.check_harmony.pack_forget()
            self.lbl_lead.pack(side="left")
            self.lbl_harmony.configure(text="和声（开启精细测音后显示）", foreground=DIM)
            self.lbl_harmony.pack(side="left", padx=(px(11), 0))
        self.pitch_canvas.set_track_visibility(not two_tracks or self.v["show_lead"].get(),
                                               two_tracks and self.v["show_harmony"].get())
        self._place_song_distribution()

    def _save_settings(self):
        if self._eq_save_id is not None:
            self.root.after_cancel(self._eq_save_id)
            self._eq_save_id = None
        values = {key: self.v[key].get() for key in CFG.SAVED_KEYS if key in self.v}
        values.update(self._methods)
        values["tick_ms"] = f"{self.tick_ms()} ms"
        values["eq_gains"] = list(self.eq_gains)
        try:
            CFG.save_settings(values)
        except OSError as exc:
            self._log(f"[设置] 无法保存：{exc}")

    def _on_pitch_setting(self, key):
        mode = self.v["pitch_mode"].get()
        if key == "pitch_mode":
            self._set_mode_method(self._methods[self._method_key(mode)])
        self._save_settings()
        if key == "pitch_mode" or key in CFG.MODE_MODELS["mdx" if mode == "quick" else mode]:
            self._reset_stems(to_original=True)
        self._sync_pitch_mode()
        if key == "pitch_mode" or key in CFG.MODE_MODELS[mode]:
            self.on_param_change()
        elif mode == "quick" and key == "mdx_model":
            if self.job and self.job.stems_only:
                self.job.stop()
            if self._pending_job and self._pending_job.stems_only:
                self._pending_job = None
        if self._pitch_record is not None:
            self._update_suspect_harmony()

    @staticmethod
    def _method_key(mode):
        return "precise_method" if mode == "precise" else "standard_method"

    def _set_mode_method(self, method):
        self._changing_method = True
        try:
            self.v["method"].set(method)
        finally:
            self._changing_method = False

    def _on_method_change(self, *_args):
        if self._changing_method:
            return
        key = self._method_key(self.v["pitch_mode"].get())
        allowed = CFG.PRECISE_METHODS if key == "precise_method" else CFG.F0_METHODS
        method = self.v["method"].get()
        if method not in allowed:
            self._set_mode_method(self._methods[key])
            return
        self._methods[key] = method
        self._save_settings()
        self.on_param_change()

    # -- 快捷键与杂项 ------------------------------------------------------
    def _bind_keys(self):
        # 在主界面的按钮/复选框类绑定之前拦截空格；不接管设置弹窗和输入框。
        tag = "PitchPlayerSpace"
        self.root.bind_class(tag, "<KeyPress-space>", self.on_key_space)
        pending = [self.root]
        while pending:
            widget = pending.pop()
            widget.bindtags((tag, *widget.bindtags()))
            pending.extend(widget.winfo_children())
        self.root.bind("<Left>", lambda e: self.on_key_seek(e, -5.0))
        self.root.bind("<Right>", lambda e: self.on_key_seek(e, 5.0))
        self.root.bind("<Home>", self.on_key_home)
        self.root.bind("<End>", self.on_key_end)
        self.root.bind("<Control-o>", lambda e: self.add_files())
        self.root.bind("<Control-z>", lambda e: self._on_edit_key(e, False))
        self.root.bind("<Control-y>", lambda e: self._on_edit_key(e, True))
        self.root.bind("<Control-Shift-Z>", lambda e: self._on_edit_key(e, True))
        self.root.bind("<Escape>", lambda _e: "break" if self.pitch_canvas.cancel_edit_gesture() else None)

    def _on_edit_key(self, event, redo):
        if self._edit_mode.get() and not self._is_typing(event.widget):
            self._edit_history(redo)
            return "break"

    def _bind_traces(self):
        self.v["method"].trace_add("write", self._on_method_change)
        for key in ("low", "high", "start", "end", "smooth", "octave"):
            self.v[key].trace_add("write", lambda *_a: self.on_param_change())
        self.v["chunk"].trace_add("write", self._on_chunk_setting)
        self.v["auto"].trace_add("write", self._on_auto_change)
        for key in ("pitch_mode", *CFG.MODEL_FIELDS):
            self.v[key].trace_add("write", lambda *_a, k=key: self._on_pitch_setting(k))

    def _on_chunk_setting(self, *_args):
        self._reset_stems(to_original=True)
        self.on_param_change()
        if self._pitch_record is not None:
            self._update_suspect_harmony()

    def _on_auto_change(self, *_args):
        if self.v["auto"].get():
            if not self._done_sig and self.job is None:
                self.on_param_change()
        elif self._auto_timer is not None:
            self.root.after_cancel(self._auto_timer)
            self._auto_timer = None

    def on_key_space(self, event):
        if self._is_typing(event.widget) or not self.current_path or not self.player.ok:
            return
        if not self._scrubbing:
            self.toggle_play()
        return "break"

    def on_key_seek(self, event, delta):
        if self._is_typing(event.widget):
            return
        self.seek(self.player.position() + delta)
        return "break"

    def on_key_home(self, event):
        if self._is_typing(event.widget):
            return
        self.seek(0.0)
        return "break"

    def on_key_end(self, event):
        if self._is_typing(event.widget):
            return
        self.seek(self.player.duration)
        return "break"

    @staticmethod
    def _is_typing(widget):
        return isinstance(widget, (tk.Entry, ttk.Entry, ttk.Combobox, tk.Spinbox, ttk.Spinbox, tk.Text))

    def post(self, fn, *args):
        if self._closed:
            return
        self.ui_q.put((fn, args))

    def _pump_ui(self):
        self._ui_pump_id = None
        if self._closed:
            return
        while True:
            try:
                fn, args = self.ui_q.get_nowait()
            except queue.Empty:
                break
            try:
                fn(*args)
            except Exception as exc:
                self._log(f"[UI 回调错误] {exc}")
        if not self._closed:
            self._ui_pump_id = self.root.after(30, self._pump_ui)

    def toggle_log_panel(self, save=True):
        if self.v["show_log"].get():
            self.log_panel.grid(row=2, column=0, sticky="ew", pady=(px(4), 0))
        else:
            self.log_panel.grid_remove()
        if save:
            self._save_settings()

    def _log(self, text):
        """滚动到历史时不强行跳回尾部；日志框只读，但可选中文字复制。"""
        now = time.strftime("%H:%M:%S")
        rows = [f"{now}  {line}" for line in str(text).splitlines() if line.strip()]
        if not rows:
            return
        self._log_buf.extend(rows)
        old = max(0, len(self._log_buf) - 400)
        view = self.log_text
        at_end = view.yview()[1] >= 0.999
        view.configure(state="normal")
        view.insert("end", "\n".join(rows) + "\n")
        if old:
            del self._log_buf[:old]
            view.delete("1.0", f"{old + 1}.0")
        view.configure(state="disabled")
        if at_end:
            view.see("end")

    def _set_status(self, text):
        self.lbl_status.configure(text=text)

    @staticmethod
    def _fmt_clock(seconds):
        seconds = max(0.0, float(seconds))
        m, s = divmod(seconds, 60)
        return f"{int(m)}:{s:04.1f}"

    def update_time(self, pos):
        total = self.player.duration if self.current_path and self.player.ok else 0.
        if not self.current_path and self._pitch_record is not None:
            total = self._pitch_record.duration
        self.lbl_time.configure(text=self._fmt_clock(pos))
        self.lbl_duration.configure(text=self._fmt_clock(total))

    def on_close(self):
        if self._runtime_tasks.running == "install":
            dark_notice(self.root, "正在安装组件", "请等待安装结束，或在 设置 → 运行环境 取消安装，再关闭播放器。")
            return
        if not self._allow_discard_edits():
            return
        self._closed = True
        if self._ui_pump_id is not None:
            self.root.after_cancel(self._ui_pump_id)
            self._ui_pump_id = None
        self._grade_stop.set()
        if self._grade_update is not None:
            self._grade_update[0].cancel()
        self._runtime_tasks.stop_checks.set()
        if self._eq_save_id is not None:
            self._save_settings()
        if self.job:
            self.job.stop()
        self._stop_suspect_job()
        self.player.stop()
        self._stem_workspace.close()
        if self._tick_id:
            try:
                self.root.after_cancel(self._tick_id)
            except Exception:
                pass
        self.root.destroy()


def main():
    if os.name == "nt":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("wingwy.PitchPlayer")
    CFG.enable_dpi_awareness()
    CFG.begin_timer_precision(1)   # 否则 Windows 定时器只有 ~15.6ms 精度，1ms 刷新无从谈起
    root = TkinterDnD.Tk() if HAS_DND else tk.Tk()
    app = App(root)
    if os.environ.get("PLAYER_SMOKE"):
        root.attributes("-alpha", 0.0)
        root.after(int(os.environ.get("PLAYER_SMOKE_MS", "1500")), app.on_close)
    if sys.argv[1:]:
        root.after_idle(app.open_inputs, sys.argv[1:])
    root.mainloop()


if __name__ == "__main__":
    main()
