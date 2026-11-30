# -*- coding: utf-8 -*-
"""Dark, tabbed options. The sound tab adjusts the shared playback EQ, never F0."""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk
import webbrowser

import numpy as np

from audio_eq import BANDS, EQ_LIMIT, PRESETS, transfer_db
import config as cfg
from config import px
from harmony_gate import LEVEL_CHOICES
from pitch_display import STYLES
from pitch_theme import PALETTES
from player_environment import RuntimePanel
from player_ui import BG, CYAN, DIM, EDGE, FIELD, ICE, PANEL, TEXT, VIOLET, LineSlider, StarBanner, font, handle_caption
from song_overview import RATING_LEGEND


PARAM_HELP = {
    "quick": "直接对原曲估音高，适合没有可用 CUDA、只想粗看旋律时使用。伴奏、低音和多人叠唱容易被当成人声，可能出现错音、八度偏差或漏音，不宜用来判断唱得准不准。",
    "mdx": "先用 MDX-Net 去掉伴奏，再测全部人声。可用 CPU，比直接测原曲受伴奏影响小；主唱和和声仍在同一音轨。",
    "precise": "推荐用于查看主唱和和声。先提取人声，再拆主唱和和声分别测音。两阶段分离用 CPU 会很慢，本档需要可用的 NVIDIA CUDA。默认 RMVPE，可用 CREPE 对照。整曲就绪后可切换查看两条音轨的音符时长占比；难度只评原调主旋律。",
    "mdx_model": "去背景测音用的 .onnx 模型。快速测音不使用它；在快速模式主动试听或导出分轨时，仍沿用这里保存的模型。",
    "vocal_model": "精细模式第一步：从原曲拆出全部人声和伴奏。把 .ckpt 和配套 YAML 放在同一目录。",
    "harmony_model": "精细模式第二步：只对第一步的人声分轨再拆主唱和和声。须用支持主唱/和声分离的模型和配套 YAML。",
    "method": "RMVPE：精细测音默认。面向歌声，分轨仍有串音时优先选它。\n"
              "CREPE：适合较干净的单声部，用 Full 权重，可在精细模式下对照。\n"
              "FCPE：轻量神经网络，用于快速和去背景模式。\n"
              "pYIN：基于声音周期的 CPU 算法，适合单声部；对伴奏较重的原曲只宜粗测。",
    "chunk": "每次处理的音频秒数。短块通常更快看到首段、占用内存更少；不改变测音的 10 ms 时间轴。",
    "low": "估计音高的下限。低音漏检时可尝试调低；此范围对 pYIN、FCPE、CREPE 生效，RMVPE 使用固定范围。",
    "high": "估计音高的上限。高音漏检时可尝试调高；此范围对 pYIN、FCPE、CREPE 生效，RMVPE 使用固定范围。",
    "smooth": "对测出的有声音高点做中值平滑。1 帧不平滑；帧数越大越平稳，也越可能压掉短音。不同于画布的「平滑」显示。",
    "octave": "尝试修正误判为高或低一个八度的音高点。真实大跳被误修时可关闭。",
    "auto": "选歌或修改测音参数后在后台自动准备曲线。关掉后可手动点「立即测音」。",
    "measure": "按当前模式和算法准备音高，优先复用已有缓存。",
    "remeasure": "跳过音高缓存重新估音高；成功后更新音高库里的 .pch。已有分轨仍可复用，不修改原音频。",
    "plot_theme": "在星空、深海和浅色之间切换，只改变音高画布的外观。",
    "curve_style": "原始：不做显示平滑。平滑：减少局部抖动。趋势：突出旋律走向。精细模式都应用时长门限；切换样式不改变评分或导出的音高值。",
    "follow_mode": "自动跟随时，「翻页」在播放头越界后整页跳转；「实时」让画布连续滚动。",
    "tick_ms": "画面刷新间隔，可填 1–200 ms。越小刷新越频繁，但可能更耗资源；不改变测音步长。",
    "harmony_gate": "按音量过滤精细模式的和声红线、音域和时长占比。默认 -18 dB；-24 dB 更宽松。只影响显示和统计，不删导出文件中的音高。手工修订不受音量门限影响。",
    "hide_suspect_harmony": "勾选后自动比对；没有精细分轨时会为当前曲目准备，不重测音高。疑似串音会从红线、和声分布和导出的音高文件中去除。导出时如果还在比对，选好文件名后会自动保存。试听、WAV 和手工修订不受影响。",
    "note_length": "只影响精细模式的显示与统计，不影响导出。连续的手工笔迹（包括滑音）按整段时长判断。默认 100 ms，可调低，或选「不按时长过滤」。",
    "follow": "让画布跟随播放头。手动拖动后约 2 秒恢复；关闭后可一直停在当前视野。",
    "reveal": "播放头经过后把已播曲线提亮，不改变线宽或测音结果。",
    "preview_ahead": "用淡线预览已经测出但还没播到的音高；关闭后不提前显示。",
    "show_log": "显示主窗口底部日志，查看测音、分轨和错误信息；隐藏不影响后台任务。",
    "eq_response": "频响图显示各频段叠加后的增益。0 dB 表示原样；灰线表示当前旁路，只作参考。",
    "eq_enabled": "开关只改变试听音色，关掉立即旁路但保留设置。不会改变音高、音轨或导出。",
    "eq_preset": "一键套用音色，例如人声、低音或摇滚。手动拉动任一频段后变为「自定义」。",
    "eq_reset": "把全部频段恢复到 0 dB「原声」。启用开关仍保持当前状态。",
}
EQ_BAND_USE = (
    "超低频下潜与轰鸣", "底鼓、贝斯的低频力度", "低音厚度", "低中频的暖感与浑浊感", "人声及乐器的中频厚度",
    "人声主体与中频", "人声咬字和乐器的清晰度", "明晰度与存在感", "齿音及镲片的亮度", "高频的空气感",
)
PROJECT_URL = "https://github.com/wingwy/wingwy-pitch-player"
STUDIO_URL = "https://github.com/wingwy/wingwy-One-click-AI-Cover-Studio"
ABOUT_RELATION = "播放器从工作台的音高曲线模块发展而来，并沿用其两阶段人声分离方案。"
OPEN_SOURCE = (
    ("RMVPE", "歌声音高算法", "https://arxiv.org/abs/2306.15412"),
    ("RVC", "RMVPE 权重来源", "https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI"),
    ("Applio", "RMVPE 推理实现", "https://github.com/IAHispano/Applio"),
    ("CREPE / torchcrepe", "音高推理与权重", "https://github.com/maxrmorrison/torchcrepe"),
    ("FCPE", "音高推理与权重", "https://github.com/CNChTu/FCPE"),
    ("librosa / pYIN", "音频分析与 CPU 测音", "https://librosa.org/doc/0.11.0/generated/librosa.pyin.html"),
    ("Audio Separator", "分轨接口", "https://github.com/nomadkaraoke/python-audio-separator"),
    ("UVR / MDX-Net", "人声去背景模型", "https://github.com/Anjok07/ultimatevocalremovergui"),
    ("BS-RoFormer", "两阶段分离架构", "https://arxiv.org/abs/2309.02612"),
    ("ViperX · Frazer · Becruily", "分轨权重", "https://github.com/nomadkaraoke/python-audio-separator/releases/tag/model-configs"),
    ("PyTorch", "神经网络推理", "https://pytorch.org/"),
    ("ONNX Runtime", "MDX-Net 推理", "https://onnxruntime.ai/"),
    ("FFmpeg", "音频解码", "https://ffmpeg.org/"),
    ("Rubber Band", "实时试听移调", "https://breakfastquay.com/rubberband/"),
)


class FieldHelp:
    """One transient tooltip shared by the parameter markers in this dialog."""
    def __init__(self, owner, skin):
        self.owner, self.markers = owner, {}
        self.icon = skin.icon("alert", ICE, 13)
        self.tip = self.timer = None

    def beside(self, parent, widget, key, *, info=None, gap=4, **options):
        group = ttk.Frame(parent)
        control = widget(group, **options)
        control.pack(side="left")
        text = PARAM_HELP[key] if info is None else info
        marker = ttk.Label(group, image=self.icon, cursor="question_arrow")
        marker.pack(side="left", padx=(px(gap), 0))
        self.attach(marker, key, text)
        return group, control

    def attach(self, marker, key, text, *, keyboard=False):
        self.markers[key] = marker
        marker.bind("<Enter>", lambda _e: self._schedule(marker, text), add="+")
        for event in ("<Leave>", "<Unmap>", "<Destroy>"):
            marker.bind(event, lambda _e: self.hide(), add="+")
        if keyboard:
            marker.bind("<FocusIn>", lambda _e: self._schedule(marker, text), add="+")
            marker.bind("<FocusOut>", lambda _e: self.hide(), add="+")

    def _schedule(self, marker, text):
        self.hide()
        self.timer = self.owner.after(350, self._show, marker, text)

    def _show(self, marker, text):
        self.timer = None
        if not marker.winfo_viewable():
            return
        win = self.owner
        tip = self.tip = tk.Toplevel(win, bg=EDGE, padx=px(1), pady=px(1))
        tip.withdraw()
        tip.overrideredirect(True)
        tip.transient(win)
        tk.Label(tip, text=text, font=font(12), fg=TEXT, bg=FIELD,
                 padx=px(11), pady=px(8), wraplength=px(314), justify="left").pack()
        tip.update_idletasks()
        left, top = win.winfo_rootx(), win.winfo_rooty()
        x = max(left, min(marker.winfo_rootx() + px(10), left + win.winfo_width() - tip.winfo_reqwidth() - px(6)))
        y = marker.winfo_rooty() + marker.winfo_height() + px(7)
        if y + tip.winfo_reqheight() > top + win.winfo_height():
            y = max(top, marker.winfo_rooty() - tip.winfo_reqheight() - px(7))
        tip.geometry(f"{x:+d}{y:+d}")
        tip.deiconify()
        tip.lift()

    def hide(self):
        if self.timer is not None:
            self.owner.after_cancel(self.timer)
            self.timer = None
        tip, self.tip = self.tip, None
        if tip is not None and tip.winfo_exists():
            tip.destroy()


class EqResponse(tk.Canvas):
    def __init__(self, parent):
        super().__init__(parent, width=1, height=px(107), bg=FIELD, bd=0,
                         highlightthickness=1, highlightbackground=EDGE)
        self.hz = np.geomspace(22, 21000, 256)
        self.db = np.zeros_like(self.hz)
        self.enabled = False
        self.bind("<Configure>", self._draw)

    def set_response(self, gains, enabled, sr):
        self.db = transfer_db(gains, self.hz, sr)
        self.enabled = enabled
        self._draw()

    def _draw(self, _e=None):
        self.delete("all")
        left, top = px(47), px(12)
        right = self.winfo_width() - px(14)
        height = self.winfo_height() - 2 * top
        if right <= left or height <= 10:
            return
        extent = max(12, 6 * math.ceil(float(np.max(np.abs(self.db))) / 6))
        x = left + (right-left) * np.linspace(0., 1., len(self.hz))
        def y(db): return top + height * (extent-db)/(2 * extent)
        for f in BANDS:
            bx = left + (right-left) * math.log(f/self.hz[0]) / math.log(self.hz[-1]/self.hz[0])
            self.create_line(bx, top, bx, top+height, fill="#1a2b46")
        for v in (extent, 0, -extent):
            baseline = y(v)
            self.create_line(left, baseline, right, baseline, fill="#334968" if v == 0 else "#223550")
            self.create_text(left-px(8), baseline, text=f"{v:+g}" if v else "0 dB", anchor="e", fill=DIM,
                             font=font(10, family="Segoe UI"))
        points = np.column_stack((x, y(self.db))).ravel().tolist()
        self.create_polygon(x[0], y(0), *points, x[-1], y(0), fill="#253551" if self.enabled else "#172339")
        self.create_line(*points, fill=CYAN if self.enabled else "#637999", width=px(2), capstyle="round")


class EqControls(ttk.Frame):
    def __init__(self, parent, app, help_tips):
        super().__init__(parent)
        self.app = app
        header = ttk.Frame(self)
        header.pack(fill="x", pady=(0, px(7)))
        title, _ = help_tips.beside(header, ttk.Label, "eq_response", text="10 段图形均衡器", style="Heading.TLabel")
        title.pack(side="left")
        self.state_label = ttk.Label(header, style="Badge.TLabel")
        self.state_label.pack(side="right")
        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=(0, px(10)))
        enabled, self.enable_button = help_tips.beside(bar, ttk.Checkbutton, "eq_enabled", text="启用均衡器",
                                                       variable=app.v["eq_enabled"], command=app.apply_equalizer)
        enabled.pack(side="left")
        preset, _ = help_tips.beside(bar, ttk.Label, "eq_preset", text="预置", style="Hint.TLabel")
        preset.pack(side="left", padx=(px(16), px(8)))
        self.presets = ttk.Combobox(bar, values=tuple(PRESETS), textvariable=app.v["eq_preset"],
                                    state="readonly", width=12)
        self.presets.pack(side="left")
        self.presets.bind("<<ComboboxSelected>>", lambda _e: app.choose_eq(self.presets.get()))
        reset, self.reset_button = help_tips.beside(bar, ttk.Button, "eq_reset", text="归零", style="Ghost.TButton",
                                                    command=lambda: app.choose_eq("原声"))
        reset.pack(side="right")
        self.response = EqResponse(self)
        self.response.pack(fill="x")
        bank = ttk.Frame(self)
        bank.pack(fill="x", pady=(px(11), px(7)))
        self.sliders, self.readouts = [], []
        for i, hz in enumerate(BANDS):
            bank.grid_columnconfigure(i, weight=1, uniform="eq")
            cell = ttk.Frame(bank)
            cell.grid(row=0, column=i, sticky="nsew")
            value = ttk.Label(cell, text="0.0", style="Gain.TLabel", anchor="center")
            value.pack(fill="x")
            slider = LineSlider(cell, orient="v", length=111, minimum=-EQ_LIMIT, maximum=EQ_LIMIT,
                                center_fill=True, color=VIOLET, bg=PANEL, step=.5,
                                command=lambda db, band=i: app.adjust_eq_band(band, db))
            slider.pack(pady=px(2))
            label = f"{hz:g} Hz" if hz < 1000 else f"{hz/1000:g} kHz"
            name, _ = help_tips.beside(cell, ttk.Label, f"band_{hz}", gap=2, text=label, style="Hint.TLabel",
                                       info=f"{label} 附近：主要影响{EQ_BAND_USE[i]}。单段可调 ±12 dB。")
            name.pack(anchor="center")
            self.sliders.append(slider)
            self.readouts.append(value)
        ttk.Label(self, text="每段 ±12 dB · 拖动后记为自定义 · 自动预留增益余量，只改变试听声音",
                  style="Hint.TLabel").pack(anchor="w")
        self.refresh()

    def refresh(self):
        gains, enabled = self.app.eq_gains, self.app.v["eq_enabled"].get()
        for slider, label, gain in zip(self.sliders, self.readouts, gains):
            slider.set(gain)
            label.configure(text=f"{gain:+.1f}" if gain else "0.0")
        self.state_label.configure(text="已启用" if enabled else "旁路")
        player = self.app.player
        self.response.set_response(gains, enabled, player.sr if player.ok else 44100)


class PlayerOptions(tk.Toplevel):
    def __init__(self, app, page):
        super().__init__(app.root, bg=BG)
        self.withdraw()
        self.app = app
        self.title(f"{cfg.APP_NAME} · 设置")
        self.transient(app.root)
        handle_caption(self)
        self.protocol("WM_DELETE_WINDOW", app.close_settings)
        self.bind("<Escape>", lambda _e: app.close_settings())
        StarBanner(self, app.skin, "播放器设置", "测音 · 显示与播放 · 均衡器 · 运行环境").pack(fill="x")
        shell = ttk.Frame(self, style="Shell.TFrame", padding=(px(14), px(10), px(14), px(10)))
        shell.pack(fill="both", expand=True)
        shell.columnconfigure(0, weight=1)
        shell.rowconfigure(0, weight=1)
        self.tabs = ttk.Notebook(shell, style="Space.TNotebook")
        self.tabs.grid(row=0, column=0, sticky="nsew")
        self.pages = {}
        self.help = FieldHelp(self, app.skin)
        for key, title in (("pitch", "测音"), ("view", "显示与播放"), ("eq", "均衡器"), ("runtime", "运行环境"),
                           ("about", f"关于{cfg.APP_NAME}")):
            pane = ttk.Frame(self.tabs, padding=(px(16), px(13)))
            self.tabs.add(pane, text=title)
            self.pages[key] = pane
        self._analysis(self.pages["pitch"])
        self._view(self.pages["view"])
        self.eq = EqControls(self.pages["eq"], app, self.help)
        self.eq.pack(fill="both", expand=True)
        self.runtime = RuntimePanel(self.pages["runtime"], app)
        self.runtime.pack(fill="both", expand=True)
        self._about(self.pages["about"])
        bottom = ttk.Frame(shell, style="Shell.TFrame")
        bottom.grid(row=1, column=0, sticky="ew", pady=(px(9), 0))
        bottom.columnconfigure(0, weight=1)
        self.footer_note = ttk.Label(bottom, style="Shell.TLabel")
        self.footer_note.grid(row=0, column=0, sticky="w")
        self.close_button = ttk.Button(bottom, text="关闭", image=app.skin.icon("cross", size=13), compound="left",
                                       style="Close.TButton", command=app.close_settings)
        self.close_button.grid(row=0, column=1, sticky="e")
        self.tabs.bind("<<NotebookTabChanged>>", self._tab_changed)

        self.select(page)
        self.update_idletasks()
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(max(self.winfo_reqwidth(), px(716)), sw-px(38)), min(self.winfo_reqheight(), sh-px(74))
        x = max(0, min(sw-w-px(8), app.root.winfo_rootx() + (app.root.winfo_width()-w)//2))
        y = max(0, min(sh-h-px(58), app.root.winfo_rooty() + max(0, (app.root.winfo_height()-h)//3)))
        self.geometry(f"{w}x{h}+{x}+{y}")
        self.minsize(min(w, px(635)), h)
        self.deiconify()

    def select(self, page):
        self.tabs.select(self.pages[page])

    def _tab_changed(self, _event):
        self.help.hide()
        selected = self.tabs.select()
        is_settings = selected not in (str(self.pages["runtime"]), str(self.pages["about"]))
        self.footer_note.configure(text="将鼠标停在参数旁的感叹号上查看说明" if is_settings else "")
        if selected == str(self.pages["runtime"]):
            self.runtime.show()

    def _about(self, pane):
        identity = ttk.Frame(pane)
        identity.pack(fill="x", pady=(px(3), px(9)))
        ttk.Label(identity, image=self.app.skin.artwork(54)).pack(side="left", padx=(0, px(14)))
        name = ttk.Frame(identity)
        name.pack(side="left")
        heading = ttk.Frame(name)
        heading.pack(anchor="w")
        ttk.Label(heading, text=cfg.APP_NAME, style="Heading.TLabel").pack(side="left")
        ttk.Label(heading, text=f"版本 {cfg.APP_VERSION}", style="Badge.TLabel").pack(side="left", padx=px(10))
        ttk.Label(name, text=f"{cfg.APP_ENGLISH}  ·  作者：{cfg.APP_AUTHOR}", style="Muted.TLabel").pack(anchor="w")
        ttk.Label(pane, text="边听边看主旋律、和声和同步歌词，支持实时移调与分轨试听。",
                  style="Muted.TLabel").pack(anchor="w", pady=(0, px(4)))
        project = ttk.Frame(pane)
        project.pack(anchor="w", pady=(0, px(5)))
        ttk.Label(project, text="项目地址", style="Hint.TLabel").pack(side="left", padx=(0, px(6)))
        self.project_link = ttk.Button(project, text=f"{PROJECT_URL} ↗", style="Ghost.TButton",
                                       command=lambda: webbrowser.open(PROJECT_URL))
        self.project_link.pack(side="left")
        ttk.Separator(pane).pack(fill="x", pady=(px(4), px(10)))
        ttk.Label(pane, text="开源致谢", style="Section.TLabel").pack(anchor="w")
        links = ttk.Frame(pane)
        links.pack(fill="x", pady=(px(4), px(9)))
        for col in range(2):
            links.columnconfigure(col, weight=1, uniform="credits")
        for i, (label, detail, url) in enumerate(OPEN_SOURCE):
            cell = ttk.Frame(links)
            cell.grid(row=i//2, column=i%2, sticky="ew", pady=px(2))
            ttk.Button(cell, text=f"{label} ↗", style="Ghost.TButton",
                       command=lambda link=url: webbrowser.open(link)).pack(side="left")
            ttk.Label(cell, text=detail, style="Hint.TLabel").pack(side="left", padx=px(4))
        ttk.Separator(pane).pack(fill="x", pady=(px(3), px(8)))
        ttk.Label(pane, text="相关项目", style="Section.TLabel").pack(anchor="w")
        ttk.Button(pane, text="wingwy 一键翻唱工作台 ↗", style="Ghost.TButton",
                   command=lambda: webbrowser.open(STUDIO_URL)).pack(anchor="w", pady=(px(2), 0))
        ttk.Label(pane, text=ABOUT_RELATION, style="Hint.TLabel", wraplength=px(550)).pack(anchor="w", padx=px(8))

    def row(self, grid, row, key, label, widget, col=0):
        group, caption = self.help.beside(grid, ttk.Label, key, text=label, style="Muted.TLabel")
        group.grid(row=row, column=col, sticky="w", padx=(0, px(10)), pady=px(3))
        widget.grid(row=row, column=col+1, sticky="ew", pady=px(3))
        return caption

    def _analysis(self, pane):
        app, v = self.app, self.app.v
        ttk.Label(pane, text="测音模式", style="Heading.TLabel").pack(anchor="w")
        mode_row = ttk.Frame(pane)
        mode_row.pack(fill="x", pady=(px(4), px(8)))
        notes = ("无 CUDA 时粗测", "去伴奏 · 人声合测", "需 CUDA · 主唱和声分测")
        for i, ((key, name), note) in enumerate(zip(cfg.PITCH_MODES.items(), notes)):
            mode_row.columnconfigure(i, weight=1, uniform="mode")
            cell = ttk.Frame(mode_row)
            cell.grid(row=0, column=i, sticky="ew", padx=(0, px(7)))
            group, _ = self.help.beside(cell, ttk.Radiobutton, key, text=name + ("（推荐）" if key == "precise" else ""),
                                        variable=v["pitch_mode"], value=key)
            group.pack(anchor="w")
            ttk.Label(cell, text=note, style="Hint.TLabel").pack(anchor="w", padx=(px(24), 0))
        ttk.Label(pane, text="原曲粗测容易被伴奏干扰。精细测音的两阶段分离用 CPU 会很慢，本档需 NVIDIA CUDA。",
                  style="Hint.TLabel", wraplength=px(550)).pack(anchor="w", pady=(0, px(3)))
        ttk.Separator(pane).pack(fill="x", pady=(px(4), px(9)))
        ttk.Label(pane, text="分离模型", style="Section.TLabel").pack(anchor="w")
        paths = ttk.Frame(pane)
        paths.pack(fill="x", pady=(px(4), 0))
        paths.columnconfigure(1, weight=1)
        for i, (key, (label, _)) in enumerate(cfg.MODEL_FIELDS.items()):
            holder = ttk.Frame(paths)
            field = ttk.Entry(holder, textvariable=v[key], state="readonly", width=30)
            field.pack(side="left", expand=True, fill="x")
            choose = ttk.Button(holder, text="浏览…", command=lambda k=key: app._choose_model(k))
            choose.pack(side="left", padx=px(4))
            reset = ttk.Button(holder, text="默认", style="Ghost.TButton", command=lambda k=key: v[k].set(cfg.DEFAULTS[k]))
            reset.pack(side="left")
            caption = self.row(paths, i, key, label, holder)
            app._model_controls[key] = (field, choose, reset, caption)
        ttk.Label(pane, text="只可编辑当前测音模式使用的模型。快速测音需要分轨时，沿用「去背景测音」的 MDX 模型。",
                  style="Hint.TLabel", wraplength=px(550)).pack(anchor="w", pady=(px(4), px(10)))
        ttk.Label(pane, text="测音参数", style="Section.TLabel").pack(anchor="w")
        g = ttk.Frame(pane)
        g.pack(fill="x", pady=(px(3), px(6)))
        g.columnconfigure(1, weight=1, pad=px(24))
        g.columnconfigure(3, weight=1)
        def combo(key, values): return ttk.Combobox(g, textvariable=v[key], values=values, state="readonly", width=10)
        notes = cfg.note_options(1, 8)
        methods = cfg.PRECISE_METHODS if v["pitch_mode"].get() == "precise" else cfg.F0_METHODS
        app._method_combo = combo("method", methods)
        self.row(g, 0, "method", "音高算法", app._method_combo)
        self.row(g, 0, "chunk", "分块长度 (s)", combo("chunk", ("10", "20", "30", "60")), col=2)
        self.row(g, 1, "low", "最低音", combo("low", notes))
        self.row(g, 1, "high", "最高音", combo("high", notes), col=2)
        self.row(g, 2, "smooth", "平滑 (帧)", ttk.Spinbox(g, textvariable=v["smooth"], from_=1, to=15, increment=2, width=8))
        octave, _ = self.help.beside(g, ttk.Checkbutton, "octave", text="修正八度跳变", variable=v["octave"])
        octave.grid(row=2, column=2, columnspan=2, sticky="w")
        actions = ttk.Frame(pane)
        actions.pack(fill="x", pady=(px(3), 0))
        auto, _ = self.help.beside(actions, ttk.Checkbutton, "auto", text="自动准备音高曲线", variable=v["auto"])
        auto.pack(side="left")
        measure, _ = self.help.beside(actions, ttk.Button, "measure", text="立即测音", style="Accent.TButton", command=app.start_analysis)
        measure.pack(side="right")
        remeasure, _ = self.help.beside(actions, ttk.Button, "remeasure", text="重测（跳过缓存）", command=app.remeasure)
        remeasure.pack(side="right", padx=px(7))

    def _view(self, pane):
        app, v = self.app, self.app.v
        ttk.Label(pane, text="画面与跟随", style="Heading.TLabel").pack(anchor="w", pady=(0, px(8)))
        g = ttk.Frame(pane)
        g.pack(anchor="w", fill="x")
        g.columnconfigure(1, weight=1, pad=px(24))
        g.columnconfigure(3, weight=1)
        def combo(key, values, handler, editable=False):
            c = ttk.Combobox(g, textvariable=v[key], values=values, state="normal" if editable else "readonly", width=11)
            c.bind("<<ComboboxSelected>>", handler)
            if editable:
                c.bind("<Return>", handler)
                c.bind("<FocusOut>", handler)
            return c
        self.row(g, 0, "plot_theme", "音高画布", combo("plot_theme", tuple(PALETTES), app.on_plot_theme))
        self.row(g, 0, "curve_style", "曲线显示", combo("curve_style", STYLES, app.on_display_style), col=2)
        self.row(g, 1, "follow_mode", "滚动模式", combo("follow_mode", cfg.FOLLOW_MODES, app.on_view_setting))
        self.row(g, 1, "tick_ms", "刷新间隔", combo("tick_ms", cfg.TICK_CHOICES, app.on_view_setting, editable=True), col=2)
        app._harmony_combo = combo("harmony_gate", LEVEL_CHOICES, app.on_harmony_gate)
        self.row(g, 2, "harmony_gate", "和声显示门限", app._harmony_combo)
        self.note_length_combo = combo("note_length", tuple(cfg.NOTE_LENGTHS), app.on_note_length)
        self.row(g, 2, "note_length", "最短音符时长", self.note_length_combo, col=2)
        switches = ttk.Frame(pane)
        switches.pack(fill="x", pady=(px(14), px(10)))
        for i, (text, key, command) in enumerate((
            ("自动跟随", "follow", app.on_follow_toggle), ("播放高亮", "reveal", app.on_reveal_toggle),
            ("未播放段提前淡显", "preview_ahead", app.on_preview_toggle), ("显示日志", "show_log", app.toggle_log_panel),
        )):
            group, _ = self.help.beside(switches, ttk.Checkbutton, key, text=text, variable=v[key], command=command)
            group.grid(row=i//2, column=i%2, sticky="w", padx=(0, px(24)), pady=px(2))
        group, self.suspect_check = self.help.beside(
            switches, ttk.Checkbutton, "hide_suspect_harmony", text="去除疑似和声",
            variable=v["hide_suspect_harmony"], command=app.on_hide_suspect_harmony)
        group.grid(row=2, column=0, columnspan=2, sticky="w", pady=px(2))
        ttk.Label(switches, textvariable=app.suspect_status, style="Hint.TLabel", wraplength=px(550)).grid(
            row=3, column=0, columnspan=2, sticky="w", padx=(px(21), 0))
        ttk.Separator(pane).pack(fill="x", pady=(px(3), px(12)))
        for line in ("初始显示 30 秒；滚轮放大最短 10 秒，拖动松手约 2 秒后恢复跟随。",
                     "刷新 1–200 ms，只影响画面；测音时间轴不变。",
                     "演唱难度只参考原调主旋律；男女分别计分，按显示分数直接分级。"):
            ttk.Label(pane, text=line, style="Hint.TLabel").pack(anchor="w", pady=px(3))
        self.rating_legend = ttk.Label(pane, text=RATING_LEGEND, style="Hint.TLabel", wraplength=px(564))
        self.rating_legend.pack(anchor="w", pady=(px(2), 0))
