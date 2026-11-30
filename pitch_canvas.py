# -*- coding: utf-8 -*-
"""音高画布：预览、播放高亮、跟随翻页和缩放平移。"""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
import tkinter as tk
from tkinter import font as tkfont

from config import DEFAULTS, NOTE_NAMES, px
from pitch_display import JUMP_ST, STYLES, display_track, pixel_median
from pitch_file import FRAME_SEC
from pitch_scenery import AmbientScene
from pitch_theme import BACKDROPS, PALETTES, glow_png
from player_ui import GRADE_GOLD
from song_overview import prepare_track


INITIAL_VIEW_SEC = 30.0
MIN_ZOOM_SEC = 10.0
EDIT_ZOOM_SEC = 0.6
DRAG_GRACE_SEC = 2.0
TRACE_WIDTH = 1.4
BOX_TOOLS = ("erase_lead", "erase_harmony", "swap")


@dataclass
class _Trace:
    times: np.ndarray
    points: np.ndarray
    role: str
    mark: int | None = None
    complete: bool = False


class PitchCanvas(tk.Canvas):
    # 标题栏的曲目图例在浅色主界面上；图内颜色取当前主题。
    C_CURVE = "#2563eb"
    C_HARMONY = "#dc2626"

    def __init__(self, parent, on_seek=None, on_view=None, theme=DEFAULTS["plot_theme"], *, on_edit=None, **kw):
        self.theme = theme if theme in PALETTES else DEFAULTS["plot_theme"]
        self.palette = PALETTES[self.theme]
        kw.setdefault("bg", self.palette.bg)
        super().__init__(parent, highlightthickness=1, highlightbackground=self.palette.border,
                         bd=0, cursor="crosshair", **kw)
        self._backdrop = None
        self._backdrop_key = None
        self._backdrop_id = None
        self.ambient = AmbientScene(self)
        self.song_overview = None
        self._trace_key_y = None
        self._title_font = tkfont.Font(root=self, family="Microsoft YaHei UI", size=-px(13), weight="bold")
        self._overview_font = tkfont.Font(root=self, family="Microsoft YaHei UI", size=-px(11))
        self._rating_font = tkfont.Font(root=self, family="Microsoft YaHei UI", size=-px(11), weight="bold", slant="italic")
        self._tip_images = {}
        self._meteor_items = {}
        self.on_seek = on_seek
        self.on_view = on_view
        self.on_edit = on_edit
        self._edit_tool = self._edit_tracks = None
        self._edit_xy = []
        self.times = np.zeros(0)
        self.midi = np.zeros(0)
        self.harmony = np.zeros(0)
        self.display_style = DEFAULTS["curve_style"]
        self._note_ms = None
        self._prepared_tracks = None
        self._authored_tracks = (None, None)
        self._visible_tracks = (True, True)
        self._curves = (self.midi, self.harmony)
        self.duration = 0.0
        self.x0, self.x1 = 0.0, INITIAL_VIEW_SEC
        self.y0, self.y1 = 48.0, 72.0
        self.playhead = None
        self.reveal_t = 0.0          # None = 取消区分，整条用普通曲线样式
        self.preview_ahead = True
        self._traces = []
        self._painted_t = None
        self.auto_follow = True
        self.follow_mode = "翻页"     # 翻页：撞到右边界整页跳回左侧；实时：竖线固定在视野中部
        self.frame_dt = 0.010        # 主循环刷新间隔（秒），由播放器按设置写入
        self._ph_id = None
        self._press = None
        self._moved = False
        self._last_follow = 0.0
        self._follow_resume_at = 0.0
        self._user_y_view = False

        self.bind("<Configure>", self._on_resize)
        self.bind("<MouseWheel>", self._on_wheel)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_motion)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Double-Button-1>", self._on_double)

    # -- 几何 -------------------------------------------------------------
    def _margins(self):
        return px(61), px(61), px(39), px(27)

    def _plot_box(self):
        ml, mr, mt, mb = self._margins()
        return ml, mt, max(1, self.winfo_width() - ml - mr), max(1, self.winfo_height() - mt - mb)

    def _tx(self, t):
        ml, _mt, w, _h = self._plot_box()
        if self.x1 <= self.x0:
            return ml
        return ml + (t - self.x0) / (self.x1 - self.x0) * w

    def _ty(self, m):
        _ml, mt, _w, h = self._plot_box()
        if self.y1 <= self.y0:
            return mt
        return mt + (self.y1 - m) / (self.y1 - self.y0) * h

    # -- 数据 -------------------------------------------------------------
    def set_song_duration(self, duration):
        """载入新曲目即建立时间窗，不用等第一个测音块。"""
        self.duration = max(0.0, float(duration))
        self.playhead = 0.0 if self.duration else None
        if self.reveal_t is not None:
            self.reveal_t = 0.0
        self.reset_view()

    def set_data(self, times, midi, duration, reveal_from=0.0, harmony=None, *, minimum_ms=None, prepared=None):
        self.times = np.asarray(times, dtype=float)
        self.midi = np.asarray(midi, dtype=float)
        self.harmony = np.zeros(0) if harmony is None else np.asarray(harmony, dtype=float)
        self._note_ms, self._prepared_tracks = minimum_ms, prepared
        self._authored_tracks = (None, None)
        self.duration = max(0.0, float(duration))
        self.reveal_t = None if reveal_from is None else float(reveal_from)
        self.playhead = 0.0 if reveal_from is None else float(reveal_from)
        self._prepare_curves()
        self.reset_view()

    def init_data(self, total_frames, duration, frame_sec=0.01, reveal_from=0.0, has_harmony=False, *, minimum_ms=None):
        """先建立整条时间轴（NaN 曲线），随后逐块填充。"""
        self.times = np.arange(int(total_frames), dtype=float) * float(frame_sec)
        self.midi = np.full(int(total_frames), np.nan, dtype=float)
        self.harmony = np.full(int(total_frames), np.nan, dtype=float) if has_harmony else np.zeros(0)
        self._note_ms, self._prepared_tracks = minimum_ms, None
        self._authored_tracks = (None, None)
        previous = self.duration
        self.duration = max(0.0, float(duration))
        self.reveal_t = None if reveal_from is None else float(reveal_from)
        self.playhead = 0.0 if reveal_from is None else float(reveal_from)
        if self.duration == previous and self.duration > 0:
            self.refresh_display()  # 保留第一个测音块到达前已经缩放或拖动的视野
        else:
            self._prepare_curves()
            self.reset_view()

    def append_chunk(self, start_frame, midi_chunk, harmony_chunk=None):
        """填入已算好的一块，再重画一次。"""
        start = int(start_frame)
        n = min(len(midi_chunk), max(0, len(self.midi) - start))
        if n <= 0:
            return
        self.midi[start:start + n] = midi_chunk[:n]
        if harmony_chunk is not None:
            self.harmony[start:start + n] = harmony_chunk[:n]
        self._prepared_tracks = None
        self.refresh_display()

    def clear(self):
        self.times = np.zeros(0)
        self.midi = np.zeros(0)
        self.harmony = np.zeros(0)
        self._note_ms, self._prepared_tracks = None, None
        self._authored_tracks = (None, None)
        self._curves = (self.midi, self.harmony)
        self.redraw()

    def set_display_style(self, style):
        if style in STYLES and self.display_style != style:
            self.display_style = style
            self.refresh_display()

    def set_note_tracks(self, minimum_ms, prepared=None, *, authored=None):
        self._note_ms, self._prepared_tracks = minimum_ms, prepared
        if authored is not None:
            self._authored_tracks = authored
        if self.midi.size:
            self.refresh_display()

    def set_editing(self, tool, tracks=None):
        if tool == self._edit_tool and tracks is self._edit_tracks:
            return
        changed_view = tracks is not self._edit_tracks
        self.cancel_edit_gesture()
        self._press = None
        self._edit_tool, self._edit_tracks = tool, tracks
        self.configure(cursor="crosshair")
        if changed_view:
            self.refresh_display()

    def cancel_edit_gesture(self):
        if not self._edit_xy:
            return False
        self._edit_xy.clear()
        self.delete("edit-guide")
        return True

    @property
    def lead_visible(self):
        return self._visible_tracks[0]

    def set_track_visibility(self, lead, harmony):
        visible = (bool(lead), bool(harmony))
        if visible == self._visible_tracks:
            return
        self._visible_tracks = visible
        if not self._user_y_view:
            self._fit_y()
        self.redraw()

    def set_song_overview(self, overview):
        if overview is None and self.song_overview is None:
            return
        self.song_overview = overview
        if self.winfo_width() >= px(80):
            ml, mt, w, _ = self._plot_box()
            self._draw_heading(ml, mt, w)

    def set_theme(self, theme):
        if theme not in PALETTES or theme == self.theme:
            return
        self.theme, self.palette = theme, PALETTES[theme]
        self._tip_images.clear()
        self.configure(bg=self.palette.bg, highlightbackground=self.palette.border)
        self.redraw()

    def _prepare_curves(self):
        if self._edit_tracks is not None:
            a, b = self._edit_tracks
            self._curves = (a, b if b is not None else np.zeros(0))
            return
        step = (self.times[-1] - self.times[0]) / (len(self.times) - 1) if len(self.times) > 1 else 0.01
        raw = self.midi, self.harmony
        if self._note_ms is None:
            def view(track, authored):
                display = display_track(track, self.display_style, step)
                return np.where(authored, track, display) if authored is not None else display
            self._curves = tuple(view(track, authored) for track, authored in zip(raw, self._authored_tracks))
        else:
            if self._prepared_tracks is None:
                self._prepared_tracks = tuple(prepare_track(track, self._note_ms, guard_low=i == 0, frame_sec=step)
                                              for i, track in enumerate(raw))
            self._curves = tuple(p.view(track, self.display_style, step) for p, track in zip(self._prepared_tracks, raw))

    def refresh_display(self):
        """数据或显示模式变了才更新绘图数组；平时滚动/缩放只绘制。"""
        self._prepare_curves()
        if not self._user_y_view and self._edit_tool is None:
            self._fit_y()
        self.redraw()

    def _fit_y(self):
        shown = [v[(v >= 12) & (v <= 108)] for v, visible in zip(self._curves, self._visible_tracks) if visible]
        valid = np.concatenate(shown) if shown else np.empty(0)
        if valid.size:
            lo = float(np.floor(valid.min())) - 1
            hi = float(np.ceil(valid.max())) + 1
        else:
            lo, hi = 48.0, 72.0
        if hi - lo < 12:
            mid = (hi + lo) / 2
            lo, hi = mid - 6, mid + 6
        self.y0, self.y1 = max(12.0, lo), min(108.0, hi)

    def reset_view(self, *, full=False):
        self.cancel_edit_gesture()
        duration = self.duration or INITIAL_VIEW_SEC
        self.x0, self.x1 = 0.0, duration if full else min(duration, INITIAL_VIEW_SEC)
        self._user_y_view = False
        self._fit_y()
        self._follow_resume_at = 0.0
        self._last_follow = 0.0
        self.redraw()
        self._notify_view()

    def set_view(self, x0, x1, y0=None, y1=None):
        if not self.duration:
            return
        self.cancel_edit_gesture()
        span = min(self.duration, max(0.2, x1 - x0))
        self.x0 = max(0.0, min(x0, self.duration - span))
        self.x1 = self.x0 + span
        if y0 is not None and y1 is not None:
            ys = max(2.0, min(y1 - y0, 60.0))
            new_y0 = max(12.0, min(y0, 108.0 - ys))
            if (new_y0, new_y0 + ys) != (self.y0, self.y1):
                self._user_y_view = True
                self.y0, self.y1 = new_y0, new_y0 + ys
        self._last_follow = 0.0
        self.redraw()
        self._notify_view()

    def _notify_view(self):
        if self.on_view:
            self.on_view()

    def set_reveal(self, t, force=False):
        """更新播放高亮，不重复生成未播放的曲线；t=None 时统一样式。"""
        new = None if t is None else max(0.0, float(t))
        changed = (self.reveal_t is None) != (new is None)
        self.reveal_t = new
        if self._edit_tool is not None:
            return
        if force or changed:
            self._draw_curve()
            if changed:
                self._draw_key()
        elif new is not None and (self._painted_t is None or new != self._painted_t):
            shown = lambda v: max(self.x0, min(v, self.x1))
            if (self._painted_t is None or self.winfo_width() < 200 or
                    abs(self._tx(shown(new)) - self._tx(shown(self._painted_t))) >= 0.55 or
                    (self.x0 <= new <= self.x1) != (self.x0 <= self._painted_t <= self.x1)):
                self._paint_played()

    def set_preview(self, flag):
        if self.preview_ahead != bool(flag):
            self.preview_ahead = bool(flag)
            self._draw_curve()
            self._draw_key()

    def set_playhead(self, t):
        self.playhead = None if t is None else float(t)
        self._draw_playhead()

    def set_follow(self, flag):
        self.auto_follow = bool(flag)
        self._follow_resume_at = 0.0
        if self.auto_follow and self.playhead is not None:
            self._ensure_visible(self.playhead)

    def set_follow_mode(self, mode):
        """翻页 / 实时。切换后立刻按新规则重排一次视图。"""
        mode = "实时" if str(mode).startswith("实时") else "翻页"
        if mode == self.follow_mode:
            return
        self.follow_mode = mode
        self._last_follow = 0.0
        if self.auto_follow and self.playhead is not None:
            self._ensure_visible(self.playhead)

    def set_frame_dt(self, ms):
        """把主循环间隔告诉画布，用于跟随节流。"""
        try:
            self.frame_dt = max(0.001, float(ms) / 1000.0)
        except (TypeError, ValueError):
            self.frame_dt = 0.010

    def _ensure_visible(self, t):
        self._follow_resume_at = 0.0
        span = self.x1 - self.x0
        if span >= self.duration - 0.05:
            return
        if t < self.x0 or t > self.x1:
            if self.follow_mode == "翻页":
                x0 = max(0.0, min(t, self.duration - span))
            else:
                x0 = max(0.0, min(t - span * 0.45, self.duration - span))
            self.set_view(x0, x0 + span)

    def follow(self, t):
        """播放中调用：按当前模式推进视图。返回 True 表示视图变了（曲线要重画）。"""
        if self._edit_tool is not None or not self.auto_follow or self._press is not None or not self.duration or t is None:
            return False
        span = self.x1 - self.x0
        if span >= self.duration - 0.05:
            return False
        now = time.perf_counter()
        if now < self._follow_resume_at or now - self._last_follow < self.frame_dt * 0.6:
            return False
        self._last_follow = now
        outside = t < self.x0 or t >= self.x1
        if self.follow_mode == "翻页":
            # 拖到播放头前面同样要能回到它；页内则保持手选的范围。
            if not outside:
                return False
            target = max(0.0, min(t, self.duration - span))
        else:
            # 实时：视图左端跟着播放头走，让它稳定在视野 45% 处。
            target = max(0.0, min(t - span * 0.45, self.duration - span))
            if not outside:
                target = max(self.x0, target)
        if abs(target - self.x0) < (1e-8 if outside else span * 0.0008):
            return False
        self.x0, self.x1 = target, target + span
        self._redraw_xgrid()
        return True

    def _redraw_xgrid(self):
        ml, mt, w, h = self._plot_box()
        self.delete("xgrid")
        self._draw_xgrid(ml, mt, w, h)

    def refresh_curve(self):
        self._draw_curve()

    # -- 绘制 -------------------------------------------------------------
    def redraw(self):
        # 缩放、拖动或新测音块只重绘图表，背景贴图和正在飞行的装饰照旧。
        self.delete("!backdrop&&!ambient")
        self._traces.clear()
        self._meteor_items.clear()
        self._painted_t = self._ph_id = None
        ml, mt, w, h = self._plot_box()
        W, H = self.winfo_width(), self.winfo_height()
        if W < 40 or H < 40:
            self.ambient.layout(None, W, H, px(100) / 100.0)
            return
        self._draw_chrome(W, H, ml, mt, w)
        self._draw_grid(ml, mt, w, h)
        if self.times.size == 0:
            hint = "音高曲线尚未就绪" if self.duration else "选择音频后自动分析，音高曲线会显示在这里"
            self.create_text(W / 2, H / 2, text=hint,
                             fill=self.palette.text, font=("Microsoft YaHei UI", -px(11)))
        else:
            self._draw_curve()
        self.create_rectangle(ml, mt, ml + w, mt + h, outline=self.palette.border, width=1)
        self._draw_playhead()

    def _draw_chrome(self, W, H, ml, mt, w):
        p = self.palette
        scale = px(100) / 100.0
        generate = BACKDROPS.get(self.theme)
        if generate:
            key = (self.theme, W, H, scale)
            if self._backdrop_key != key:
                self._backdrop = tk.PhotoImage(master=self, data=generate(W, H, scale), format="ppm")
                self._backdrop_key = key
                if self._backdrop_id is None:
                    self._backdrop_id = self.create_image(0, 0, anchor="nw", image=self._backdrop, tags=("backdrop",))
                else:
                    self.itemconfigure(self._backdrop_id, image=self._backdrop)
        else:
            self.delete("backdrop")
            self._backdrop = self._backdrop_key = self._backdrop_id = None
        self.ambient.layout(self.theme, W, H, scale)
        self._draw_heading(ml, mt, w)

    def _draw_heading(self, ml, mt, w):
        self.delete("pitch-heading")
        p = self.palette
        title = "音高轨迹", p.title, self._title_font, "plot-title"
        x, y = ml + px(9), mt * .48
        right, gap = self.winfo_width() - px(12), px(14)

        def width(items):
            return sum(f.measure(text) for text, _, f, _ in items) + gap*(len(items)-1)

        def draw(items, x0, y0):
            for value, color, face, tag in items:
                self.create_text(x0, y0, text=value, anchor="w", fill=color, font=face, tags=("pitch-heading", tag))
                x0 += face.measure(value) + gap

        rows = [((title,), x, y)]
        if summary := self.song_overview:
            f = self._overview_font
            lead = summary.lead.range_text if summary.lead is not None else "未检出"
            harmony = summary.harmony.range_text if summary.harmony is not None else "未检出"
            ranges, compact = [], []
            if self.lead_visible:
                ranges.append((f"主旋律 {lead}", p.melody.line, f, "song-range"))
                compact.append((f"主 {lead}", *ranges[-1][1:]))
            if self._visible_tracks[1]:
                ranges.append((f"和声 {harmony}", p.harmony.line if summary.harmony is not None else p.text, f, "song-range"))
                compact.append((f"和 {harmony}", *ranges[-1][1:]))
            if not self.lead_visible:
                grades = ()
            elif summary.male is not None and summary.female is not None:
                gold = "#885718" if self.theme == "浅色" else GRADE_GOLD
                grades = tuple((f"{label} {score.text}", gold, self._rating_font, "song-rating")
                               for label, score in (("男生", summary.male), ("女生", summary.female)))
            else:
                grades = (("有效音符不足 · 未评分", p.text, f, "song-rating"),)
            all_items = (title, *ranges, *grades)
            if x + width(all_items) <= right:
                rows = [(all_items, x, y)]
            else:
                first = (title, *ranges)
                if x + width(first) > right:
                    x = px(15)
                if x + width(first) > right:
                    first = (title, *compact)
                y = mt * .27 if grades else mt * .48
                rows = [(first, x, y), (grades, x, mt * .73)] if grades else [(first, x, y)]
        self.create_line(x-px(9), y-px(5), x-px(9), y+px(5), fill=p.melody.line, width=px(2),
                         capstyle="round", tags=("pitch-heading",))
        for items, lx, ly in rows:
            draw(items, lx, ly)
        items, lx, ly = rows[-1]
        self._trace_key_y = ly if lx + width(items) + px(9) <= ml + w - px(121) else None
        self._draw_key()

    def _draw_key(self):
        self.delete("trace-key")
        ml, _, w, _ = self._plot_box()
        if w <= px(310) or not self.times.size or self._trace_key_y is None or not any(self._visible_tracks):
            return
        p = self.palette
        ink = p.melody if self.lead_visible else p.harmony
        top, right = self._trace_key_y, ml + w
        items = [("已播放" if self.reveal_t is not None else "音高", ink.line)]
        if self.reveal_t is not None and self.preview_ahead:
            items.append(("预览", ink.preview))
        for j, (label, ink) in enumerate(reversed(items)):
            x = right - px(56 + j * 65)
            self.create_line(x, top, x + px(17), top, fill=ink, width=px(TRACE_WIDTH), capstyle="round", tags=("trace-key",))
            self.create_text(x + px(23), top, text=label, anchor="w", fill=p.text,
                             font=("Microsoft YaHei UI", -px(10)), tags=("trace-key",))

    def _draw_grid(self, ml, mt, w, h):
        p = self.palette
        y0, y1 = self.y0, self.y1
        spacing = h / (y1 - y0)
        note_px = max(px(7), min(px(10), int(spacing) - 1))
        # 音域较宽时错开两侧的字号列，避免依旧按 2/3 个半音跳着省略标注。
        lanes = max(1, min(3, int(np.ceil((note_px + px(2)) / spacing))))
        for m in range(int(np.ceil(y0)), int(np.floor(y1)) + 1):
            y = mt + (y1 - m) * spacing
            is_c = (m % 12 == 0)
            name = NOTE_NAMES[m % 12]
            color = p.octave if is_c else p.minor if "#" in name else p.grid
            self.create_line(ml, y, ml + w, y, fill=color)
            label = f"{name.replace('#', '♯')}{m // 12 - 1}"
            font = ("Segoe UI", -note_px, "bold" if is_c else "normal")
            inset = px(6) + (m % lanes) * px(17)
            text_color = p.title if is_c else p.text
            self.create_text(ml - inset, y, text=label, anchor="e", fill=text_color, font=font, tags=("note-left",))
            self.create_text(ml + w + inset, y, text=label, anchor="w", fill=text_color, font=font, tags=("note-right",))
        self._draw_xgrid(ml, mt, w, h)

    def _draw_xgrid(self, ml, mt, w, h):
        """纵向时间网格单独一层：跟随滚动时只重画这一层。"""
        x0, x1 = self.x0, self.x1
        tstep = 300
        for cand in (0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300):
            if (x1 - x0) / cand <= 14:
                tstep = cand
                break
        t = np.ceil(x0 / tstep) * tstep
        while t <= x1 + 1e-9:
            x = self._tx(t)
            self.create_line(x, mt, x, mt + h, fill=self.palette.minor, width=1,
                             tags=("xgrid",))
            self.create_text(x, mt + h + px(9), text=self._fmt_time(t, tstep),
                             fill=self.palette.text, font=("Segoe UI", -px(9)),
                             tags=("xgrid",))
            t += tstep
        try:
            self.tag_lower("xgrid", "curve")
        except tk.TclError:
            pass

    def _draw_curve(self):
        # 必须先清掉旧曲线：视图滚动后旧曲线仍停在原屏幕位置，叠加会变成满屏交叉线
        self.delete("curve")
        self._traces.clear()
        self._painted_t = None
        n = self.times.size
        editing = self._edit_tool is not None
        revealed = None if editing else self.reveal_t
        if revealed is None or n == 0:
            self.delete("meteor")
            self._meteor_items.clear()
        if n == 0 or self.x1 <= self.x0:
            return
        ml, mt, w, h = self._plot_box()
        x0, x1 = self.x0, self.x1
        # 只取视野附近的帧：放大后每帧的工作量跟「可见帧数」成正比，而不是跟整曲长度成正比
        t_first = float(self.times[0])
        step = (float(self.times[-1]) - t_first) / (n - 1) if n > 1 else 0.01
        if step <= 0:
            step = 0.01
        i0 = max(0, int((x0 - t_first) / step) - 2)
        i1 = min(n, int((x1 - t_first) / step) + 3)
        if i1 <= i0:
            self.itemconfigure("meteor", state="hidden")
            return
        times = self.times[i0:i1]
        xs = (times - x0) / (x1 - x0) * w + ml
        visible = (xs >= ml - 1) & (xs <= ml + w + 1)
        for role, midi, show, authored in zip(("melody", "harmony"), self._curves, self._visible_tracks, self._authored_tracks):
            if (show or editing) and midi.size:
                manual = authored[i0:i1] if authored is not None else None
                self._traces.extend(self._series(times, xs, midi[i0:i1], visible, mt, h, role, manual))
        if revealed is None or self.preview_ahead:
            phase = "plain" if revealed is None else "preview"
            for trace in self._traces:
                self._stroke(trace.role, trace.points, phase)
        if revealed is not None:
            self._paint_played()
        elif self._ph_id:
            self.tag_raise(self._ph_id)

    def _series(self, times, xs, midi, visible, mt, h, role, authored=None):
        y0, y1 = self.y0, self.y1
        ys = (y1 - midi) / (y1 - y0) * h + mt
        valid = np.flatnonzero(visible & np.isfinite(midi) & (ys >= mt) & (ys <= mt + h))
        if not valid.size:
            return
        # 缺失帧始终留空；平滑/趋势避免在明显的突变之间画斜桥。缩小时先分段再按像素抽稀。
        gaps = (np.diff(valid) > 1) | (np.diff(times[valid]) > 0.06)
        raw_visible = self._edit_tool is not None or self.display_style == "原始"
        if not raw_visible:
            jumps = np.abs(np.diff(midi[valid])) >= JUMP_ST
            if authored is not None:
                m = authored[valid]
                jumps &= ~(m[:-1] & m[1:])
            gaps |= jumps
        cuts = np.flatnonzero(gaps) + 1
        for group in np.split(valid, cuts):
            if group.size == 1 and not raw_visible and (authored is None or not authored[group[0]]):
                continue
            x, y = xs[group], ys[group]
            t = times[group]
            if valid.size > 4000 and group.size > 1:
                xx, y = pixel_median(x, y)
                t = t[np.searchsorted(x, xx)]
                x = xx
            yield _Trace(t, np.column_stack((x, y)), role)

    def _stroke(self, role, points, phase, item=None):
        # 预览／已播放只改变颜色，不在整段线上画粗线或光晕。
        ink = self.palette.melody if role == "melody" else self.palette.harmony
        color = ink.preview if phase == "preview" else ink.line
        width, tags = px(TRACE_WIDTH), ("curve", role, phase)
        is_dot = len(points) == 1
        if is_dot:
            x, y = points[0]
            r = max(1.0, width / 2)
            coords = (x - r, y - r, x + r, y + r)
        else:
            coords = points.ravel().tolist()
        if item is not None and self.type(item) == ("oval" if is_dot else "line"):
            self.coords(item, *coords)
            return item
        if item is not None:
            self.delete(item)
        if is_dot:
            return self.create_oval(*coords, fill=color, outline="", tags=tags)
        return self.create_line(*coords, fill=color, width=width, capstyle="round", joinstyle="round", tags=tags)

    def _paint_played(self):
        t = self._painted_t = self.reveal_t
        active = {}
        for trace in self._traces:
            times, points = trace.times, trace.points
            if len(times) > 1 and times[0] <= t <= times[-1] and self.x0 <= t <= self.x1:
                active[trace.role] = trace
            if t >= times[-1]:
                if not trace.complete:
                    trace.mark = self._stroke(trace.role, points, "played", trace.mark)
                    trace.complete = True
            elif t < times[0]:
                if trace.mark is not None:
                    self.delete(trace.mark)
                    trace.mark, trace.complete = None, False
            else:
                n = int(np.searchsorted(times, t, side="right"))
                # 只在同一已画线段内把亮线端点推进到播放头；不在两个音或停顿之间补线。
                f = (t - times[n - 1]) / (times[n] - times[n - 1])
                piece = points[:n]
                if f > 1e-9:
                    piece = np.vstack((piece, points[n - 1] + f * (points[n] - points[n - 1])))
                trace.mark = self._stroke(trace.role, piece, "played", trace.mark)
                trace.complete = False
        if self._ph_id:
            self.tag_raise(self._ph_id)
        self._paint_meteors(active, t)

    def _paint_meteors(self, active, t):
        tail = min(2.2, (self.x1 - self.x0) * px(57) / self._plot_box()[2])
        for role, ink in (("melody", self.palette.melody), ("harmony", self.palette.harmony)):
            trace = active.get(role)
            items = self._meteor_items.get(role)
            tag = f"meteor-{role}"
            if trace is None:
                if items:
                    self.itemconfigure(tag, state="hidden")
                continue
            times, points = trace.times, trace.points
            tip = [np.interp(t, times, points[:, k]) for k in (0, 1)]
            upto = np.searchsorted(times, t, side="left")
            coords = []
            # 三层叠加，尾部较细较淡，靠近播放头渐亮。每层只沿当前连续音符画。
            for portion in (1.0, 0.57, 0.23):
                start = max(times[0], t - tail * portion)
                begun = np.searchsorted(times, start, side="right")
                first = [np.interp(start, times, points[:, k]) for k in (0, 1)]
                coords.append(np.vstack((first, points[begun:upto], tip)).ravel().tolist())
            coords.append(tip)
            if not items:
                tags = ("meteor", tag)
                lines = [self.create_line(*c, fill=col, width=px(w), joinstyle="round", capstyle="round", tags=tags)
                         for c, col, w in zip(coords[:3], ink.trail, (TRACE_WIDTH, 2.0, 2.8))]
                photo = self._tip_images.get(role)
                if photo is None:
                    png = glow_png(px(51) | 1, ink.line, ink.tip)
                    photo = self._tip_images[role] = tk.PhotoImage(master=self, data=png, format="png")
                dot = self.create_image(*tip, image=photo, tags=(*tags, "tip-glow"))
                self._meteor_items[role] = [*lines, dot]
            else:
                for item, c in zip(items, coords):
                    self.coords(item, *c)
                self.itemconfigure(tag, state="normal")
        if active:
            self.tag_raise("meteor")
            self.tag_raise("tip-glow")

    def _fmt_time(self, t, step):
        if t >= 60 or step >= 60:
            m, s = divmod(int(round(t)), 60)
            return f"{m}:{s:02d}"
        return f"{t:.0f}s" if step >= 1 else f"{t:.1f}s"

    def _draw_playhead(self):
        """竖线只在同一图元上改坐标，不反复删除重建——高刷新率下这一步省得最多。"""
        show = (self.playhead is not None and self.duration > 0
                and self.x0 - 0.01 <= self.playhead <= self.x1 + 0.01)
        if not show:
            if self._ph_id:
                self.delete(self._ph_id)
                self._ph_id = None
            return
        ml, mt, _w, h = self._plot_box()
        x = self._tx(self.playhead)
        if self._ph_id:
            try:
                self.coords(self._ph_id, x, mt, x, mt + h)
                return
            except tk.TclError:
                self._ph_id = None
        self._ph_id = self.create_line(x, mt, x, mt + h, fill=self.palette.head,
                                       width=max(1, px(1.3)), tags=("playhead",))
        self.tag_raise("meteor")

    # -- 交互 -------------------------------------------------------------
    def _on_resize(self, _event):
        self.cancel_edit_gesture()
        self.redraw()

    def _edit_point(self, event, *, clamp=False):
        ml, mt, w, h = self._plot_box()
        if not (self.times.size and self.duration and w > 1 and h > 1):
            return None
        if not clamp and not (ml <= event.x <= ml+w and mt <= event.y <= mt+h):
            return None
        return max(ml, min(ml+w, event.x)), max(mt, min(mt+h, event.y))

    def _draw_edit_guide(self):
        self.delete("edit-guide")
        a, b = self._edit_xy[0], self._edit_xy[-1]
        ink = self.palette.harmony if self._edit_tool.endswith("harmony") else self.palette.melody
        if self._edit_tool in BOX_TOOLS:
            color = self.palette.head if self._edit_tool == "swap" else ink.line
            self.create_rectangle(min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]),
                                  outline=color, width=px(1.3), dash=(5, 3), tags="edit-guide")
            return
        if len(self._edit_xy) > 1:
            self.create_line(*[v for pt in self._edit_xy for v in pt], fill=ink.line, width=px(2), tags="edit-guide")
        else:
            self.create_oval(b[0]-2, b[1]-2, b[0]+2, b[1]+2, outline=ink.line, tags="edit-guide")

    def _finish_edit_gesture(self, event):
        if not self._edit_xy:
            return
        ml, mt, w, h = self._plot_box()
        end = self._edit_point(event, clamp=True)
        if end is not None and end != self._edit_xy[-1]:
            self._edit_xy.append(end)
        if self._edit_tool in BOX_TOOLS:
            a, b = self._edit_xy[0], self._edit_xy[-1]
            if a[0] == b[0] or a[1] == b[1]:
                self.cancel_edit_gesture()
                return
        frame_per_px = (self.x1 - self.x0) / (w * FRAME_SEC)
        midi_per_px = (self.y1 - self.y0) / h
        points = [(self.x0 / FRAME_SEC + (x-ml)*frame_per_px, self.y1 - (y-mt)*midi_per_px)
                  for x, y in self._edit_xy]
        self.cancel_edit_gesture()
        if self.on_edit is not None:
            self.on_edit(self._edit_tool, points)

    def _on_wheel(self, event):
        if not self.duration or self._edit_xy:
            return "break"
        ml, mt, w, h = self._plot_box()
        # 普通滚轮收放时间轴，Shift+滚轮仍只缩放音高轴。
        if event.state & 0x0001:
            if not (mt <= event.y <= mt + h):
                return "break"
            anchor = self.y1 - (event.y - mt) / h * (self.y1 - self.y0)
            factor = 0.82 if event.delta > 0 else 1 / 0.82
            new_span = max(2.0, min((self.y1 - self.y0) * factor, 60.0))
            ratio = (self.y1 - anchor) / (self.y1 - self.y0)
            y1 = anchor + new_span * ratio
            self.set_view(self.x0, self.x1, y1 - new_span, y1)
        else:
            if not (ml <= event.x <= ml + w):
                return "break"
            anchor = self.x0 + (event.x - ml) / w * (self.x1 - self.x0)
            factor = 0.82 if event.delta > 0 else 1 / 0.82
            span = self.x1 - self.x0
            minimum = EDIT_ZOOM_SEC if self._edit_tool is not None else MIN_ZOOM_SEC
            new_span = min(self.duration, max(minimum, span * factor))
            if abs(new_span - span) < 1e-8:
                return "break"
            ratio = (anchor - self.x0) / max(1e-6, span)
            x0 = anchor - new_span * ratio
            self.set_view(x0, x0 + new_span)
        return "break"

    def _on_press(self, event):
        if self._edit_tool not in (None, "pan"):
            point = self._edit_point(event)
            if point is not None:
                self.focus_set()
                self._edit_xy = [point]
                self._draw_edit_guide()
            return "break"
        self._press = (event.x, event.y, self.x0, self.x1, self.y0, self.y1)
        self._moved = False
        self.configure(cursor="fleur")

    def _on_motion(self, event):
        if self._edit_tool not in (None, "pan"):
            if self._edit_xy:
                point = self._edit_point(event, clamp=True)
                if point is not None and point != self._edit_xy[-1]:
                    if self._edit_tool in BOX_TOOLS and len(self._edit_xy) == 2:
                        self._edit_xy[-1] = point
                    else:
                        self._edit_xy.append(point)
                    self._draw_edit_guide()
            return "break"
        if not self._press or not self.duration:
            return
        px0, py0, vx0, vx1, vy0, vy1 = self._press
        dx, dy = event.x - px0, event.y - py0
        if abs(dx) > 2 or abs(dy) > 2:
            self._moved = True
        if not self._moved:
            return
        ml, mt, w, h = self._plot_box()
        dt = -dx / w * (vx1 - vx0)
        dm = dy / max(1, h) * (vy1 - vy0)
        self.set_view(vx0 + dt, vx1 + dt, vy0 + dm, vy1 + dm)

    def _on_release(self, event):
        if self._edit_tool not in (None, "pan"):
            self._finish_edit_gesture(event)
            return "break"
        self.configure(cursor="crosshair")
        if not self._press:
            return
        moved = self._moved
        self._press = None
        if moved:
            self._follow_resume_at = time.perf_counter() + DRAG_GRACE_SEC
            return
        if not self.duration:
            return
        ml, _mt, w, _h = self._plot_box()
        if ml <= event.x <= ml + w:
            t = self.x0 + (event.x - ml) / w * (self.x1 - self.x0)
            if self.on_seek:
                self.on_seek(max(0.0, min(t, self.duration)))

    def _on_double(self, event):
        if self._edit_tool not in (None, "pan"):
            return self._on_press(event)
        self._press = None
        self.configure(cursor="crosshair")
        self.reset_view()
        return "break"
