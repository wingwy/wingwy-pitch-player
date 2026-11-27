# -*- coding: utf-8 -*-
"""Compact, selectable distribution of the lead or harmony's voiced time."""
from __future__ import annotations

from math import ceil
import tkinter as tk
from tkinter import font as tkfont

from config import px
from pitch_theme import PALETTES
from player_ui import font
from song_overview import note_name


class PitchDistribution(tk.Canvas):
    def __init__(self, parent, theme):
        self.palette = PALETTES[theme]
        super().__init__(parent, width=1, height=px(74), bg=self.palette.bg, bd=0,
                         highlightthickness=1, highlightbackground=self.palette.border)
        self.summary = None
        self._bins = None
        self._hover_note = None
        self.caption_font = tkfont.Font(root=self, font=font(10, "bold"))
        self.axis_font = tkfont.Font(root=self, font=font(9, family="Segoe UI"))
        self.track = tk.StringVar(master=self, value="lead")
        self.selector = tk.Frame(self, bd=0, highlightthickness=0)
        self.track_buttons = {}
        for role, text in (("lead", "主旋律"), ("harmony", "和声")):
            button = tk.Radiobutton(self.selector, text=text, variable=self.track, value=role, indicatoron=False,
                                    command=self._draw, font=self.caption_font, relief="flat", offrelief="flat",
                                    overrelief="flat", bd=0, padx=px(7), pady=px(1), highlightthickness=1,
                                    takefocus=True, cursor="hand2")
            button.pack(side="left", padx=(px(2), 0))
            button.bind("<Return>", self._invoke_track)
            self.track_buttons[role] = button
        self.bind("<Configure>", self._draw)
        self.bind("<Motion>", self._motion)
        self.bind("<Leave>", self._leave)

    def set_overview(self, summary):
        old, had_summary = self.stats, self.summary is not None
        self.summary = summary
        if had_summary and summary is not None and old == self.stats:
            return
        self._draw()

    @property
    def stats(self):
        return getattr(self.summary, self.track.get()) if self.summary is not None else None

    @staticmethod
    def _invoke_track(event):
        event.widget.invoke()
        return "break"

    def set_theme(self, theme):
        self.palette = PALETTES[theme]
        self.configure(bg=self.palette.bg, highlightbackground=self.palette.border)
        self._draw()

    def _draw(self, _event=None):
        self.delete("all")
        self._bins = self._hover_note = None
        w, h = self.winfo_width(), self.winfo_height()
        if self.summary is None or w < px(84) or h < px(38):
            self.selector.place_forget()
            return
        p = self.palette
        active = self.track.get()
        ink = p.melody if active == "lead" else p.harmony
        self.selector.configure(bg=p.bg)
        for role, button in self.track_buttons.items():
            color = (p.melody if role == "lead" else p.harmony).line
            button.configure(bg=p.minor if role == active else p.bg, fg=color if role == active else p.text,
                             selectcolor=p.minor, activebackground=p.grid, activeforeground=color,
                             highlightbackground=p.bg, highlightcolor=p.octave)
        self.selector.place(relx=1.0, x=-px(7), y=px(2), anchor="ne")
        if w >= px(177):
            self.create_text(px(9), px(11), text="音符时长占比", anchor="w", fill=p.title,
                             font=self.caption_font, tags=("distribution-caption",))
        stats = self.stats
        if stats is None:
            label = self.track_buttons[active].cget("text")
            self.create_text(w/2, h*.65, text=f"未检出可统计的{label}音符", fill=p.text, font=self.caption_font,
                             tags=("distribution-empty",))
            return
        low, high = stats.lowest, stats.highest
        peak = max(stats.counts) / stats.voiced
        ceiling = next(tick for tick in (.05, .10, .20, .30, .50, .75, 1.) if peak <= tick)
        left, right = px(36), w - px(13)
        top, base = px(27), h - px(16)
        spacing = (right - left) / (high - low + 1)
        if base <= top or spacing <= 0:
            return
        self._bins = low, high, left, right, top, base, spacing
        for y, label in ((top, f"{ceiling:.0%}"), (base, "0%")):
            self.create_line(left, y, right, y, fill=p.grid, tags=("distribution-grid",))
            self.create_text(left-px(5), y, text=label, anchor="e", fill=p.text, font=self.axis_font)
        width = min(px(13), spacing*.63)
        step = (base - top) / 6
        gap = min(px(2), step*.35)
        for note in range(low, high + 1):
            fraction = stats.fraction(note)
            if fraction == 0.:
                continue
            x = left + (note - low + .5) * spacing
            fill_top = base - (base - top) * fraction / ceiling
            for segment in range(6):
                bottom = base - segment*step
                block_top = max(top, bottom-step+gap)
                # Faint unfilled slots keep the six-step scale legible on both dark themes.
                self.create_rectangle(x-width/2, block_top, x+width/2, bottom, fill=p.minor, width=0,
                                      tags=("distribution-track",))
                if fill_top < bottom:
                    self.create_rectangle(x-width/2, max(block_top, fill_top), x+width/2, bottom,
                                          fill=ink.line, width=0, tags=("distribution-line", f"note-{note}"))
        gap = max(self.axis_font.measure(note_name(k)) for k in (low, high)) + px(7)
        stride = max(1, ceil(gap / spacing))
        labels = list(range(low, high + 1, stride))
        if labels[-1] != high and spacing*(high - low) >= gap:
            if spacing * (high - labels[-1]) < gap:
                labels.pop()
            labels.append(high)
        # Keep endpoint labels inside the chart while all pulses retain their true semitone positions.
        last_right = 0
        for note in labels:
            label = note_name(note)
            half = self.axis_font.measure(label) / 2
            x = max(left + half, min(right - half, left + (note - low + .5) * spacing))
            if x-half >= last_right:
                self.create_text(x, base+px(8), text=label, fill=p.text, font=self.axis_font,
                                 tags=("distribution-note-label",))
                last_right = x+half+px(3)

    def _motion(self, event):
        if self._bins is None:
            return
        low, high, left, right, top, base, step = self._bins
        if not (left <= event.x < right and top-px(5) <= event.y <= base+px(5)):
            self._leave()
            return
        note = min(high, low + int((event.x-left) / step))
        if note == self._hover_note:
            return
        self._hover_note = note
        self.delete("distribution-hover")
        self.itemconfigure("distribution-caption", state="hidden")
        share = self.stats.fraction(note)
        percentage = "<0.1%" if 0 < share < .001 else f"{share:.1%}"
        text = f"{note_name(note)}  ·  {percentage}"
        self.create_text(px(9), px(11), text=text, anchor="w", fill=self.palette.title,
                         font=self.caption_font, tags=("distribution-hover",))
        x = left + (note-low+.5) * step
        item = self.create_line(x, top, x, base, fill=self.palette.octave, tags=("distribution-hover",))
        if self.find_withtag("distribution-track"):
            self.tag_lower(item, "distribution-track")

    def _leave(self, _event=None):
        if self._hover_note is not None:
            self._hover_note = None
            self.delete("distribution-hover")
            self.itemconfigure("distribution-caption", state="normal")
