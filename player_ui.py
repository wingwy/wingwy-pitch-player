# -*- coding: utf-8 -*-
"""Shared midnight theme, original icons, and player sliders (no external assets)."""
from __future__ import annotations

import os
import tkinter as tk
from tkinter import font as tkfont, ttk

from PIL import Image, ImageDraw, ImageFilter, ImageTk

from config import px
from pitch_theme import sky_ppm

BG = "#090e1c"
PANEL = "#101a2d"
DOCK = "#111a30"
FIELD = "#0b1426"
SURFACE = "#192740"
EDGE = "#283958"
TEXT = "#edf3ff"
MUTED = "#acbbd4"
DIM = "#8b9dbd"
DISABLED = "#697d9f"
CYAN = "#88dcff"
VIOLET = "#c1abff"
RED = "#ff7777"
ICE = "#dcf4ff"
GRADE_GOLD = "#ebc27e"
FAMILY = "Microsoft YaHei UI" if os.name == "nt" else "Helvetica"


def font(size=11, weight="normal", family=FAMILY):
    return family, -px(size), weight


def caption(win):
    """Keep system window controls, but opt the Windows caption into dark mode."""
    if os.name == "nt":
        import ctypes as c
        from ctypes import wintypes as w
        hwnd = c.windll.user32.GetAncestor
        hwnd.argtypes = (w.HWND, w.UINT)
        hwnd.restype = w.HWND
        top = hwnd(win.winfo_id(), 2)
        if top:
            for attr, value in ((20, 1), (35, 0x1c0e09), (36, 0xfff3ed)):
                arg = c.c_int(value)
                c.windll.dwmapi.DwmSetWindowAttribute(w.HWND(top), attr, c.byref(arg), c.sizeof(arg))


def handle_caption(win):
    win.bind("<Map>", lambda e: caption(win) if e.widget == win else None, add="+")


def orbital_art(size):
    """Same mark for the in-app artwork, title bar and executable icon."""
    k = 4
    a = Image.new("RGBA", (size*k, size*k))
    p = ImageDraw.Draw(a)

    def c(values):
        return tuple(round(x * size*k/48) for x in values)

    line = max(k, round(size*k/48))
    p.rounded_rectangle(c((0, 0, 47.9, 47.9)), radius=c((11,))[0], fill="#1e2850", outline="#5f5293", width=line)
    p.ellipse(c((8, 9, 40, 39)), fill="#302c61", outline="#8475c6", width=line)
    p.arc(c((4, 14, 44, 35)), 12, 207, fill="#a78df8", width=line)
    for x, r, col in ((15, 4, "#a395ff"), (21, 9, "#ede5ff"), (27, 12, "#a8dcff"), (33, 5, CYAN)):
        p.rounded_rectangle(c((x-1.4, 24-r, x+1.4, 24+r)), radius=line, fill=col)
    p.ellipse(c((34, 9, 38, 13)), fill="#eff6ff")
    return a.resize((size, size), Image.Resampling.LANCZOS)


class SpaceSkin:
    def __init__(self, root):
        self.root, self.images = root, {}
        root.configure(bg=BG)
        handle_caption(root)
        s = self.style = ttk.Style(root)
        s.theme_use("clam")  # system Vista elements cannot be recolored reliably
        root.option_add("*Font", font(12))
        root.option_add("*TCombobox*Listbox.background", FIELD)
        root.option_add("*TCombobox*Listbox.foreground", TEXT)
        root.option_add("*TCombobox*Listbox.selectBackground", "#342e61")
        root.option_add("*TCombobox*Listbox.selectForeground", TEXT)
        root.option_add("*TCombobox*Listbox.highlightThickness", 0)
        s.configure(".", background=PANEL, foreground=TEXT, bordercolor=EDGE,
                    darkcolor=PANEL, lightcolor=PANEL, troughcolor=FIELD, font=font(12),
                    selectbackground="#362f63", selectforeground=TEXT, insertcolor=TEXT)
        s.configure("TFrame", background=PANEL)
        s.configure("Shell.TFrame", background=BG)
        s.configure("Dock.TFrame", background=DOCK)
        s.configure("Space.TPanedwindow", background=BG, sashwidth=px(5), sashrelief="flat")
        s.configure("TSeparator", background=EDGE)
        s.configure("TLabel", background=PANEL, foreground=TEXT)
        s.configure("Hint.TLabel", foreground=DIM, font=font(11))
        s.configure("Muted.TLabel", foreground=MUTED, font=font(12))
        s.map("Muted.TLabel", background=[("disabled", PANEL)], foreground=[("disabled", DISABLED)])
        s.configure("Section.TLabel", font=font(13, "bold"))
        s.configure("Heading.TLabel", font=font(17, "bold"))
        s.configure("Badge.TLabel", background="#202b4a", foreground="#d7caff", font=font(11, "bold"),
                    padding=(px(9), px(4)))
        s.configure("Status.TLabel", background=BG, foreground=CYAN, font=font(11))
        s.configure("Shell.TLabel", background=BG, foreground=DIM, font=font(11))
        s.configure("Dock.TLabel", background=DOCK, foreground=MUTED, font=font(11))
        s.configure("Now.TLabel", background=DOCK, foreground=TEXT, font=font(15, "bold"))
        s.configure("Clock.TLabel", background=DOCK, foreground=MUTED, font=font(11, family="Segoe UI"))
        s.configure("Gain.TLabel", foreground=CYAN, font=font(11, "bold", "Segoe UI"))
        self._button("TButton", SURFACE, "#253752", EDGE, TEXT, 7, (10, 6))
        self._button("Accent.TButton", "#2e2856", "#392c5e", "#514077", "#eee3ff", 8, (11, 6))
        self._button("Ghost.TButton", PANEL, "#18283d", PANEL, MUTED, 7, (8, 5))
        self._button("Edit.TButton", PANEL, "#18283d", PANEL, MUTED, 5, (5, 3), side=23)
        self._button("Edit.Selected.TButton", "#2e2856", "#392c5e", "#514077", "#eee3ff", 5, (5, 3), side=23)
        for name in ("Edit.TButton", "Edit.Selected.TButton"):
            s.configure(name, font=font(11))
        self._button("Shell.TButton", SURFACE, "#253752", EDGE, TEXT, 7, (10, 6), underlay=BG)
        self._button("Shell.Accent.TButton", "#2e2856", "#392c5e", "#514077", "#eee3ff", 8, (11, 6), underlay=BG)
        self._button("Close.TButton", "#222f48", "#2c405c", "#405676", TEXT, 6, (12, 9), underlay=BG, side=24)
        self._button("Library.TButton", "#18263b", "#273b55", "#2a3f5a", TEXT, 5, (8, 8), side=24)
        self._button("Library.ShuffleOn.TButton", "#2e2856", "#392c5e", "#65538c", VIOLET, 5, (8, 8), side=24)
        self._button("Library.Update.TButton", "#20364e", "#29475c", CYAN, ICE, 5, (8, 8), side=24, glow=True)
        self._button("Order.TButton", SURFACE, "#253752", EDGE, TEXT, 6, (6, 5), side=26)
        self._button("Order.Selected.TButton", "#1c3650", "#27465c", CYAN, ICE, 6, (6, 5), side=26, glow=True)
        self._button("Header.TButton", "#1b2a48", "#2b3b60", "#364869", TEXT, 7, (10, 6), underlay="#111e37")
        self._button("Header.Alert.TButton", "#1d3451", "#2b4665", "#496581", ICE, 7, (10, 6), underlay="#111e37")
        self._button("Dock.Accent.TButton", "#2e2856", "#392c5e", "#514077", "#eee3ff", 8, (11, 6), underlay=DOCK)
        self._button("Transport.TButton", DOCK, "#202943", DOCK, TEXT, 12, (9, 7), underlay=DOCK, side=37)
        self._button("Play.TButton", VIOLET, "#d9c6ff", "#d7c5ff", BG, 20, (12, 12), underlay=DOCK, side=52)
        for name in ("TCheckbutton", "TRadiobutton"):
            s.configure(name, background=PANEL, focuscolor=EDGE, padding=(0, px(4)),
                        indicatorbackground=FIELD, indicatormargin=(0, 0, px(6), 0), indicatorforeground=BG)
            s.map(name, background=[("active", PANEL)], foreground=[("disabled", DISABLED), ("selected", CYAN)],
                  indicatorbackground=[("selected", CYAN), ("active", SURFACE), ("!selected", FIELD)])
        self._choice_indicator("Radio")
        self._choice_indicator("Check")
        for name, color in (("Lead.TCheckbutton", CYAN), ("Harmony.TCheckbutton", RED)):
            s.configure(name, font=font(11), foreground=color)
            s.map(name, foreground=[("disabled", DISABLED), ("selected", color), ("!selected", DIM)])
        for name in ("TEntry", "TSpinbox", "TCombobox"):
            s.configure(name, fieldbackground=FIELD, background=SURFACE, foreground=TEXT, relief="flat",
                        padding=(px(6), px(4)), arrowcolor=MUTED, arrowsize=px(12), bordercolor=EDGE)
            s.map(name, fieldbackground=[("disabled", PANEL), ("readonly", FIELD)],
                  foreground=[("disabled", DISABLED), ("readonly", TEXT)],
                  bordercolor=[("focus", CYAN)], arrowcolor=[("active", CYAN)])
        s.configure("Treeview", background=PANEL, fieldbackground=PANEL, borderwidth=0, rowheight=px(36),
                    foreground=TEXT, padding=0, font=font(12))
        s.map("Treeview", background=[("selected", "#342e5a")], foreground=[("selected", "#f3e8ff")])
        s.configure("Treeview.Heading", background="#14213a", foreground=MUTED,
                    padding=(px(4), px(7)), relief="flat", font=font(11, "bold"))
        s.map("Treeview.Heading", background=[("active", SURFACE)])
        s.configure("Vertical.TScrollbar", background="#263951", darkcolor=PANEL, lightcolor=PANEL,
                    arrowcolor=MUTED, troughcolor=PANEL, bordercolor=PANEL, relief="flat", arrowsize=px(9))
        s.map("Vertical.TScrollbar", background=[("active", "#405a7d")])
        s.configure("Space.TNotebook", background=BG, bordercolor=BG, borderwidth=0, tabmargins=(0, 0, 0, px(4)))
        tab = "Space.TNotebook.Tab"
        padding = (px(16), px(8), px(16), px(8))
        s.configure(tab, background=PANEL, foreground=MUTED, padding=padding,
                    bordercolor=EDGE, lightcolor=EDGE, darkcolor=EDGE, focuscolor="#8170b8", font=font(12, "bold"))
        # clam 给选中页签另设了 6 4 6 2 和浅色边框；显式覆盖两个状态。
        s.map(tab, padding=[("selected", padding), ("!selected", padding)],
              lightcolor=[("selected", "#6f5e99"), ("!selected", EDGE)],
              background=[("selected", "#2f2855"), ("active", SURFACE)], foreground=[("selected", "#efe4ff")])

    def _choice_indicator(self, kind):
        size, k = px(16), 4
        square = kind == "Check"

        def icon(ring, center=None):
            n = size*k
            p = Image.new("RGBA", (n, n))
            draw = ImageDraw.Draw(p)
            margin = .045*n
            bounds = (margin, margin, n-margin-1, n-margin-1)
            width = max(k, round(.07*n))
            if square:
                draw.rounded_rectangle(bounds, radius=.15*n, outline=ring, fill=FIELD, width=width)
                if center:
                    draw.line(((.24*n, .51*n), (.43*n, .70*n), (.77*n, .31*n)),
                              fill=center, width=max(k, round(.12*n)), joint="curve")
            else:
                draw.ellipse(bounds, outline=ring, fill=FIELD, width=width)
            if center and not square:
                # A visible light disk, not just a colored outline.
                d = .23*n
                draw.ellipse((d, d, n-d-1, n-d-1), fill=center)
                d = .43*n
                draw.ellipse((d, d, n-d-1, n-d-1), fill="#edfdff")
            padded = Image.new("RGBA", (size+px(8), size))
            padded.paste(p.resize((size, size), Image.Resampling.LANCZOS))
            return ImageTk.PhotoImage(padded, master=self.root)

        images = (icon("#8294b4"), icon(CYAN, ICE if square else "#8ce9ff"), icon("#506180"), icon(CYAN),
                  icon("#506180", DISABLED))
        name = f"Nebula.{kind}.indicator"
        self.images[name] = images
        if name not in self.style.element_names():
            self.style.element_create(name, "image", images[0], ("disabled", "selected", images[4]), ("disabled", images[2]),
                                      ("selected", images[1]), ("active", images[3]), sticky="")
        widget = kind + "button"
        self.style.configure("T"+widget, indicatorsize=size)
        self.style.layout("T"+widget, [(f"{widget}.padding", {"sticky": "nswe", "children": [
            (name, {"side": "left", "sticky": ""}),
            (f"{widget}.focus", {"side": "left", "sticky": "", "children": [(f"{widget}.label", {"sticky": "nswe"})]})
        ]})])

    def _button(self, style, bg, over, border, text, radius, pad, *, underlay=PANEL, side=30, glow=False):
        size, inset = px(side), px(5)

        def tile(fill, outline, strength=0, light=VIOLET):
            k, edge = 4, inset*4
            dims = (size*k, size*k)
            bounds = (edge, edge, dims[0]-edge-1, dims[1]-edge-1)
            if strength:
                mask = Image.new("L", dims)
                ImageDraw.Draw(mask).rounded_rectangle(bounds, radius=px(radius)*k, fill=strength)
                image = Image.new("RGBA", dims, light)
                image.putalpha(mask.filter(ImageFilter.GaussianBlur(px(2.1)*k)))
            else:
                image = Image.new("RGBA", dims)
            ImageDraw.Draw(image).rounded_rectangle(bounds, radius=px(radius)*k,
                                                    fill=fill, outline=outline, width=max(1, k-1))
            return ImageTk.PhotoImage(image.resize((size, size), Image.Resampling.LANCZOS), master=self.root)
        imgs = (tile(bg, border, 185 if glow else 0, CYAN), tile(over, CYAN, 188, CYAN), tile(PANEL, EDGE),
                tile(over, "#cbb6ff", 170), tile(bg, CYAN, 92, CYAN))
        self.images[style] = imgs
        name = "Nebula." + style + ".background"
        if name not in self.style.element_names():
            self.style.element_create(name, "image", imgs[0], ("disabled", imgs[2]), ("pressed", imgs[1]),
                                      ("active", imgs[3]), ("focus", imgs[4]),
                                      border=min(px(radius) + inset, size//2-1), padding=0, sticky="nsew")
        self.style.layout(style, [(name, {"sticky": "nswe", "children": [
            ("Button.padding", {"sticky": "nswe", "children": [("Button.label", {"sticky": "nswe"})]})]})])
        self.style.configure(style, background=underlay, foreground=text,
                             padding=tuple(px(p) for p in pad), font=font(12, "bold"))
        # Tk 先填不透明底色再画图像。不要让原生 active 背景从半透明圆角漏出来。
        self.style.map(style, background=[("disabled", underlay), ("!disabled", underlay)],
                       foreground=[("disabled", DISABLED)])

    def artwork(self, side=42):
        key = ("orbital", side)
        if key not in self.images:
            self.images[key] = ImageTk.PhotoImage(orbital_art(px(side)), master=self.root)
        return self.images[key]

    def icon(self, kind, color=TEXT, size=17):
        key = kind, color, size
        if key not in self.images:
            n = px(size)
            grid = 96
            a = Image.new("RGBA", (grid, grid))
            p = ImageDraw.Draw(a)
            def poly(points): p.polygon([(4*x, 4*y) for x, y in points], fill=color)
            def line(points): p.line([(4*x, 4*y) for x, y in points], fill=color, width=7, joint="curve")
            def rect(x, y, w, h): p.rounded_rectangle((4*x, 4*y, 4*(x+w), 4*(y+h)), radius=3, fill=color)
            if kind == "play": poly([(7, 4), (20, 12), (7, 20)])
            elif kind == "pause":
                rect(6, 4, 4, 16); rect(14, 4, 4, 16)
            elif kind == "stop": rect(6, 6, 12, 12)
            elif kind == "prev":
                poly([(17, 4), (6, 12), (17, 20)]); rect(4, 4, 2, 16)
            elif kind == "next":
                poly([(7, 4), (18, 12), (7, 20)]); rect(18, 4, 2, 16)
            elif kind == "volume":
                poly([(3, 9), (7, 9), (12, 5), (12, 19), (7, 15), (3, 15)])
                p.arc((22, 21, 72, 75), -50, 50, fill=color, width=6)
                p.arc((12, 12, 85, 84), -49, 49, fill=color, width=6)
            elif kind == "settings":
                for y, x in ((5, 8), (12, 15), (19, 11)):
                    line([(3, y), (21, y)]); rect(x-2, y-2, 4, 4)
            elif kind == "eq":
                for x, y in ((5, 10), (12, 6), (19, 15)):
                    line([(x, 3), (x, 21)]); rect(x-2, y-2, 4, 4)
            elif kind == "add":
                line([(4, 12), (20, 12)]); line([(12, 4), (12, 20)])
            elif kind == "file-add":
                line([(13, 21), (5, 21), (5, 3), (13, 3), (18, 8), (18, 11)])
                line([(13, 3), (13, 8), (18, 8)])
                line([(12, 16), (21, 16)]); line([(16.5, 11.5), (16.5, 20.5)])
            elif kind == "cross":
                line([(5, 5), (19, 19)]); line([(19, 5), (5, 19)])
            elif kind == "trash":
                line([(3, 6), (21, 6)]); line([(8, 6), (9, 3), (15, 3), (16, 6)])
                line([(6, 8), (7, 21), (17, 21), (18, 8)])
                line([(10, 10), (10, 17)]); line([(14, 10), (14, 17)])
            elif kind == "open-folder":
                line([(3, 20), (3, 5), (9, 5), (11, 8), (20, 8), (20, 10)])
                line([(3, 20), (7, 11), (23, 11), (19, 20), (3, 20)])
            elif kind == "save":
                line([(4, 3), (17, 3), (21, 7), (21, 21), (4, 21), (4, 3)])
                line([(8, 3), (8, 9), (16, 9), (16, 3)])
                line([(8, 21), (8, 14), (17, 14), (17, 21)])
            elif kind == "shuffle":
                line([(3, 6), (7, 6), (17, 18), (21, 18)]); line([(17, 14), (21, 18), (17, 22)])
                line([(3, 18), (7, 18), (10, 14)]); line([(13, 10), (17, 6), (21, 6)])
                line([(17, 2), (21, 6), (17, 10)])
            elif kind == "refresh":
                p.arc((16, 16, 80, 80), 39, 320, fill=color, width=8)
                line([(20, 3), (20, 10), (13, 10)])
            elif kind == "male":
                p.ellipse((15, 38, 59, 82), outline=color, width=8)
                line([(13, 11), (20, 4)]); line([(13.5, 4), (20, 4), (20, 10.5)])
            elif kind == "female":
                p.ellipse((24, 10, 72, 58), outline=color, width=8)
                line([(12, 14.5), (12, 22)]); line([(7.5, 18.5), (16.5, 18.5)])
            elif kind == "pencil":
                poly([(3, 21), (5, 14), (16, 3), (21, 8), (10, 19)])
            elif kind == "pan":
                line([(3, 12), (21, 12)]); line([(12, 3), (12, 21)])
                line([(6, 9), (3, 12), (6, 15)]); line([(18, 9), (21, 12), (18, 15)])
                line([(9, 6), (12, 3), (15, 6)]); line([(9, 18), (12, 21), (15, 18)])
            elif kind == "eraser":
                line([(3, 14), (12, 4), (21, 11), (13, 21), (10, 21), (3, 15), (3, 14)])
                line([(7.5, 9), (16, 16.5)]); line([(13, 21), (21, 21)])
            elif kind == "swap-box":
                line([(3, 4), (21, 4), (21, 20), (3, 20), (3, 4)])
                line([(6, 9), (17, 9), (15, 7)]); line([(18, 15), (7, 15), (9, 17)])
            elif kind in ("undo", "redo"):
                mirror = (lambda pts: [(24-x, y) for x, y in pts]) if kind == "redo" else (lambda pts: pts)
                line(mirror([(4, 10), (13, 10), (17, 11), (19, 14), (19, 17), (16, 20), (13, 20)]))
                line(mirror([(8, 5), (3, 10), (8, 15)]))
            elif kind == "alert":
                p.ellipse((7, 7, 89, 89), outline=color, width=7)
                rect(11, 6, 2, 7)
                p.ellipse((44, 61, 52, 69), fill=color)
            self.images[key] = ImageTk.PhotoImage(a.resize((n, n), Image.Resampling.LANCZOS), master=self.root)
        return self.images[key]


class GradeTreeview(ttk.Treeview):
    """Tk 8.6 styles whole rows. Paint just the visible grade cells over their native values."""
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._grade_labels = []
        self._grade_redraw = None
        self._last_grade_click = None
        self._double_ms = 500
        if os.name == "nt":
            from ctypes import windll
            self._double_ms = windll.user32.GetDoubleClickTime()
        self._grade_style = ttk.Style(master)
        self._grade_font = tkfont.Font(root=self, family="Segoe UI", size=-px(13), weight="bold", slant="italic")
        for sequence in ("<Configure>", "<<TreeviewSelect>>", "<B1-Motion>", "<ButtonRelease-1>"):
            self.bind(sequence, self.refresh_grade_cells, add="+")

    def refresh_grade_cells(self, _event=None):
        if self._grade_redraw is None:
            self._grade_redraw = self.after_idle(self._draw_grade_cells)

    def _grade_label(self):
        label = tk.Label(self, fg=GRADE_GOLD, bd=0, padx=0, pady=0, font=self._grade_font, takefocus=False)
        for sequence in ("<ButtonPress-1>", "<B1-Motion>", "<ButtonRelease-1>", "<MouseWheel>"):
            label.bind(sequence, lambda event, seq=sequence: self._relay_grade_event(seq, event))
        self._grade_labels.append(label)
        return label

    def _relay_grade_event(self, sequence, event):
        x, y = event.x_root-self.winfo_rootx(), event.y_root-self.winfo_rooty()
        if sequence == "<ButtonPress-1>":
            row = self.identify_row(y)
            last = self._last_grade_click
            self._last_grade_click = (row, event.time, x, y)
            if (row and last and row == last[0] and 0 < event.time-last[1] <= self._double_ms
                    and abs(x-last[2]) <= px(4) and abs(y-last[3]) <= px(4)):
                # Re-injected events need not be recognised by Tk as a native double press.
                self._last_grade_click = None
                self.event_generate("<<GradeCellActivate>>")
                return "break"
        elif sequence in ("<MouseWheel>", "<B1-Motion>"):
            self._last_grade_click = None
        props = dict(x=x, y=y, rootx=event.x_root, rooty=event.y_root, state=event.state, time=event.time)
        if sequence == "<MouseWheel>":
            props["delta"] = event.delta
        self.event_generate(sequence, **props)
        return "break"

    def _draw_grade_cells(self):
        self._grade_redraw = None
        if not self.winfo_ismapped():
            return
        selected = set(self.selection())
        style = self._grade_style
        selected_bg = style.lookup("Treeview", "background", ("selected",))
        normal_bg = style.lookup("Treeview", "background")
        h = self.winfo_height()
        rows = dict.fromkeys(self.identify_row(y) for y in (*range(0, h, px(16)), h-1))
        used = 0
        for iid in rows:
            if not iid or not (grade := self.set(iid, "grade")) or not (bounds := self.bbox(iid, "grade")):
                continue
            x, y, w, row_h = bounds
            width, height = self._grade_font.measure(grade) + px(4), self._grade_font.metrics("linespace")
            if w < width:
                continue
            bg = selected_bg if iid in selected else next((color for tag in self.item(iid, "tags")
                    if (color := self.tag_configure(tag, "background"))), normal_bg)
            label = self._grade_labels[used] if used < len(self._grade_labels) else self._grade_label()
            label.configure(text=grade, bg=bg)
            label.place(x=x+(w-width)//2, y=y+(row_h-height)//2, width=width, height=height)
            used += 1
        for label in self._grade_labels[used:]:
            label.place_forget()


class StarBanner(tk.Canvas):
    def __init__(self, parent, skin, title, subtitle):
        super().__init__(parent, width=1, height=px(64), bg=BG, highlightthickness=0, bd=0)
        self._art = skin.artwork(41)
        self._title, self._subtitle = title, subtitle
        self._size, self._backdrop = None, None
        self._actions = ()
        self.lyric_lines = ("", "")
        self._lyric_fonts = (tkfont.Font(root=self, font=font(17, "bold")),
                             tkfont.Font(root=self, font=font(12)))
        self.bind("<Configure>", self._redraw)

    def set_actions(self, *actions):
        self._actions = actions
        self.layout_actions()

    def layout_actions(self):
        edge = px(15)
        for item in reversed(self._actions):
            item.place(relx=1, x=-edge, rely=.5, anchor="e")
            edge += item.winfo_reqwidth() + px(8)
        self._action_inset = edge
        self._draw_lyrics()

    def set_lyrics(self, current, secondary):
        if (current, secondary) != self.lyric_lines:
            self.lyric_lines = current, secondary
            self._draw_lyrics()

    @staticmethod
    def _ellipsize(text, face, span):
        if face.measure(text) <= span:
            return text
        a, b = 0, len(text)
        while b-a > 1:
            n = (a+b)//2
            if face.measure(text[:n]+"…") <= span:
                a = n
            else:
                b = n
        return text[:a].rstrip()+"…"

    def _draw_lyrics(self):
        self.delete("header-lyrics")
        if not any(self.lyric_lines) or not self._size:
            return
        w, h = self._size
        left, right = px(195), w - self._action_inset - px(4)
        if right - left < px(54):
            return
        x = (left+right)/2
        first, second = self.lyric_lines
        for i, text in enumerate((first, second)):
            if text:
                face = self._lyric_fonts[i]
                y = h/2 + (px(13) if i else -px(10)) if first and second else h/2
                self.create_text(x, y, text=self._ellipsize(text, face, right-left), font=face,
                                 fill=MUTED if i else "#f3f6ff", tags=("header-lyrics", f"lyric-line-{i}"))

    def _redraw(self, event):
        w, h = event.width, event.height
        if w <= 2 or h <= 2:
            return
        size = (w, h)
        if size != self._size:
            self._size = size
            self._backdrop = tk.PhotoImage(master=self, data=sky_ppm(w, h, px(100)/100), format="ppm")
        self.delete("all")
        self.create_image(0, 0, anchor="nw", image=self._backdrop)
        self.create_line(0, h-1, w, h-1, fill=EDGE)
        self.create_image(px(34), h/2, image=self._art)
        self.create_text(px(65), h/2-px(9), text=self._title, anchor="w", fill=TEXT, font=font(20, "bold"))
        self.create_text(px(65), h/2+px(13), text=self._subtitle, anchor="w", fill=MUTED, font=font(11))
        self.layout_actions()


class LineSlider(tk.Canvas):
    """Seek, volume and faders share a proper filled rail and click/drag/keyboard handling."""
    def __init__(self, parent, *, length=160, minimum=0, maximum=1, orient="h", center_fill=False,
                 bg=DOCK, color=VIOLET, step=1., command=None, begin=None, end=None):
        self.vertical = orient == "v"
        dimensions = (px(28), px(length)) if self.vertical else (px(length), px(20))
        super().__init__(parent, width=dimensions[0], height=dimensions[1], bg=bg,
                         highlightthickness=0, bd=0, cursor="hand2", takefocus=True)
        self.minimum, self.maximum, self.value = float(minimum), float(maximum), 0.
        self.center_fill, self.color, self.step = center_fill, color, step
        self.command, self.begin, self.end = command, begin, end
        self._drag, self._hover = False, False
        self.bind("<Configure>", self._draw)
        self.bind("<ButtonPress-1>", self._down)
        self.bind("<B1-Motion>", self._move)
        self.bind("<ButtonRelease-1>", self._up)
        for key, direction in (("<Left>", -1), ("<Right>", 1), ("<Down>", -1), ("<Up>", 1)):
            self.bind(key, lambda e, d=direction: self._nudge(d))
        self.bind("<Enter>", lambda e: self._set_hover(True))
        self.bind("<Leave>", lambda e: self._set_hover(False))
        self.bind("<FocusIn>", self._draw)
        self.bind("<FocusOut>", self._draw)

    def set_maximum(self, value):
        self.maximum = float(value)
        self.set(self.value)
        self._draw()

    def set(self, value, *, notify=False):
        value = max(self.minimum, min(float(value), self.maximum))
        if value == self.value:
            return
        self.value = value
        self._draw()
        if notify and self.command:
            self.command(value)

    def get(self):
        return self.value

    def _span(self):
        first = px(8)
        extent = self.winfo_height() if self.vertical else self.winfo_width()
        return first, max(first+1, extent-first)

    def _point(self, value):
        first, last = self._span()
        ratio = (value-self.minimum) / max(1e-9, self.maximum-self.minimum)
        if self.vertical:
            return self.winfo_width()/2, last-ratio*(last-first)
        return first+ratio*(last-first), self.winfo_height()/2

    def _draw(self, _event=None):
        if self.winfo_width() <= 1 or self.winfo_height() <= 1:
            return
        self.delete("rail")
        p, q = self._point(self.minimum), self._point(self.maximum)
        origin, tip = self._point(0) if self.center_fill else p, self._point(self.value)
        # ttk's dropdown list is a Tcl-only widget; focus_get() tries to find
        # a Python wrapper for it and raises KeyError, aborting the play tick.
        active = self._drag or self._hover or self.tk.call("focus", "-displayof", self._w) == self._w
        self.create_line(*p, *q, fill="#344664", width=px(4), capstyle="round", tags="rail")
        if origin != tip:
            self.create_line(*origin, *tip, fill=self.color, width=px(4), capstyle="round", tags="rail")
        x, y = tip
        r = px(6 if active else 4.7)
        self.create_oval(x-r, y-r, x+r, y+r, fill=TEXT if active else self.color, outline="", tags="rail")

    def _set_hover(self, flag):
        self._hover = flag
        self._draw()

    def _move(self, e):
        if not self._drag:
            return
        lo, hi = self._span()
        ratio = ((hi-e.y) if self.vertical else (e.x-lo))/(hi-lo)
        self.set(self.minimum + ratio*(self.maximum-self.minimum), notify=True)
        return "break"

    def _down(self, e):
        self.focus_set()
        self._drag = True
        if self.begin:
            self.begin()
        return self._move(e)

    def _up(self, e):
        if self._drag:
            self._move(e)
            self._drag = False
            self._draw()
            if self.end:
                self.end()
        return "break"

    def _nudge(self, direction):
        if self.begin:
            self.begin()
        self.set(self.value+direction*self.step, notify=True)
        if self.end:
            self.end()
        return "break"


def dark_notice(parent, title, message):
    win = tk.Toplevel(parent, bg=BG)
    win.title(title)
    win.transient(parent)
    win.resizable(False, False)
    handle_caption(win)
    body = ttk.Frame(win, padding=px(20))
    body.pack(fill="both", expand=True)
    ttk.Label(body, text=title, style="Heading.TLabel").pack(anchor="w")
    ttk.Label(body, text=message, style="Muted.TLabel", wraplength=px(360)).pack(anchor="w", pady=(px(8), px(16)))
    btn = ttk.Button(body, text="确定", style="Accent.TButton", command=win.destroy)
    btn.pack(anchor="e")
    win.bind("<Escape>", lambda _e: win.destroy())
    win.bind("<Return>", lambda _e: win.destroy())
    win.update_idletasks()
    x = parent.winfo_rootx() + (parent.winfo_width()-win.winfo_reqwidth())//2
    y = parent.winfo_rooty() + (parent.winfo_height()-win.winfo_reqheight())//3
    win.geometry(f"+{max(0, x)}+{max(0, y)}")
    win.grab_set()
    btn.focus_set()
    win.wait_window()
