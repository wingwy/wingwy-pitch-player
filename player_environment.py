# -*- coding: utf-8 -*-
"""Settings tab for environment checks and optional portable installation."""
from __future__ import annotations

from pathlib import Path
import subprocess
import threading
import tkinter as tk
from tkinter import messagebox, ttk
import webbrowser

from config import DATA_ROOT, px
from player_ui import CYAN, FIELD, MUTED, TEXT, VIOLET, font
from runtime_env import ALL_MODULES, NVIDIA_URL, NO_CONSOLE, PROFILES, brief, install, probe
from runtime_paths import EXE_ENV, active_python, console_python, private_base
import os

NAMES = {
    'python': 'Python', 'core': '基础界面 / 音频包', 'ffmpeg': 'FFmpeg（MP3 / M4A）', 'transpose': '实时移调',
    'pyin': 'pYIN 快速粗测', 'driver': 'NVIDIA 驱动', 'torch': 'PyTorch / torchaudio', 'cuda': 'PyTorch CUDA 推理',
    'separator': '人声分离组件', 'rmvpe': 'RMVPE 权重', 'crepe': 'CREPE Full 权重', 'fcpe': 'FCPE 权重',
    'mdx_models': '去背景模型', 'roformer': '两阶段分离模型',
}


class RuntimeTasks:
    def __init__(self, app):
        self.app, self.panel = app, None
        self.base = private_base(DATA_ROOT)
        self.state = None
        self.message = '点击「检测」检查当前环境。'
        self.running = ''
        self.cancel = threading.Event()
        self.stop_checks = threading.Event()
        self.lines = []

    def start(self, profile=None):
        if self.running:
            return
        self.cancel.clear()
        self.running = 'install' if profile else 'probe'
        self.lines = []
        self.message = '正在下载与安装…' if profile else '正在检测…'
        self.refresh_panel()

        def run():
            try:
                if profile:
                    result = install(profile, lambda text: self.app.post(self.log, text), self.cancel)
                else:
                    selected = active_python(DATA_ROOT, self.base) if self.base else None
                    result = probe(selected, stopping=self.stop_checks)
                self.app.post(self.finish, result, None)
            except Exception as exc:
                self.app.post(self.finish, None, exc)
        threading.Thread(target=run, daemon=False, name='pitch-environment').start()

    def log(self, text):
        self.lines.append(text)
        if len(self.lines) > 150:
            del self.lines[:-125]
        if self.panel is not None:
            self.panel.write_log(text)

    def finish(self, state, error):
        was_install = self.running == 'install'
        self.running = ''
        if state is not None:
            self.state = state
        if error is not None:
            self.message = '安装未完成；保留已验证文件。' if was_install else '检测失败。'
            self.log(str(error))
            self.app._log(f'[运行环境] {brief(error)}')
        else:
            if self.needs_restart():
                self.message = '组件已就绪，请重启启用。'
            else:
                self.message = '安装完成。' if was_install else '检测完成，可按需要安装组件。'
            if state and state.get('install_note'):
                self.message += state['install_note']
        if error is None or not was_install:
            self.app._runtime_checked(state)
        self.refresh_panel()
        if error is not None and was_install:
            self.start_refresh()

    def start_refresh(self):
        # Refresh the checkmarks even after a partially successful install, keeping the log.
        def run():
            try:
                chosen = active_python(DATA_ROOT, self.base) if self.base else None
                result = probe(chosen, stopping=self.stop_checks)
            except Exception:
                return
            self.app.post(self._show_after_failure, result)
        threading.Thread(target=run, daemon=False, name='pitch-environment-refresh').start()

    def _show_after_failure(self, state):
        if not self.running:
            self.state = state
            self.app._runtime_checked(state)
            self.refresh_panel()

    def needs_restart(self):
        if not self.base:
            return False
        current = console_python().resolve()
        return active_python(DATA_ROOT, self.base).resolve() != current

    def refresh_panel(self):
        if self.panel is not None:
            self.panel.refresh()

    def restart(self):
        launcher = Path(os.environ.get(EXE_ENV, ''))
        if not launcher.is_file() or not self.base or self.running:
            return
        if not messagebox.askyesno('重启音高播放器', '重启后启用新装的 Python 组件，正在播放的音乐会停止。现在重启？', parent=self.app.root):
            return
        try:
            args = ['--data-dir', str(DATA_ROOT)] if DATA_ROOT != launcher.resolve().parent else []
            subprocess.Popen([str(launcher), *args], creationflags=NO_CONSOLE)
        except OSError as exc:
            messagebox.showerror('不能重启', str(exc), parent=self.app.root)
            return
        self.app.on_close()


class RuntimePanel(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        task = app._runtime_tasks
        self.task = task
        task.panel = self
        self.bind('<Destroy>', self._detach, add='+')
        top = ttk.Frame(self)
        top.pack(fill='x', pady=(0,px(6)))
        ttk.Label(top, text='运行环境', style='Heading.TLabel').pack(side='left')
        self.check = ttk.Button(top, text='重新检测', command=task.start)
        self.check.pack(side='right')
        ttk.Label(self, text='本页自动检测；确认安装后，才开始下载组件。',
                  style='Muted.TLabel', wraplength=px(510)).pack(anchor='w', pady=(0, px(7)))
        body = ttk.Frame(self)
        body.pack(fill='both', expand=True)
        self.table = ttk.Treeview(body, columns=('status','name','info'), show='headings', height=8, selectmode='none')
        for key, title, width in (('status','状态',61), ('name','组件',139), ('info','检测结果',260)):
            self.table.heading(key, text=title)
            self.table.column(key, width=px(width), stretch=key=='info', anchor='center' if key=='status' else 'w')
        sb = ttk.Scrollbar(body, orient='vertical', command=self.table.yview)
        self.table.configure(yscrollcommand=sb.set)
        sb.pack(side='right', fill='y')
        self.table.pack(fill='both', expand=True, side='left')
        self.table.tag_configure('ok',foreground=CYAN)
        self.table.tag_configure('todo',foreground=MUTED)
        for key, name in NAMES.items():
            self.table.insert('', 'end', iid=key, values=('—',name,'尚未检测'))
        row = ttk.Frame(self)
        row.pack(fill='x', pady=(px(8),px(3)))
        self.profile = ttk.Combobox(row, state='readonly', values=tuple(name for name, _ in PROFILES.values()), width=23)
        self.profile.current(0)
        self.profile.pack(side='left', fill='x', expand=True)
        self.profile.bind('<<ComboboxSelected>>', lambda _e: self.profile_note())
        self.download = ttk.Button(row, text='安装模块', style='Accent.TButton', command=self.confirm)
        self.download.pack(side='left', padx=px(6))
        self.download_all = ttk.Button(row, text='安装所有模块', style='Accent.TButton', command=lambda: self.confirm('all'))
        self.download_all.pack(side='left')
        row2 = ttk.Frame(self)
        row2.pack(fill='x', pady=(0, px(4)))
        self.notice = ttk.Label(row2, text='', style='Hint.TLabel', wraplength=px(280))
        self.notice.pack(side='left', expand=True, fill='x')
        self.restart = ttk.Button(row2, text='重启启用', command=task.restart)
        self.restart.pack(side='right')
        self.driver = ttk.Button(row2, text='NVIDIA 驱动官网', style='Ghost.TButton', command=lambda: webbrowser.open(NVIDIA_URL))
        self.driver.pack(side='right',padx=px(4))
        self.cancel = ttk.Button(row2, text='取消安装', command=self.stop)
        self.cancel.pack(side='right')
        self.note = ttk.Label(self, text='', style='Hint.TLabel', wraplength=px(550), justify='left')
        self.note.pack(anchor='w',pady=(0,px(4)))
        self.logbox = tk.Text(self, height=3, width=37, bg=FIELD, fg=TEXT, font=font(10), bd=0,
                              highlightthickness=1, highlightbackground='#283958', state='disabled', wrap='word', padx=px(5), pady=px(3))
        self.logbox.pack(fill='x')
        self.profile_note()
        for line in task.lines:
            self.write_log(line)
        self.refresh()

    def _detach(self, event):
        if event.widget is self and self.task.panel is self:
            self.task.panel = None

    def profile_note(self):
        if self.task.base:
            self.note.configure(text=PROFILES[self.get_profile()][1])
        else:
            self.note.configure(text=PROFILES[self.get_profile()][1]+' 从 PitchPlayer.exe 启动可安装组件。')

    def get_profile(self):
        i = self.profile.current()
        return tuple(PROFILES)[i] if i >= 0 else 'playback'

    def show(self):
        if not self.task.running and self.task.state is None:
            self.task.start()

    def confirm(self, profile=None):
        if not self.task.base or self.task.running:
            return
        p = profile or self.get_profile()
        name, detail = ('安装所有模块', ALL_MODULES) if p == 'all' else PROFILES[p]
        if messagebox.askyesno('安装运行环境', f'{name}\n\n{detail}\n\n安装目录：\n{DATA_ROOT}\n\n'
                               '下载缓存：.\\downloads\n工具与权重：.\\tools、.\\models\n'
                               'Python / CUDA 运行库：.\\runtime、.\\python-addons\n\n'
                               '显卡驱动仍由系统管理。继续？', parent=self):
            self.logbox.configure(state='normal')
            self.logbox.delete('1.0','end')
            self.logbox.configure(state='disabled')
            self.task.start(p)

    def stop(self):
        self.task.cancel.set()
        self.notice.configure(text='正在取消（等待当前网络读取返回）…')
        self.cancel.state(['disabled'])

    def refresh(self):
        task = self.task
        rows = task.state['rows'] if task.state else {}
        for key, name in NAMES.items():
            item = rows.get(key)
            if item:
                ok = item['ok']
                self.table.item(key, values=('✓' if ok else '未就绪',name,item['detail']), tags=('ok' if ok else 'todo',))
        self.notice.configure(text=task.message)
        self.check.state(['disabled' if task.running else '!disabled'])
        can_install = bool(task.base) and not task.running
        for button in (self.download, self.download_all):
            button.state(['!disabled' if can_install else 'disabled'])
        self.profile.state(['disabled' if task.running == 'install' else '!disabled'])
        self.cancel.state(['!disabled' if task.running == 'install' and not task.cancel.is_set() else 'disabled'])
        self.restart.state(['!disabled' if task.needs_restart() and not task.running else 'disabled'])

    def write_log(self, text):
        self.logbox.configure(state='normal')
        self.logbox.insert('end',text+'\n')
        if int(self.logbox.index('end-1c').split('.')[0]) > 160:
            self.logbox.delete('1.0','30.0')
        self.logbox.see('end')
        self.logbox.configure(state='disabled')
