# -*- coding: utf-8 -*-
"""无控制台入口：用 pythonw.exe 运行，双击不弹黑窗。"""
import os
import sys
import traceback

BASE = os.path.dirname(os.path.abspath(__file__))
if BASE not in sys.path:
    sys.path.insert(0, BASE)
# pythonw 没有标准错误流；关闭第三方分离器的终端进度条。
os.environ.setdefault("TQDM_DISABLE", "1")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

try:
    from pitch_player import main
    main()
except Exception:
    if os.environ.get("PLAYER_SMOKE"):
        raise SystemExit(1)
    try:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("启动失败", traceback.format_exc()[-1800:])
        root.destroy()
    except Exception:
        pass
    raise SystemExit(1)
