"""Display utilities for crisp High-DPI OpenCV windows on Windows."""

from __future__ import annotations

import ctypes
import sys


def enable_high_dpi() -> None:
    """Enable Per-Monitor DPI Awareness on Windows to prevent blurry GUI scaling."""
    if sys.platform != "win32":
        return
    # 1. Per-Monitor V2 (Windows 10 1703+)
    try:
        user32 = ctypes.windll.user32
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetProcessDpiAwarenessContext.restype = ctypes.c_bool
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except Exception:
        pass
    # 2. Per-Monitor V1 (Windows 8.1+)
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except Exception:
        pass
    # 3. Legacy System DPI Aware
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass
