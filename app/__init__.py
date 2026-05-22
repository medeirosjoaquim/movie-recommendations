import ctypes
import ctypes.util
import os

_ALREADY_LOADED = False


def _ensure_openblas():
    global _ALREADY_LOADED
    if _ALREADY_LOADED:
        return
    _ALREADY_LOADED = True

    if ctypes.util.find_library("cblas") is not None:
        return

    candidates = [
        "/usr/lib/x86_64-linux-gnu/libopenblas.so",
        "/usr/lib/libopenblas.so",
        "/usr/local/lib/libopenblas.so",
    ]
    for path in candidates:
        if os.path.exists(path):
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            return


_ensure_openblas()
