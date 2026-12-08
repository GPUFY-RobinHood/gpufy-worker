"""Apple Silicon GPU details on macOS: Metal device properties via the Objective-C runtime (ctypes, no
compiled helper), GPU core count from IOKit (ioreg). Every value is measured or None plus a reason.

Unified memory is reported as `unifiedMemoryMiB` / `gpuWorkingSetMiB`, never as VRAM.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import platform
import re
import subprocess
import sys
from typing import Optional


def _metal() -> dict:
    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
    metal = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Metal.framework/Metal")
    ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Foundation.framework/Foundation")
    metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    dev = metal.MTLCreateSystemDefaultDevice()
    if not dev:
        raise RuntimeError("MTLCreateSystemDefaultDevice returned nil")

    def send(restype, sel, *args, argtypes=()):
        f = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(("objc_msgSend", objc))
        return f(dev if not args or args[0] is None else args[0], objc.sel_registerName(sel), *args[1:])

    name_obj = send(ctypes.c_void_p, b"name")
    f = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    name = f(name_obj, objc.sel_registerName(b"UTF8String")).decode()
    families = []
    for fam in list(range(1001, 1013)) + list(range(5001, 5004)):  # MTLGPUFamilyApple1.. / Metal3.. (probe; unknown ids answer NO)
        g = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long)(("objc_msgSend", objc))
        if g(dev, objc.sel_registerName(b"supportsFamily:"), fam):
            families.append(fam)
    apple = max((x for x in families if x < 2000), default=None)
    metal_fam = max((x for x in families if x > 5000), default=None)
    return {
        "metalDeviceName": name,
        "hasUnifiedMemory": bool(send(ctypes.c_bool, b"hasUnifiedMemory", None)),
        "gpuWorkingSetMiB": int(send(ctypes.c_uint64, b"recommendedMaxWorkingSetSize", None) // 2**20),
        "maxBufferMiB": int(send(ctypes.c_uint64, b"maxBufferLength", None) // 2**20),
        "appleGpuFamily": f"apple{apple - 1000}" if apple else None,
        "metalFamily": f"metal{metal_fam - 5000 + 2}" if metal_fam else None,
    }


def _ioreg_cores() -> Optional[int]:
    out = subprocess.run(["ioreg", "-rc", "AGXAccelerator", "-d1"], capture_output=True, text=True, timeout=5).stdout
    m = re.search(r'"gpu-core-count"\s*=\s*(\d+)', out)
    return int(m.group(1)) if m else None


def query() -> dict:
    """Apple GPU details; on other platforms every field is None with a reason."""
    info: dict = {"gpuCoreCount": None, "metalDeviceName": None, "hasUnifiedMemory": None, "gpuWorkingSetMiB": None,
                  "maxBufferMiB": None, "appleGpuFamily": None, "metalFamily": None, "unifiedMemoryMiB": None,
                  "macosVersion": None, "unavailable": {}}
    if sys.platform != "darwin":
        info["unavailable"]["all"] = "not macOS"
        return info
    info["macosVersion"] = platform.mac_ver()[0] or None
    try:
        info["unifiedMemoryMiB"] = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout) // 2**20
    except Exception as e:
        info["unavailable"]["unifiedMemoryMiB"] = f"sysctl failed: {type(e).__name__}"
    try:
        info["gpuCoreCount"] = _ioreg_cores()
        if info["gpuCoreCount"] is None:
            info["unavailable"]["gpuCoreCount"] = "AGXAccelerator gpu-core-count not present in IORegistry"
    except Exception as e:
        info["unavailable"]["gpuCoreCount"] = f"ioreg failed: {type(e).__name__}"
    try:
        info.update(_metal())
    except Exception as e:
        info["unavailable"]["metal"] = f"Metal query failed: {type(e).__name__}: {e}"[:200]
    return info


if __name__ == "__main__":
    import json
    print(json.dumps(query(), indent=2))
