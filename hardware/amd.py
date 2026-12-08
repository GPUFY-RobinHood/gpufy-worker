"""AMD adapter.

Linux: amdgpu sysfs (VRAM, temperature, power, busy %).
Windows: VRAM from the display-class registry key (HardwareInformation.qwMemorySize, which unlike
WMI AdapterRAM is not capped at 4 GiB). Live telemetry on Windows needs ADLX, which has no maintained
Python binding, so temperature/power/utilisation are reported as unavailable with that reason.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path
from typing import Optional


def _linux_cards():
    for dev in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
        try:
            if Path(dev, "vendor").read_text().strip() == "0x1002":
                yield Path(dev)
        except OSError:
            continue


def _read(p: Path) -> Optional[str]:
    try:
        return p.read_text().strip()
    except OSError:
        return None


def query(model: str) -> Optional[dict]:
    if sys.platform.startswith("linux"):
        for dev in _linux_cards():
            vram = _read(dev / "mem_info_vram_total")
            return {"vramMiB": int(int(vram) / 2**20) if vram else None,
                    "driver": _read(Path("/sys/module/amdgpu/version")) or "amdgpu",
                    "pciSlot": dev.resolve().name}
        return None
    if sys.platform == "win32":
        try:
            import winreg  # type: ignore
            base = r"SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as root:
                for i in range(64):
                    try:
                        sub = winreg.EnumKey(root, i)
                    except OSError:
                        break
                    try:
                        with winreg.OpenKey(root, sub) as k:
                            desc = winreg.QueryValueEx(k, "DriverDesc")[0]
                            if "radeon" not in desc.lower() and "amd" not in desc.lower():
                                continue
                            mem = winreg.QueryValueEx(k, "HardwareInformation.qwMemorySize")[0]
                            drv = winreg.QueryValueEx(k, "DriverVersion")[0]
                            mem_int = int.from_bytes(mem, "little") if isinstance(mem, bytes) else int(mem)
                            return {"vramMiB": int(mem_int / 2**20), "driver": drv, "pciSlot": sub}
                    except OSError:
                        continue
        except Exception:
            return None
    return None


def telemetry(model: str) -> dict:
    if sys.platform.startswith("linux"):
        for dev in _linux_cards():
            out = {"temperatureC": None, "utilizationPct": None, "powerW": None, "vramUsedMiB": None, "unavailable": {}}
            busy = _read(dev / "gpu_busy_percent")
            out["utilizationPct"] = float(busy) if busy else None
            used = _read(dev / "mem_info_vram_used")
            out["vramUsedMiB"] = int(used) / 2**20 if used else None
            hw = sorted(glob.glob(str(dev / "hwmon" / "hwmon*")))
            if hw:
                t = _read(Path(hw[0], "temp1_input"))
                out["temperatureC"] = int(t) / 1000 if t else None
                pw = _read(Path(hw[0], "power1_average")) or _read(Path(hw[0], "power1_input"))
                out["powerW"] = int(pw) / 1e6 if pw else None
            for k in ("temperatureC", "utilizationPct", "powerW", "vramUsedMiB"):
                if out[k] is None:
                    out["unavailable"][k] = "not exposed by amdgpu sysfs on this system"
            return out
        return {"unavailable": {"*": "no amdgpu device in sysfs"}}
    reason = "AMD live telemetry on Windows requires ADLX (not implemented)" if sys.platform == "win32" else "unsupported OS for AMD telemetry"
    return {"unavailable": {"temperatureC": reason, "utilizationPct": reason, "powerW": reason, "vramUsedMiB": reason}}
