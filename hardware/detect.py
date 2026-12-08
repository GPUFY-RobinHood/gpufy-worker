"""Hardware discovery. Real measurements only; anything unavailable is None plus a reason."""
from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import psutil

from .. import __version__
from . import amd, apple, nvidia


def _machine_id() -> Optional[str]:
    try:
        if sys.platform.startswith("linux"):
            for p in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
                if os.path.exists(p):
                    return Path(p).read_text().strip()
        elif sys.platform == "win32":
            import winreg  # type: ignore
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography") as k:
                return winreg.QueryValueEx(k, "MachineGuid")[0]
        elif sys.platform == "darwin":
            # fixed argv, no shell, no server input
            out = subprocess.run(["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"], capture_output=True, text=True, timeout=5).stdout
            for line in out.splitlines():
                if "IOPlatformUUID" in line:
                    return line.split('"')[-2]
    except Exception:
        return None
    return None


def _cpu_model() -> Optional[str]:
    try:
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5).stdout.strip() or None
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        return platform.processor() or None
    except Exception:
        return None


def detect() -> Tuple[dict, dict, Optional[str], List[dict]]:
    """Returns (hardware_profile, telemetry, fingerprint_digest, all_adapters)."""
    from ..benchmarks.gemm_wgpu import NoGpuError, adapter_index_from_env, list_adapters, select_adapter
    from ..monitoring.telemetry import read_telemetry

    adapters = list_adapters()
    try:
        _, primary, _ = select_adapter()  # same rule (and --adapter override) the executor uses
    except NoGpuError:
        if adapter_index_from_env() is not None:
            raise  # an explicit selection that can't be honoured is an error, never a silent downgrade
        primary = None

    vendor = primary.vendor if primary else "unknown"
    model = primary.name if primary else "No hardware GPU detected"
    vram_mib: Optional[int] = None
    driver: Optional[str] = primary.driver if primary else None
    ids: List[str] = []

    if vendor == "nvidia":
        nv = nvidia.query(model)
        if nv:
            vram_mib, driver = nv.get("vramMiB") or vram_mib, nv.get("driver") or driver
            ids += [nv.get("uuid") or "", nv.get("pciBusId") or ""]
    elif vendor == "amd":
        am = amd.query(model)
        if am:
            vram_mib, driver = am.get("vramMiB") or vram_mib, am.get("driver") or driver
            ids += [am.get("pciSlot") or ""]
    elif vendor == "apple":
        # unified memory is not VRAM: vramMiB stays None; the pool is reported in platformDetails
        vram_mib = None

    if primary:
        ids += [f"{primary.vendor_id:04x}:{primary.device_id:04x}", primary.name]
    mid = _machine_id()
    if mid:
        ids.append(mid)
    # raw identifiers never leave this function; only their sha256 is sent
    fingerprint = "0x" + hashlib.sha256("|".join(ids).encode()).hexdigest() if (mid or len(ids) > 2) else None

    profile = {
        "vendor": vendor,
        "model": model[:120],
        "vramMiB": vram_mib,
        "driverVersion": (driver or None) and str(driver)[:80],
        "backend": primary.backend if primary else "simulated",
        "adapterType": primary.adapter_type if primary else "unknown",
        "os": platform.system().lower()[:40],
        "osVersion": platform.platform()[:120],
        "cpuModel": (_cpu_model() or None) and _cpu_model()[:120],
        "systemRamMiB": int(psutil.virtual_memory().total / 2**20),
        "workerVersion": __version__,
    }
    if vendor == "apple":
        a = apple.query()
        profile["platformDetails"] = {k: a[k] for k in ("gpuCoreCount", "unifiedMemoryMiB", "gpuWorkingSetMiB", "hasUnifiedMemory",
                                                        "appleGpuFamily", "metalFamily", "macosVersion", "unavailable")}
    telemetry = read_telemetry(vendor, model)
    return profile, telemetry, fingerprint, [a.__dict__ for a in adapters]

