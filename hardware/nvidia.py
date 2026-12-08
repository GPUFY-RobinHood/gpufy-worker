"""NVIDIA adapter via NVML (optional dependency `nvidia-ml-py`)."""
from __future__ import annotations

from typing import Optional


def _handle(model: str):
    import pynvml  # type: ignore

    pynvml.nvmlInit()
    count = pynvml.nvmlDeviceGetCount()
    for i in range(count):
        h = pynvml.nvmlDeviceGetHandleByIndex(i)
        name = pynvml.nvmlDeviceGetName(h)
        name = name.decode() if isinstance(name, bytes) else name
        if name.lower() in model.lower() or model.lower() in name.lower():
            return pynvml, h
    return (pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)) if count else (pynvml, None)


def query(model: str) -> Optional[dict]:
    try:
        nv, h = _handle(model)
        if h is None:
            return None
        drv = nv.nvmlSystemGetDriverVersion()
        uuid = nv.nvmlDeviceGetUUID(h)
        return {
            "vramMiB": int(nv.nvmlDeviceGetMemoryInfo(h).total / 2**20),
            "driver": drv.decode() if isinstance(drv, bytes) else drv,
            "uuid": uuid.decode() if isinstance(uuid, bytes) else uuid,
            "pciBusId": str(nv.nvmlDeviceGetPciInfo(h).busId),
        }
    except Exception:
        return None


def telemetry(model: str) -> Optional[dict]:
    try:
        nv, h = _handle(model)
        if h is None:
            return None
        out = {"temperatureC": float(nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)),
               "utilizationPct": float(nv.nvmlDeviceGetUtilizationRates(h).gpu),
               "vramUsedMiB": float(nv.nvmlDeviceGetMemoryInfo(h).used / 2**20), "powerW": None, "unavailable": {}}
        try:
            out["powerW"] = nv.nvmlDeviceGetPowerUsage(h) / 1000.0
        except Exception:
            out["unavailable"]["powerW"] = "NVML power reading not supported on this GPU"
        return out
    except ImportError:
        return {"unavailable": {"*": "nvidia-ml-py not installed (pip install gpufy-worker[nvidia])"}}
    except Exception as e:  # driver without NVML etc.
        return {"unavailable": {"*": f"NVML error: {type(e).__name__}"}}
