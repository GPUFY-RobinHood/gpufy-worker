"""Live GPU telemetry with explicit reasons for every unavailable metric."""
from __future__ import annotations

from ..hardware import amd, nvidia

KEYS = ("temperatureC", "utilizationPct", "powerW", "vramUsedMiB")


def read_telemetry(vendor: str, model: str) -> dict:
    raw = None
    if vendor == "nvidia":
        raw = nvidia.telemetry(model)
    elif vendor == "amd":
        raw = amd.telemetry(model)
    elif vendor == "apple":
        reason = "macOS exposes no unprivileged GPU temperature/power API"
        raw = {"unavailable": {k: reason for k in KEYS}}
    else:
        raw = {"unavailable": {k: f"no telemetry adapter for vendor '{vendor}'" for k in KEYS}}
    raw = raw or {}
    unavailable = dict(raw.get("unavailable") or {})
    star = unavailable.pop("*", None)
    out = {k: raw.get(k) for k in KEYS}
    for k in KEYS:
        if out[k] is None and k not in unavailable:
            unavailable[k] = star or "not reported by driver"
    out["unavailable"] = unavailable
    return out
