"""`gpu-worker doctor`: what this machine can and cannot do, measured, never assumed.

Exit codes: 0 = a hardware GPU executed the exact test, 2 = no usable GPU adapter, 3 = execution/correctness failed.
"""
from __future__ import annotations

import os
import platform
import sys
import time
from typing import Optional

import numpy as np

from . import __version__
from .challenges.protocol import ALLOWED_N

CPU_FALLBACK = ("none: CPU and software adapters (llvmpipe, lavapipe, WARP, SwiftShader, Microsoft Basic Render) are "
                "refused. `--simulate` runs on the CPU, is labelled simulated, is never attested and is rejected by "
                "production servers.")


def _check(name: str, status: str, detail: str) -> dict:
    return {"check": name, "status": status, "detail": detail}


def _vulkan_loader() -> Optional[bool]:
    if sys.platform == "win32":
        return os.path.exists(os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "vulkan-1.dll"))
    return None


def run(test_n: int = 1024) -> dict:
    from .benchmarks.gemm_wgpu import NoGpuError, WgpuGemm, is_software, list_adapters, select_adapter
    from .hardware.detect import detect
    from .monitoring.telemetry import read_telemetry

    report: dict = {"workerVersion": __version__, "os": platform.platform(), "python": platform.python_version(),
                    "frozen": bool(getattr(sys, "frozen", False)), "cpuFallback": CPU_FALLBACK, "checks": []}
    checks = report["checks"]

    adapters = list_adapters()
    report["adapters"] = [{"index": i, "name": a.name, "vendor": a.vendor, "backend": a.backend, "type": a.adapter_type,
                           "driver": a.driver, "pciId": f"{a.vendor_id:04x}:{a.device_id:04x}",
                           "usable": not is_software(a) and a.backend != "unknown"} for i, a in enumerate(adapters)]
    try:
        adapter, info, reason = select_adapter()
    except NoGpuError as e:
        checks.append(_check("gpu-adapter", "fail", str(e)))
        report.update(gpuExecutionAvailable=False, selected=None, exitCode=2)
        return report

    report["selected"] = {"name": info.name, "vendor": info.vendor, "backend": info.backend, "type": info.adapter_type, "reason": reason}
    checks.append(_check("gpu-adapter", "pass", f"{info.name} via {info.backend} ({info.adapter_type})"))
    if info.adapter_type == "integrated" and any(a["usable"] and a["type"] == "discrete" for a in report["adapters"]):
        checks.append(_check("adapter-choice", "warn", "an integrated GPU is selected while a discrete one exists"))

    loader = _vulkan_loader()
    if loader is not None:
        if not loader:
            checks.append(_check("vulkan-runtime", "warn", "vulkan-1.dll not found: install/update the GPU vendor driver (Vulkan is preferred; D3D12 is used otherwise)"))
        elif not any(a["usable"] and a["backend"] == "vulkan" for a in report["adapters"]):
            checks.append(_check("vulkan-runtime", "warn", "Vulkan loader present but no Vulkan GPU adapter: update the GPU driver"))
        else:
            checks.append(_check("vulkan-runtime", "pass", "Vulkan loader and a Vulkan GPU adapter present"))

    profile, _, _, _ = detect()
    report["hardware"] = {k: profile[k] for k in ("vendor", "model", "vramMiB", "driverVersion", "backend")}
    if profile["vramMiB"] is None:
        checks.append(_check("vram", "info", "VRAM size not available from the driver on this OS (unified memory or no vendor query)"))
    if not profile["driverVersion"]:
        checks.append(_check("driver-version", "warn", "driver version not reported"))

    lim = adapter.limits
    max_bind = min(lim["max-storage-buffer-binding-size"], lim["max-buffer-size"])
    sizes = [n for n in ALLOWED_N if n * n * 4 <= max_bind]
    report["limits"] = {"maxStorageBufferBindingMiB": round(lim["max-storage-buffer-binding-size"] / 2**20, 1),
                        "maxBufferMiB": round(lim["max-buffer-size"] / 2**20, 1)}
    report["gpuTimestamps"] = "timestamp-query" in adapter.features

    # exact correctness on the GPU against a CPU integer reference (same arithmetic the verifier relies on)
    exec_test: dict = {"n": test_n}
    try:
        engine = WgpuGemm()
        rng = np.random.default_rng(1)
        a = rng.integers(-8, 9, (test_n, test_n), dtype=np.int32)
        b = rng.integers(-8, 9, (test_n, test_n), dtype=np.int32)
        t0 = time.perf_counter()
        c, host_ms = engine.gemm(a, b, 3)
        wall = (time.perf_counter() - t0) * 1000
        exact = bool(np.array_equal(c, a.astype(np.int64) @ b.astype(np.int64)))
        gpu = [x for x in engine.gpu_ms_log if x is not None]
        med = float(np.median(host_ms))
        exec_test.update(exact=exact, hostWallClockMedianMs=round(med, 3), hostTflops=round(2 * test_n ** 3 / med / 1e9, 3),
                         gpuTimestampMedianMs=round(float(np.median(gpu)), 3) if gpu else None,
                         gpuTimestampNote=None if gpu else ("adapter lacks timestamp-query" if not engine.timestamps
                                                            else "GPU timestamps disagreed with the host clock; not used"),
                         totalMs=round(wall, 1))
        checks.append(_check("gpu-execution", "pass" if exact else "fail",
                             "GEMM result is bit-exact vs CPU reference" if exact else "GEMM result differs from CPU reference"))
    except Exception as e:  # report, never crash the diagnostic
        exec_test["error"] = f"{type(e).__name__}: {e}"
        checks.append(_check("gpu-execution", "fail", exec_test["error"]))
    report["executionTest"] = exec_test
    ok = exec_test.get("exact") is True
    report["gpuExecutionAvailable"] = ok

    tel = read_telemetry(profile["vendor"], profile["model"])
    report["telemetry"] = tel
    report["benchmarks"] = {
        "supported": ([f"suite gpufy-multistage-v2: exact GEMM (n in {sizes}) + ARX and gather lane stages"] if ok and sizes else [])
                     + (["device copy bandwidth (self-reported, host-timed)"] if ok else [])
                     + (["GPU kernel timestamps (cross-checked against host clock)"] if ok and report["gpuTimestamps"] else []),
        "unsupported": ([] if ok else ["all GPU benchmarks (no working GPU execution)"])
                       + [f"gemm n={n}: exceeds adapter buffer limit" for n in ALLOWED_N if n not in sizes]
                       + ([] if report["gpuTimestamps"] else ["GPU kernel timestamps (adapter lacks timestamp-query)"])
                       + ["ONNX inference benchmark (not implemented)"]
                       + [f"telemetry {k}: {v}" for k, v in tel["unavailable"].items()],
    }
    report["exitCode"] = 0 if ok else 3
    return report


def render(r: dict) -> str:
    out = [f"gpu-worker {r['workerVersion']} doctor · {r['os']} · python {r['python']}{' (frozen exe)' if r['frozen'] else ''}", "", "Adapters:"]
    for a in r["adapters"]:
        mark = "*" if r.get("selected") and a["name"] == r["selected"]["name"] and a["backend"] == r["selected"]["backend"] else " "
        out.append(f" {mark}[{a['index']}] {a['name']} · {a['vendor']} · {a['backend']} · {a['type']}{'' if a['usable'] else ' · REFUSED (software/CPU)'}")
    if r.get("selected"):
        out.append(f"   selected: {r['selected']['reason']}  (override: gpu-worker --adapter N …)")
    if "hardware" in r:
        h = r["hardware"]
        out += ["", f"GPU: {h['model']} · vendor {h['vendor']} · VRAM {h['vramMiB'] if h['vramMiB'] is not None else 'n/a'} MiB · driver {h['driverVersion'] or 'n/a'} · backend {h['backend']}"]
    if "executionTest" in r:
        e = r["executionTest"]
        out.append(f"Execution test (n={e['n']}): " + (f"exact={e.get('exact')} · host {e.get('hostWallClockMedianMs')} ms ({e.get('hostTflops')} TFLOPS)"
                   f" · GPU timestamp {str(e.get('gpuTimestampMedianMs')) + ' ms' if e.get('gpuTimestampMedianMs') is not None else 'n/a — ' + str(e.get('gpuTimestampNote'))}"
                   if "error" not in e else e["error"]))
    out += ["", "Checks:"] + [f"  [{c['status'].upper():4}] {c['check']}: {c['detail']}" for c in r["checks"]]
    if "benchmarks" in r:
        out += ["", "Supported:"] + [f"  + {x}" for x in r["benchmarks"]["supported"]] + ["Unsupported:"] + [f"  - {x}" for x in r["benchmarks"]["unsupported"]]
    out += ["", f"GPU execution available: {'YES' if r.get('gpuExecutionAvailable') else 'NO'}", f"CPU fallback: {r['cpuFallback']}"]
    return "\n".join(out)
