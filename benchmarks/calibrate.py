"""`gpu-worker calibrate`: repeated measurements used to build a performance profile.

Records, per workload size: GPU kernel host time, GPU timestamp time (when plausible), throughput, variance,
and correctness (spot lanes recomputed on the CPU). GEMM is also timed on the CPU (numpy/BLAS) so the
CPU-vs-GPU margin is measured, not assumed. Nothing is submitted anywhere.
"""
from __future__ import annotations

import platform
import secrets
import statistics
import time
from typing import Callable, List

import numpy as np

from ..challenges.protocol import generate_matrix, seed_words
from ..challenges.stages import arx_lanes, gather_lanes


def _stats(xs: List[float]) -> dict:
    s = sorted(xs)
    q = lambda p: s[min(len(s) - 1, int(round(p * (len(s) - 1))))]
    med = statistics.median(s)
    return {"n": len(s), "median": round(med, 3), "p5": round(q(0.05), 3), "p95": round(q(0.95), 3), "min": round(s[0], 3),
            "max": round(s[-1], 3), "stdev": round(statistics.pstdev(s), 3), "cv": round(statistics.pstdev(s) / med, 4) if med else None}


def run(engine, runs: int = 10, log: Callable[[str], None] = print, quick: bool = False) -> dict:
    words = seed_words("0x" + secrets.token_hex(32))
    out = {"tool": "gpu-worker calibrate", "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "adapter": engine.info.as_dict(),
           "host": {"machine": platform.machine(), "os": platform.platform()}, "runs": runs, "gemm": [], "arx": [], "gather": [],
           "notes": ["GPU host time = submit to completion on the host clock; GPU time = timestamp queries, reported only when plausible",
                     "CPU GEMM uses numpy's BLAS (Accelerate on macOS): the honest CPU baseline a modified worker would use"]}

    for n in ((512, 1024) if quick else (512, 1024, 2048)):
        a, b = generate_matrix(words, 0, 0, n), generate_matrix(words, 0, 1, n)
        before = len(engine.gpu_ms_log)
        c, gpu_host = engine.gemm(a, b, runs)
        gpu_ts = [x for x in engine.gpu_ms_log[before:] if x is not None]
        af, bf = a.astype(np.float32), b.astype(np.float32)
        cpu = []
        with np.errstate(all="ignore"):  # Accelerate on macOS 26 raises spurious FP flags; output is checked below
            for i in range(runs + 1):
                t0 = time.perf_counter()
                cc = af @ bf
                if i:
                    cpu.append((time.perf_counter() - t0) * 1000)
        flops = 2 * n ** 3
        exact = c.astype(np.int64)[:4] == (a[:4].astype(np.int64) @ b.astype(np.int64))
        row = {"n": n, "gpuHostMs": _stats(gpu_host), "gpuTimestampMs": _stats(gpu_ts) if gpu_ts else None,
               "gpuTflopsMedian": round(flops / statistics.median(gpu_host) / 1e9, 3), "cpuBlasMs": _stats(cpu),
               "cpuTflopsMedian": round(flops / statistics.median(cpu) / 1e9, 3), "gpuExact": bool(exact.all()),
               "cpuMatchesGpu": bool(np.array_equal(np.rint(cc).astype(np.int32), c))}
        out["gemm"].append(row)
        log(f"gemm n={n}: GPU {row['gpuTflopsMedian']} TFLOPS, CPU BLAS {row['cpuTflopsMedian']} TFLOPS")

    def lane_series(kind: str, sizes):
        for st in sizes:
            st = {**st, "kind": kind, "leafLanes": 64}
            host, gpu, wall, table = [], [], [], []
            ok = True
            for i in range(runs):
                t0 = time.perf_counter()
                res, t = engine.lane_stage(words, st)
                wall.append((time.perf_counter() - t0) * 1000)
                host.append(t["kernelHostMs"])
                if t["kernelGpuMs"]:
                    gpu.append(t["kernelGpuMs"])
                if t.get("tableHostMs"):
                    table.append(t["tableHostMs"])
                if i == 0:  # correctness: 64 random lanes recomputed on the CPU
                    idx = np.random.default_rng(i).choice(st["lanes"], 64, replace=False).astype(np.uint32)
                    ref = arx_lanes(words, idx, st["rounds"]) if kind == "arx" else gather_lanes(words, idx, st["rounds"], st["tableLog2"])
                    ok = bool(np.array_equal(res[idx], ref))
            work = st["lanes"] * st["rounds"]
            row = {**st, "work": work, "kernelHostMs": _stats(host), "kernelGpuMs": _stats(gpu) if gpu else None, "stageWallMs": _stats(wall),
                   "tableHostMs": _stats(table) if table else None, "rateGPerSMedian": round(work / statistics.median(host) / 1e6, 2),
                   "rateGPerSP5": round(work / _stats(host)["p95"] / 1e6, 2), "correct": ok}
            out[kind].append(row)
            log(f"{kind} lanes={st['lanes']} rounds={st['rounds']} table={st.get('tableLog2')}: {row['rateGPerSMedian']} G lane-rounds/s, cv {row['kernelHostMs']['cv']}, correct={ok}")

    lane_series("arx", [{"lanes": 1 << 20, "rounds": 4096}] if quick else
                [{"lanes": 1 << 20, "rounds": 4096}, {"lanes": 1 << 22, "rounds": 4096}, {"lanes": 1 << 22, "rounds": 16384}, {"lanes": 1 << 22, "rounds": 40960}])
    lane_series("gather", [{"lanes": 1 << 20, "rounds": 64, "tableLog2": 20}] if quick else
                [{"lanes": 1 << 22, "rounds": 256, "tableLog2": t} for t in (20, 22, 24)])
    bw = [engine.copy_bandwidth() for _ in range(3 if quick else 5)]
    out["copyBandwidthGBs"] = _stats([x for x in bw if x]) if any(bw) else None
    return out
