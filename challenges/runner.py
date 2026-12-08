"""Executes a validated challenge and answers spot-check openings."""
from __future__ import annotations

import base64
import statistics
import threading
import time
from typing import Callable, Dict, List, Optional

import numpy as np

from ..monitoring.telemetry import read_telemetry
from ..security.config import temp_limit
from .protocol import build_tree, generate_matrix, leaf_hash, proof_for, seed_words
from .stages import leaves_of, run_stage_cpu

STABILITY_RUNS = 3


class ThermalAbort(RuntimeError):
    pass


class SimulatedGemm:
    """DEVELOPMENT ONLY. CPU numpy GEMM, labelled `simulated`; never eligible for attestation."""

    def __init__(self):
        from ..benchmarks.gemm_wgpu import AdapterInfo
        self.info = AdapterInfo(name="Simulated device (CPU)", vendor="unknown", backend="simulated",
                                adapter_type="cpu", driver=None, vendor_id=0, device_id=0)

    def gemm(self, a, b, iterations, should_stop=lambda: False):
        times = []
        c = None
        for _ in range(iterations):
            if should_stop():
                raise KeyboardInterrupt("benchmark stopped")
            t0 = time.perf_counter()
            with np.errstate(all="ignore"):  # Accelerate (macOS 26) raises spurious FP flags; the result is exact
                c = (a.astype(np.float32) @ b.astype(np.float32))
            times.append((time.perf_counter() - t0) * 1000)
        return np.rint(c).astype(np.int32), times

    def copy_bandwidth(self, mib=256, reps=5):
        return None

    def lane_stage(self, words, stage):
        t0 = time.perf_counter()
        out = run_stage_cpu(words, stage)
        return out, {"kernelHostMs": round((time.perf_counter() - t0) * 1000, 3), "kernelGpuMs": None, "readbackMs": 0.0, "tableHostMs": None}


class ChallengeRun:
    def __init__(self, params: dict, engine, vendor: str, model: str,
                 should_stop: Callable[[], bool] = lambda: False, log: Callable[[str], None] = print):
        self.p = params
        self.engine = engine
        self.vendor = vendor
        self.model = model
        self.should_stop = should_stop
        self.log = log
        self.results: List[np.ndarray] = []
        self.levels: Optional[List[List[bytes]]] = None
        # lane stages (index 1..): Merkle levels and leaf rows, kept until openings are answered
        self.stage_levels: Dict[int, List[List[bytes]]] = {}
        self.stage_rows: Dict[int, np.ndarray] = {}
        self.max_temp: Optional[float] = None

    def _check_temp(self):
        t = read_telemetry(self.vendor, self.model).get("temperatureC")
        if t is not None:
            self.max_temp = t if self.max_temp is None else max(self.max_temp, t)
            if t >= temp_limit():
                raise ThermalAbort(f"GPU at {t:.0f}°C ≥ limit {temp_limit():.0f}°C — aborting")

    def execute(self) -> dict:
        p = self.p
        n, batch, iters = p["n"], p["batch"], p["iterations"]
        words = seed_words(p["seed"])
        deadline = time.monotonic() + p["maxDurationMs"] / 1000
        kernel_ms: List[List[float]] = []
        t_start = time.perf_counter()
        self._check_temp()
        for b in range(batch):
            if time.monotonic() > deadline:
                raise TimeoutError("challenge exceeded maxDurationMs")
            a, bm = generate_matrix(words, b, 0, n), generate_matrix(words, b, 1, n)
            c, times = self.engine.gemm(a, bm, iters, self.should_stop)
            self.results.append(c)
            kernel_ms.append([round(t, 4) for t in times])
            self._check_temp()
            self.log(f"  item {b + 1}/{batch}: median {statistics.median(times):.2f} ms")

        stability = None
        if p.get("includeStability"):
            ref = self.results[0]
            a, bm = generate_matrix(words, 0, 0, n), generate_matrix(words, 0, 1, n)
            mismatches, aborted, runs = 0, False, 0
            for _ in range(STABILITY_RUNS):
                if time.monotonic() > deadline:
                    break
                try:
                    self._check_temp()
                except ThermalAbort:
                    aborted = True
                    break
                c, _ = self.engine.gemm(a, bm, 1, self.should_stop)
                runs += 1
                mismatches += int(not np.array_equal(c, ref))
            stability = {"runs": runs, "mismatches": mismatches, "maxTempC": self.max_temp, "thermalAbort": aborted}

        leaves = [leaf_hash(b * n + r, self.results[b][r]) for b in range(batch) for r in range(n)]
        self.levels = build_tree(leaves)
        bandwidth = self.engine.copy_bandwidth()
        return {
            "challengeId": p["challengeId"],
            "commitment": "0x" + self.levels[-1][0].hex(),
            "metrics": {
                "kernelMs": kernel_ms,
                "totalWallMs": round((time.perf_counter() - t_start) * 1000, 3),
                "adapter": self.engine.info.as_dict(),
                "stability": stability,
                "bandwidthGBs": round(bandwidth, 3) if bandwidth else None,
                "inference": None,
            },
        }

    def run_stage(self, k: int, seed: str) -> dict:
        """Lane stage k (1-based, after GEMM). Its seed is revealed only after the previous commitment,
        so the server times every stage on its own."""
        st = self.p["stages"][k - 1]
        if self.should_stop():
            raise KeyboardInterrupt("benchmark stopped")
        self._check_temp()
        t0 = time.perf_counter()
        out, timing = self.engine.lane_stage(seed_words(seed), st)
        rows = leaves_of(out, st["leafLanes"])
        t1 = time.perf_counter()
        self.stage_levels[k] = build_tree([leaf_hash(i, r) for i, r in enumerate(rows)])
        self.stage_rows[k] = rows
        timing["merkleMs"] = round((time.perf_counter() - t1) * 1000, 3)
        timing["totalWallMs"] = round((time.perf_counter() - t0) * 1000, 3)
        self.log(f"  stage {k} ({st['kind']}): kernel {timing['kernelHostMs']:.1f} ms, total {timing['totalWallMs']:.1f} ms")
        return {"commitment": "0x" + self.stage_levels[k][-1][0].hex(), "metrics": timing}

    def openings(self, indices) -> dict:
        """indices: GEMM row list (stage 0), or one list per stage [[gemm...], [stage1...], ...]."""
        per_stage = indices if indices and isinstance(indices[0], list) else [indices]
        out = []
        for stage, idxs in enumerate(per_stage):
            if stage == 0:
                n = self.p["n"]
                rows, levels, total = None, self.levels, self.p["batch"] * n
            else:
                rows, levels = self.stage_rows[stage], self.stage_levels[stage]
                total = len(rows)
            for idx in idxs:
                if not isinstance(idx, int) or not 0 <= idx < total:
                    raise ValueError("spot index out of range")
                row = (self.results[idx // n][idx % n] if stage == 0 else rows[idx]).astype("<i4")
                out.append({"stage": stage, "index": idx, "row": base64.b64encode(row.tobytes()).decode(),
                            "proof": ["0x" + h.hex() for h in proof_for(levels, idx)]})
        return {"openings": out}


class StopFlag:
    """Ctrl-C / stop button support shared by CLI and connect loop."""

    def __init__(self):
        self._e = threading.Event()

    def set(self):
        self._e.set()

    def wait(self, seconds: float):
        self._e.wait(seconds)

    def __call__(self) -> bool:
        return self._e.is_set()
