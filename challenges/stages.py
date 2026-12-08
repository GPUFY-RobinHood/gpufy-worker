"""Suite gpufy-multistage-v2 lane stages. Byte-identical to packages/shared/src/stages.ts.

Reference implementation (numpy, CPU). The worker executes these on the GPU (benchmarks/lanes_wgpu.py);
this module is used for tests, for `--simulate`, and to check GPU output in `gpu-worker doctor`.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .protocol import fmix32

LANE_STAGE_KINDS = ("arx", "gather")
LEAF_LANES = 64
MAX_LANES = 1 << 22
MAX_ROUNDS = 1 << 17
MAX_TABLE_LOG2 = 24

_GOLD = np.uint32(0x9E3779B1)
_TMUL = np.uint32(0x85EBCA77)


def _rotl(x: np.ndarray, r: int) -> np.ndarray:
    return (x << np.uint32(r)) | (x >> np.uint32(32 - r))


def arx_lanes(w: Sequence[int], lanes: np.ndarray, rounds: int) -> np.ndarray:
    W = [np.uint32(x) for x in w]
    with np.errstate(over="ignore"):
        l = lanes.astype(np.uint32)
        a = fmix32(l * _GOLD + W[0])
        b = fmix32(a ^ W[1])
        c = l ^ W[2]
        d = W[3] + l
        for _ in range(rounds):
            a = a + b; d = _rotl(d ^ a, 16); c = c + d; b = _rotl(b ^ c, 12)
            a = a + b; d = _rotl(d ^ a, 8); c = c + d; b = _rotl(b ^ c, 7)
    return a ^ b ^ c ^ d


def gather_table(w: Sequence[int], idx: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return fmix32(idx.astype(np.uint32) * _TMUL + np.uint32(w[4])) ^ np.uint32(w[5])


def gather_lanes(w: Sequence[int], lanes: np.ndarray, rounds: int, table_log2: int, table: np.ndarray = None) -> np.ndarray:
    mask = np.uint32((1 << table_log2) - 1)
    with np.errstate(over="ignore"):
        x = fmix32(lanes.astype(np.uint32) * _GOLD + np.uint32(w[6])) ^ np.uint32(w[7])
        for r in range(rounds):
            j = x & mask
            t = table[j] if table is not None else gather_table(w, j)
            v = (x ^ t) * _GOLD + np.uint32(r)
            x = v ^ (v >> np.uint32(15))
    return x


def run_stage_cpu(w: Sequence[int], stage: dict) -> np.ndarray:
    """All lane outputs on the CPU. Only for tests and simulation: refuses large stages."""
    if stage["lanes"] * stage["rounds"] > 2 ** 31:
        raise ValueError("stage too large for the CPU reference")
    lanes = np.arange(stage["lanes"], dtype=np.uint32)
    if stage["kind"] == "arx":
        return arx_lanes(w, lanes, stage["rounds"])
    table = gather_table(w, np.arange(1 << stage["tableLog2"], dtype=np.uint32))
    return gather_lanes(w, lanes, stage["rounds"], stage["tableLog2"], table)


def leaves_of(out: np.ndarray, leaf_lanes: int) -> np.ndarray:
    """(leafCount, leafLanes) view; each row hashes exactly like a GEMM row (u32le == i32le bytes)."""
    return out.astype("<u4", copy=False).view("<i4").reshape(-1, leaf_lanes)
