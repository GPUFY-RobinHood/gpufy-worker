"""Suite gpufy-multistage-v2 maths (stage 0 GEMM keeps the v1 matrix generator; lane stages live in stages.py). Must stay byte-identical to packages/shared/src/challenge.ts.

See docs/PROTOCOL_SPEC.md §2. Values are small integers stored as float32 so every GPU produces
bit-identical GEMM output regardless of accumulation order.
"""
from __future__ import annotations

import hashlib
import struct
import time
from typing import List, Optional, Sequence

import numpy as np

SUITE = "gpufy-multistage-v2"
SUITE_VERSION = 2
ALLOWED_N = (512, 1024, 2048)
MIN_BATCH, MAX_BATCH = 4, 16
MIN_ITERATIONS, MAX_ITERATIONS = 3, 8
SPOT_CHECKS = 16
VALIDATION = "merkle-row-spotcheck-v2"
ZERO32 = b"\x00" * 32

_M1 = np.uint32(0x85EBCA6B)
_M2 = np.uint32(0xC2B2AE35)
_GOLD = np.uint32(0x9E3779B1)
_TMUL = 0x85EBCA77


def fmix32(h: np.ndarray) -> np.ndarray:
    h = h ^ (h >> np.uint32(16))
    h = h * _M1
    h = h ^ (h >> np.uint32(13))
    h = h * _M2
    h = h ^ (h >> np.uint32(16))
    return h


def seed_words(seed_hex: str) -> List[int]:
    s = seed_hex[2:] if seed_hex.startswith("0x") else seed_hex
    raw = bytes.fromhex(s)
    if len(raw) != 32:
        raise ValueError("seed must be 32 bytes")
    return list(struct.unpack("<8I", raw))


def matrix_params(words: Sequence[int], b: int, m: int):
    k = 2 * b + m
    return words[(2 * k) % 8], words[(2 * k + 1) % 8], k + 1


def generate_matrix(words: Sequence[int], b: int, m: int, n: int) -> np.ndarray:
    """n×n int32 matrix with entries in [-8, 8]."""
    s0, s1, t = matrix_params(words, b, m)
    with np.errstate(over="ignore"):
        i = np.arange(n * n, dtype=np.uint32)
        x = i * _GOLD + np.uint32(s0) + np.uint32((t * _TMUL) & 0xFFFFFFFF)
        h = fmix32(fmix32(x) ^ np.uint32(s1))
    return ((h % np.uint32(17)).astype(np.int32) - 8).reshape(n, n)


# ---------------- Merkle ----------------

def leaf_hash(idx: int, row: np.ndarray) -> bytes:
    return hashlib.sha256(b"\x00" + struct.pack(">I", idx) + row.astype("<i4", copy=False).tobytes()).digest()


def node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(b"\x01" + left + right).digest()


def next_pow2(x: int) -> int:
    p = 1
    while p < x:
        p <<= 1
    return p


def build_tree(leaves: List[bytes]) -> List[List[bytes]]:
    level = leaves + [ZERO32] * (next_pow2(len(leaves)) - len(leaves))
    levels = [level]
    while len(level) > 1:
        level = [node_hash(level[i], level[i + 1]) for i in range(0, len(level), 2)]
        levels.append(level)
    return levels


def proof_for(levels: List[List[bytes]], idx: int) -> List[bytes]:
    proof = []
    for lvl in levels[:-1]:
        proof.append(lvl[idx ^ 1])
        idx >>= 1
    return proof


# ---------------- validation of server-supplied parameters (never trust the server blindly) ----------------

class ChallengeRejected(ValueError):
    pass


def validate_challenge(p: dict, vram_mib: Optional[int], now: Optional[float] = None) -> None:
    now = time.time() if now is None else now
    if p.get("suite") != SUITE or p.get("suiteVersion") != SUITE_VERSION:
        raise ChallengeRejected("unsupported benchmark suite")
    if p.get("validation") != VALIDATION:
        raise ChallengeRejected("unsupported validation method")
    n, batch, iters = p.get("n"), p.get("batch"), p.get("iterations")
    if n not in ALLOWED_N:
        raise ChallengeRejected("matrix size not allowlisted")
    if not isinstance(batch, int) or not MIN_BATCH <= batch <= MAX_BATCH:
        raise ChallengeRejected("batch out of range")
    if not isinstance(iters, int) or not MIN_ITERATIONS <= iters <= MAX_ITERATIONS:
        raise ChallengeRejected("iterations out of range")
    if p.get("spotChecks") != SPOT_CHECKS:
        raise ChallengeRejected("unexpected spot-check count")
    for key in ("challengeId", "nodeId", "seed"):
        v = p.get(key, "")
        if not (isinstance(v, str) and v.startswith("0x") and len(v) == 66):
            raise ChallengeRejected(f"bad {key}")
        bytes.fromhex(v[2:])
    if not isinstance(p.get("expiresAt"), int) or p["expiresAt"] <= now:
        raise ChallengeRejected("challenge expired")
    if p["expiresAt"] - p.get("issuedAt", 0) > 3600:
        raise ChallengeRejected("challenge validity too long")
    if not isinstance(p.get("maxDurationMs"), int) or not 0 < p["maxDurationMs"] <= 600_000:
        raise ChallengeRejected("bad maxDurationMs")
    # three n×n f32 buffers resident at once; keep under 40% of VRAM
    need_mib = 3 * n * n * 4 / 2**20
    stages = p.get("stages")
    if not isinstance(stages, list) or not 1 <= len(stages) <= 4:
        raise ChallengeRejected("bad stage list")
    from .stages import LANE_STAGE_KINDS, LEAF_LANES, MAX_LANES, MAX_ROUNDS, MAX_TABLE_LOG2
    for st in stages:
        if not isinstance(st, dict) or st.get("kind") not in LANE_STAGE_KINDS:
            raise ChallengeRejected("unsupported stage kind")
        lanes, rounds = st.get("lanes"), st.get("rounds")
        if not isinstance(lanes, int) or not LEAF_LANES <= lanes <= MAX_LANES or lanes % LEAF_LANES:
            raise ChallengeRejected("stage lanes out of range")
        if not isinstance(rounds, int) or not 1 <= rounds <= MAX_ROUNDS:
            raise ChallengeRejected("stage rounds out of range")
        if st.get("leafLanes") != LEAF_LANES:
            raise ChallengeRejected("unexpected leaf size")
        if st["kind"] == "gather":
            tl = st.get("tableLog2")
            if not isinstance(tl, int) or not 10 <= tl <= MAX_TABLE_LOG2:
                raise ChallengeRejected("table size out of range")
            need_mib = max(need_mib, (4 << tl) / 2**20 + lanes * 4 / 2**20)
    if vram_mib is not None and need_mib > 0.4 * vram_mib:
        raise ChallengeRejected(f"needs {need_mib:.0f} MiB, exceeds VRAM budget")
