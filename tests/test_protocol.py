import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

from gpu_worker.challenges.protocol import (
    ChallengeRejected, build_tree, generate_matrix, leaf_hash, proof_for, node_hash, seed_words, validate_challenge,
)

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "challenge_vectors.json"


def test_matches_typescript_fixture():
    v = json.loads(FIXTURE.read_text())
    w = seed_words(v["seed"])
    n = v["n"]
    assert generate_matrix(w, 0, 0, n).ravel()[:8].tolist() == v["a0_first8"]
    assert generate_matrix(w, 1, 1, n).ravel()[:8].tolist() == v["b1_first8"]
    leaves = []
    for b in range(v["batch"]):
        c = generate_matrix(w, b, 0, n).astype(np.int64) @ generate_matrix(w, b, 1, n).astype(np.int64)
        if b == 0:
            assert c[5, :8].tolist() == v["c0_row5_first8"]
        leaves += [leaf_hash(b * n + r, c[r].astype(np.int32)) for r in range(n)]
    assert "0x" + build_tree(leaves)[-1][0].hex() == v["root"]


def test_proof_roundtrip():
    leaves = [bytes([i]) * 32 for i in range(5)]
    levels = build_tree(leaves)
    for idx in range(5):
        h = leaves[idx]
        i = idx
        for sib in proof_for(levels, idx):
            h = node_hash(sib, h) if i & 1 else node_hash(h, sib)
            i >>= 1
        assert h == levels[-1][0]


def _good():
    now = int(time.time())
    return {"suite": "gpufy-multistage-v2", "suiteVersion": 2, "validation": "merkle-row-spotcheck-v2", "n": 1024,
            "batch": 8, "iterations": 4, "spotChecks": 16, "challengeId": "0x" + "11" * 32, "nodeId": "0x" + "22" * 32,
            "seed": "0x" + "33" * 32, "issuedAt": now, "expiresAt": now + 600, "maxDurationMs": 120000,
            "stages": [{"kind": "arx", "lanes": 1 << 22, "rounds": 40000, "leafLanes": 64},
                       {"kind": "gather", "lanes": 1 << 22, "rounds": 300, "tableLog2": 24, "leafLanes": 64}]}


@pytest.mark.parametrize("patch", [
    {"n": 4096}, {"n": 100}, {"batch": 1000}, {"iterations": 99}, {"suite": "rm -rf /"}, {"seed": "0xZZ"},
    {"expiresAt": 1}, {"maxDurationMs": 10**9}, {"validation": "exec"},
    {"suite": "gpufy-matmul-v1", "suiteVersion": 1},  # v1 challenges are no longer executed
    {"stages": []}, {"stages": [{"kind": "shell", "lanes": 64, "rounds": 1, "leafLanes": 64}]},
    {"stages": [{"kind": "arx", "lanes": 1 << 30, "rounds": 1, "leafLanes": 64}]},
    {"stages": [{"kind": "arx", "lanes": 100, "rounds": 1, "leafLanes": 64}]},
    {"stages": [{"kind": "arx", "lanes": 64, "rounds": 10**9, "leafLanes": 64}]},
    {"stages": [{"kind": "arx", "lanes": 64, "rounds": 1, "leafLanes": 1}]},
    {"stages": [{"kind": "gather", "lanes": 64, "rounds": 1, "tableLog2": 31, "leafLanes": 64}]},
])
def test_rejects_malicious_params(patch):
    p = _good()
    p.update(patch)
    with pytest.raises((ChallengeRejected, ValueError)):
        validate_challenge(p, 8192)


def test_accepts_good_and_enforces_vram_budget():
    validate_challenge(_good(), 8192)
    p = _good()
    p["n"] = 2048
    with pytest.raises(ChallengeRejected):
        validate_challenge(p, 64)


@pytest.mark.skipif(os.environ.get("GPUFY_SKIP_GPU") == "1", reason="no GPU in this environment")
def test_gpu_gemm_is_exact():
    from gpu_worker.benchmarks.gemm_wgpu import NoGpuError, WgpuGemm
    try:
        g = WgpuGemm()
    except NoGpuError as e:
        pytest.skip(str(e))
    w = seed_words("0x" + "ab" * 32)
    a, b = generate_matrix(w, 0, 0, 512), generate_matrix(w, 0, 1, 512)
    c, times = g.gemm(a, b, 3)
    assert len(times) == 3
    assert np.array_equal(c, (a.astype(np.int64) @ b.astype(np.int64)).astype(np.int32))


@pytest.mark.skipif(os.environ.get("GPUFY_SKIP_GPU") == "1", reason="no GPU in this environment")
def test_gpu_lane_stages_match_reference():
    from gpu_worker.benchmarks.gemm_wgpu import NoGpuError, WgpuGemm
    from gpu_worker.challenges.stages import run_stage_cpu
    try:
        g = WgpuGemm()
    except NoGpuError as e:
        pytest.skip(str(e))
    w = seed_words("0x" + "cd" * 32)
    for st in ({"kind": "arx", "lanes": 1 << 14, "rounds": 200}, {"kind": "gather", "lanes": 1 << 14, "rounds": 40, "tableLog2": 16}):
        out, timing = g.lane_stage(w, st)
        assert np.array_equal(out, run_stage_cpu(w, st)), st["kind"]
        assert timing["kernelHostMs"] > 0


def test_staged_run_and_openings_with_simulator():
    """Stage commitments and openings verify against the Merkle roots (CPU simulator engine)."""
    from gpu_worker.challenges.runner import ChallengeRun, SimulatedGemm
    p = _good()
    p.update(n=64, batch=2, iterations=1, includeStability=False,
             stages=[{"kind": "arx", "lanes": 256, "rounds": 20, "leafLanes": 64},
                     {"kind": "gather", "lanes": 256, "rounds": 5, "tableLog2": 12, "leafLanes": 64}])
    run = ChallengeRun(p, SimulatedGemm(), "unknown", "x", log=lambda *_: None)
    run.execute()
    roots = {k: run.run_stage(k, "0x" + f"{k:02x}" * 32)["commitment"] for k in (1, 2)}
    op = run.openings([[0, 5], [3], [0, 1]])["openings"]
    assert [(o["stage"], o["index"]) for o in op] == [(0, 0), (0, 5), (1, 3), (2, 0), (2, 1)]
    import base64
    for o in op[2:]:
        row = np.frombuffer(base64.b64decode(o["row"]), dtype="<i4")
        h, i = leaf_hash(o["index"], row), o["index"]
        for sib in o["proof"]:
            sib = bytes.fromhex(sib[2:])
            h = node_hash(sib, h) if i & 1 else node_hash(h, sib)
            i >>= 1
        assert "0x" + h.hex() == roots[o["stage"]]
    with pytest.raises(ValueError):
        run.openings([[0], [99]])
