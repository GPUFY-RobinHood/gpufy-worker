import json
from pathlib import Path

import numpy as np

from gpu_worker.challenges.protocol import build_tree, leaf_hash, seed_words
from gpu_worker.challenges.stages import leaves_of, run_stage_cpu

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "stage_vectors.json"


def test_stages_match_typescript_fixture():
    v = json.loads(FIXTURE.read_text())
    w = seed_words(v["seed"])
    for kind in ("arx", "gather"):
        st = v[kind]
        out = run_stage_cpu(w, st)
        assert out[:4].tolist() == st["first4"], kind
        rows = leaves_of(out, st["leafLanes"])
        assert "0x" + build_tree([leaf_hash(i, r) for i, r in enumerate(rows)])[-1][0].hex() == st["root"], kind


def test_gather_table_lookup_equals_on_the_fly():
    from gpu_worker.challenges.stages import gather_lanes, gather_table
    w = seed_words("0x" + "11" * 32)
    lanes = np.arange(128, dtype=np.uint32)
    table = gather_table(w, np.arange(1 << 12, dtype=np.uint32))
    assert np.array_equal(gather_lanes(w, lanes, 30, 12, table), gather_lanes(w, lanes, 30, 12))
