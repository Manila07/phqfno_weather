"""Dataset checks. Run scripts/02_make_dataset.py first. Limits: docs/phase3_pass_limits.md"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from swe import data

SPLITS = ("train", "val", "test")
pytestmark = pytest.mark.skipif(not Path("data/swe/test.npz").exists(), reason="dataset not generated")


@pytest.fixture(scope="module")
def sets():
    return {s: data.load(s) for s in SPLITS}


def meta():
    return json.loads(Path("data/swe/metadata.json").read_text())


def test_shapes_and_metadata(sets):
    m = meta()
    for name, (f, seeds) in sets.items():
        assert f.dtype == np.float32 and f.shape[1:] == (6, 3, 64, 64)
        assert list(f.shape) == m["splits"][name]["shape"] and len(seeds) == len(f)
    assert m["boundary"] == "periodic" and m["config"]["g"] == 1.0


def test_physically_valid(sets):
    for f, _ in sets.values():
        assert np.isfinite(f).all() and f[:, :, 0].min() > 0


def test_conservation(sets):
    for name, (f, _) in sets.items():
        f = f.astype(np.float64)
        worst = 0.0
        for q in (f[:, :, 0], f[:, :, 0] * f[:, :, 1], f[:, :, 0] * f[:, :, 2]):
            total = q.mean((-2, -1))
            worst = max(worst, np.abs(total - total[:, :1]).max())
        print(f"{name}: worst mass/momentum drift {worst:.1e}")
        assert worst < 1e-6


def test_no_leakage_between_splits(sets):
    seeds = np.concatenate([s for _, s in sets.values()])
    assert len(np.unique(seeds)) == len(seeds)
    starts = np.concatenate([f[:, 0].reshape(len(f), -1) for f, _ in sets.values()])
    assert len(np.unique(starts, axis=0)) == len(starts)
    train = sets["train"][0][:, 0].reshape(len(sets["train"][0]), -1)
    for name in ("val", "test"):
        other = sets[name][0][:, 0].reshape(len(sets[name][0]), -1)
        nearest = min(np.abs(train - o).max(1).min() for o in other)
        print(f"{name}: closest initial state to any training one differs by {nearest:.3f} (max norm)")
        assert nearest > 1e-3


def test_regeneration_is_identical(sets):
    cfg = meta()["config"]
    f, seeds = sets["val"]
    again = data.trajectory(int(seeds[0]), cfg).astype(np.float32)
    assert np.array_equal(again, f[0])
    assert hashlib.sha256(f.tobytes()).hexdigest() == meta()["splits"]["val"]["sha256"]


def test_pairs_are_consecutive_snapshots(sets):
    f, _ = sets["val"]
    x, y = data.pairs(f)
    assert x.shape == y.shape == (len(f) * 5, 3, 64, 64)
    assert np.array_equal(x[1], y[0]) and np.array_equal(x[0], f[0, 0])


def test_label_accuracy():
    report = json.loads(Path("results_swe/phase3/dataset_report.json").read_text())
    worst = max(report["label_error_h_by_time"])
    print(f"label error (height change) by time: {[round(100*e, 2) for e in report['label_error_h_by_time']]} %")
    assert worst < 0.03
