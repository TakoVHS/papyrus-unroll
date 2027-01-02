import json
import numpy as np
import pytest
from blend import blend, compare, edge_distance, average_precision


def make(tmp, edge, noise, segments=4, seed=0):
    """Overlapping 64-pixel windows, stride 32, over a striped 96-pixel tile."""
    rng = np.random.default_rng(seed)
    spec = {"windows": [], "tiles": []}
    for k in range(segments):
        truth = np.zeros((160, 160), bool)
        truth[:, 20 * np.arange(8)[:, None] + np.arange(6)] = True
        for y in range(0, 97, 32):
            for x in range(0, 97, 32):
                sd = noise + edge * np.exp(-edge_distance(64, 64) / 6)
                s = 0.35 + 0.3 * truth[y : y + 64, x : x + 64]
                s = np.clip(s + rng.normal(size=(1, 1, 64, 64)) * sd, 0, 1)
                name = f"{k}_{y}_{x}.npy"
                np.save(tmp / name, s)
                spec["windows"].append(dict(segment=f"s{k}", y=y, x=x, scores=name))
        np.savez(tmp / f"{k}.npz", mask=np.ones((96, 96), bool), truth=truth[32:128, 32:128])
        spec["tiles"].append(dict(segment=f"s{k}", y=32, x=32, ref=f"{k}.npz"))
    (tmp / "m.json").write_text(json.dumps(spec))
    return tmp / "m.json"


def mean(rows, rule, key):
    return np.mean([r[key] for r in rows if r["rule"] == rule])


def test_constant_is_preserved():
    w = [(y, x, np.full((2, 3, 8, 8), 0.3)) for y in (0, 4) for x in (0, 4)]
    for rule in ("equal", "hann"):
        assert np.allclose(blend((0, 0), (12, 12), w, rule), 0.3)


def test_uncovered_pixels_are_nan():
    out = blend((0, 0), (4, 12), [(0, 0, np.ones((1, 1, 4, 8)))], "hann")[0, 0]
    assert np.isfinite(out[:, :8]).all() and np.isnan(out[:, 8:]).all()


def test_flat_error_favours_equal_weights(tmp_path):
    rows, profile = compare(make(tmp_path, edge=0, noise=0.2))
    assert mean(rows, "equal", "ap") > mean(rows, "hann", "ap")
    assert mean(rows, "equal", "brier") < mean(rows, "hann", "brier")
    p = list(profile["s0"].values())
    assert max(p) / min(p) < 1.3


def test_bad_edges_favour_hann(tmp_path):
    rows, profile = compare(make(tmp_path, edge=1.0, noise=0.1))
    assert mean(rows, "hann", "ap") > mean(rows, "equal", "ap")
    p = profile["s0"]
    assert p[0] > 2 * p[24]


def test_duplicate_and_overlapping_inputs_rejected(tmp_path):
    path = make(tmp_path, 0, 0.1, segments=1)
    spec = json.loads(path.read_text())
    for key in ("windows", "tiles"):
        bad = {**spec, key: spec[key] + spec[key][:1]}
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            compare(path)


def test_average_precision_with_ties():
    t = np.array([True, False, True, False])
    assert average_precision(t, np.array([0.9, 0.8, 0.7, 0.1])) == pytest.approx(5 / 6)
    assert average_precision(t, np.full(4, 0.5)) == pytest.approx(0.5)
