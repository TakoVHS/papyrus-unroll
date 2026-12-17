import numpy as np
import pytest
from unroll import flatten, render


def test_tilted():
    y, x = np.mgrid[:7, :9]
    p = np.stack([x + 0.4 * y, y, y * 0], -1)
    _, _, s = flatten(p)
    assert s["optimized"]["rms_pct"] < 0.001


def test_coordinates(tmp_path):
    y, x = np.mgrid[3:10, 4:12]
    a = np.stack([x + 10, y + 20, x * 0 + 35], -1)
    v = np.indices((12, 14, 15))[0]
    m = render(a, v, [10, 20, 30], tmp_path / "chart", radius=2)
    sv = np.load(tmp_path / "chart/surface.npy")
    assert m["complete_profiles"] == m["pixels"] == 56
    assert np.allclose(sv[:, 2, 3], np.arange(3, 8))
    assert (tmp_path / "chart/sheet.obj").exists()


def test_collapse():
    with pytest.raises(ValueError):
        flatten(np.zeros((4, 4, 3)))


def test_truncated(tmp_path):
    y, x = np.mgrid[3:10, 4:12]
    with pytest.raises(ValueError):
        render(
            np.stack([x, y, x * 0], -1),
            np.ones((20, 20, 20)),
            [0, 0, 0],
            tmp_path / "bad",
        )
