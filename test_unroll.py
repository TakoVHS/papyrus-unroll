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


def curved():
    y, x = np.mgrid[:9, :12] * 20.0
    return np.stack([x, y, 6 * np.sin(x / 60) * np.cos(y / 50)], -1)


def angle_error(a, uv, f):
    def angles(t):
        p = t - np.roll(t, 1, axis=1)
        q = t - np.roll(t, -1, axis=1)
        c = (p * q).sum(2) / np.linalg.norm(p, axis=2) / np.linalg.norm(q, axis=2)
        return np.degrees(np.arccos(np.clip(c, -1, 1)))

    return np.mean(abs(angles(uv[f]) - angles(a.reshape(-1, 3)[f])))


def test_angle_weight_trades_length_for_angles():
    a = curved()
    runs = [flatten(a, w) for w in (0, 1, 30)]
    angle = [angle_error(a, uv, f) for uv, f, _ in runs]
    length = [s["optimized"]["rms_pct"] for _, _, s in runs]
    assert angle[0] > angle[1] > angle[2]
    assert length[0] < length[1] < length[2]


def test_angle_weight_keeps_developable_patch_exact():
    t = np.linspace(0, 1.2, 12)
    y, k = np.mgrid[:9, :12]
    a = np.stack([200 * np.sin(t[k]), y * 20.0, 200 * np.cos(t[k])], -1)
    for w in (0, 30):
        uv, f, s = flatten(a, w)
        assert s["optimized"]["rms_pct"] < 0.05
        assert angle_error(a, uv, f) < 0.05


def test_angle_weight_rejects_bad_values():
    for w in (-1, np.nan):
        with pytest.raises(ValueError):
            flatten(curved(), w)
