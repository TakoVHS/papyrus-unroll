"""Optional: pip install libigl. Compare scaled LSCM to the metric chart."""

import igl, json
from pathlib import Path
import numpy as np
from matplotlib.tri import Triangulation
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates
from PIL import Image

if __package__:
    from .unroll import flatten
else:
    from unroll import flatten


def benchmark(a, folder):
    folder = Path(folder)
    uv, f, _ = flatten(a)
    p = np.ascontiguousarray(a.reshape(-1, 3), dtype=float)
    anchors = np.array([0, a.shape[1] - 1], dtype=np.int64)
    ls, _ = igl.lscm(p, f.astype(np.int64), anchors, np.array([[0.0, 0.0], [1.0, 0.0]]))
    top, bottom = np.split(f, 2)
    e = np.vstack(
        [f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]], np.c_[top[:, 1], bottom[:, 2]]]
    )
    i, j = np.unique(np.sort(e, axis=1), axis=0).T

    def size(v):
        return np.linalg.norm(v[i] - v[j], axis=1)

    ratio = size(ls) / size(p)
    ls *= ratio.sum() / (ratio @ ratio)
    ls -= ls.min(0)

    def area(v):
        t = v[f]
        d = t[:, 1:] - t[:, :1]
        return np.sqrt(np.maximum(0, np.linalg.det(d @ d.transpose(0, 2, 1)))) / 2

    def stats(v):
        a1, a2 = area(v), area(p)
        return [
            float(np.sqrt(np.mean((size(v) / size(p) - 1) ** 2)) * 100),
            float(np.mean(abs(a1 / a1.sum() * a2.sum() / a2 - 1)) * 100),
        ]

    def angles(v):
        t = v[f]
        x = t - np.roll(t, 1, axis=1)
        y = t - np.roll(t, -1, axis=1)
        return np.degrees(
            np.arccos(
                np.clip(
                    (x * y).sum(2)
                    / np.linalg.norm(x, axis=2)
                    / np.linalg.norm(y, axis=2),
                    -1,
                    1,
                )
            )
        )

    metrics = {"lscm": stats(ls), "metric": stats(uv)}
    for k, v in [("lscm", ls), ("metric", uv)]:
        metrics[k].append(float(np.mean(abs(angles(v) - angles(p)))))
    (folder / "benchmark.json").write_text(json.dumps(metrics, indent=2))
    tex = np.array(Image.open(folder / "texture.png"))
    grid = Triangulation(*ls.T, triangles=f)
    w, h = np.ceil(ls.max(0)).astype(int) + 1
    yy, xx = np.indices((h, w))
    idx = grid.get_trifinder()(xx, yy)
    good = idx >= 0
    t = ls[f]
    inv = np.linalg.inv((t[:, 1:] - t[:, :1]).transpose(0, 2, 1))
    ab = np.einsum(
        "nij,nj->ni", inv[idx[good]], np.c_[xx[good], yy[good]] - t[idx[good], 0]
    )
    xy = np.einsum("ni,nij->nj", np.c_[1 - ab.sum(1), ab], uv[f[idx[good]]])
    alt = np.zeros((h, w), np.uint8)
    alt[good] = map_coordinates(tex, xy[:, ::-1].T, order=1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    for axis, img, label, vals in zip(
        axes, [alt, tex], ["LSCM (resampled)", "Metric UV"], metrics.values()
    ):
        axis.imshow(img, cmap="gray", vmin=0, vmax=255)
        axis.axis("off")
        axis.set_title(f"{label} | edge RMS {vals[0]:.3f}% | area MAE {vals[1]:.3f}%")
    fig.savefig(folder / "lscm.png", dpi=135)
    plt.close(fig)
    return metrics
