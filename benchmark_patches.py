"""Compare charts on the four traced patches in evidence/Papyrus-Review.zip.

Run: pip install libigl==2.6.3 && python benchmark_patches.py [out.json]
No CT, weights or network are needed. Geometry is CC BY-NC 4.0, see NOTICE.txt
inside the archive.
"""

import io, json, sys, zipfile
from pathlib import Path
import igl
import numpy as np
from unroll import flatten

ARCHIVE = Path(__file__).with_name("evidence") / "Papyrus-Review.zip"
WEIGHTS = (0, 0.1, 0.3, 1, 3, 10, 30, 100)


def load(stream):
    v, f = [], []
    for line in io.TextIOWrapper(stream):
        if line.startswith("v "):
            v.append([float(k) for k in line.split()[1:]])
        elif line.startswith("f ") and not f:
            f = [int(k.split("/")[0]) - 1 for k in line.split()[1:]]
    return np.array(v).reshape(-1, f[2] - f[1], 3)


def measure(a, uv, f):
    """Edge RMS %, normalized area MAE %, mean absolute angle error in degrees."""
    p = a.reshape(-1, 3)
    top, bottom = np.split(f, 2)
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]], np.c_[top[:, 1], bottom[:, 2]]])
    i, j = np.unique(np.sort(e, axis=1), axis=0).T

    def size(q):
        return np.linalg.norm(q[i] - q[j], axis=1)

    def area(q):
        d = q[f][:, 1:] - q[f][:, :1]
        return np.sqrt(np.maximum(0, np.linalg.det(d @ d.transpose(0, 2, 1)))) / 2

    def angles(q):
        t = q[f]
        x, y = t - np.roll(t, 1, axis=1), t - np.roll(t, -1, axis=1)
        c = (x * y).sum(2) / np.linalg.norm(x, axis=2) / np.linalg.norm(y, axis=2)
        return np.degrees(np.arccos(np.clip(c, -1, 1)))

    r = size(uv) / size(p)
    uv = uv * (r.sum() / (r @ r))
    s, t = area(uv), area(p)
    return [
        float(np.sqrt(np.mean((size(uv) / size(p) - 1) ** 2)) * 100),
        float(np.mean(abs(s / s.sum() * t.sum() / t - 1)) * 100),
        float(np.mean(abs(angles(uv) - angles(p)))),
    ]


def lscm(a, f):
    p = np.ascontiguousarray(a.reshape(-1, 3), dtype=float)
    anchors = np.array([0, a.shape[1] - 1], dtype=np.int64)
    return igl.lscm(p, f.astype(np.int64), anchors, np.array([[0.0, 0.0], [1.0, 0.0]]))[0]


if __name__ == "__main__":
    out = {}
    with zipfile.ZipFile(ARCHIVE) as z:
        for name in sorted(n for n in z.namelist() if n.endswith("sheet.obj")):
            with z.open(name) as stream:
                a = load(stream)
            rows = {}
            for w in WEIGHTS:
                uv, f, _ = flatten(a, w)
                rows[f"angle_weight={w:g}"] = measure(a, uv, f)
            rows["lscm"] = measure(a, lscm(a, f), f)
            out[Path(name).parent.name] = rows
            for k, v in rows.items():
                print(f"{Path(name).parent.name:12} {k:18} " + " ".join(f"{q:.4f}" for q in v))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
