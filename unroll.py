"""Unroll a rectangular, isotropic tifxyz patch into a metric UV chart."""

import argparse, json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.ndimage import map_coordinates
from matplotlib.tri import Triangulation
from PIL import Image


def read(path):
    a = np.stack(
        [np.array(Image.open(Path(path) / (k + ".tif")), dtype=float) for k in "xyz"],
        -1,
    )
    if not np.isfinite(a).all() or (a == -1).all(-1).any():
        raise ValueError("Select a complete rectangular sheet patch without holes")
    return a


def _conformal(p, f):
    """Per-triangle gradient operators and area weights of the 3D mesh."""
    a, b, c = p[f].transpose(1, 0, 2)
    x1 = np.linalg.norm(b - a, axis=1)
    ex = (b - a) / x1[:, None]
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1)
    ey = np.cross(n / area[:, None], ex)
    x2, y2 = ((c - a) * ex).sum(1), ((c - a) * ey).sum(1)
    gx = np.c_[-1 / x1, 1 / x1, 0 * x1]
    gy = np.c_[(x2 / x1 - 1) / y2, -x2 / (x1 * y2), 1 / y2]
    row = np.repeat(np.arange(len(f)), 3)
    shape = (len(f), len(p))
    return (
        csr_matrix((gx.ravel(), (row, f.ravel())), shape),
        csr_matrix((gy.ravel(), (row, f.ravel())), shape),
        area / area.sum(),
    )


def flatten(a, angle_weight=0.0):
    """Metric chart. angle_weight > 0 trades edge length for angle preservation."""
    if not np.isfinite(angle_weight) or angle_weight < 0:
        raise ValueError("Invalid angle weight")
    h, w, _ = a.shape
    if min(h, w) < 2 or not np.isfinite(a).all():
        raise ValueError("Invalid patch")
    ids = np.arange(h * w).reshape(h, w)
    tl, tr, bl, br = [
        b.ravel() for b in [ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]]
    ]
    faces = np.vstack([np.c_[tl, tr, br], np.c_[tl, br, bl]])
    i, j = np.vstack(
        [
            np.c_[ids[:, :-1].ravel(), ids[:, 1:].ravel()],
            np.c_[ids[:-1].ravel(), ids[1:].ravel()],
            np.c_[tl, br],
            np.c_[tr, bl],
        ]
    ).T
    p = a.reshape(-1, 3)
    length = np.linalg.norm(p[i] - p[j], axis=1)
    if length.min() < 1e-7:
        raise ValueError("Collapsed edge")
    pitch = np.median(length[: h * (w - 1) + (h - 1) * w])
    target = length / pitch
    seed = np.indices((h, w))[::-1].reshape(2, -1).T.astype(float)

    def errors(x):
        d = x.reshape(-1, 2)[i] - x.reshape(-1, 2)[j]
        l = np.linalg.norm(d, axis=1)
        e = l / target - 1
        return d, l, e

    def objective(x):
        d, l, e = errors(x)
        r = (e / (target * np.maximum(l, 1e-10)))[:, None] * d
        g = np.zeros_like(seed)
        np.add.at(g, i, r)
        np.add.at(g, j, -r)
        return 0.5 * np.sum(e * e), g.ravel()

    result = minimize(
        objective,
        seed.ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 1500, "gtol": 1e-7},
    )
    if not result.success:
        raise ValueError(result.message)
    x = result.x.reshape(-1, 2)
    if angle_weight:
        gx, gy, area = _conformal(p / pitch, faces)

        def combined(z):
            q = z.reshape(-1, 2)
            d, l, e = errors(q)
            r = (2 * e / (target * np.maximum(l, 1e-10)) / len(i))[:, None] * d
            g = np.zeros_like(q)
            np.add.at(g, i, r)
            np.add.at(g, j, -r)
            c = gx @ q[:, 0] - gy @ q[:, 1]
            s = gy @ q[:, 0] + gx @ q[:, 1]
            value = np.mean(e * e) + angle_weight * np.sum(area * (c * c + s * s))
            g[:, 0] += 2 * angle_weight * (gx.T @ (area * c) + gy.T @ (area * s))
            g[:, 1] += 2 * angle_weight * (gx.T @ (area * s) - gy.T @ (area * c))
            return 1e4 * value, 1e4 * g.ravel()

        result = minimize(
            combined,
            x.ravel(),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 20000, "maxfun": 40000, "gtol": 1e-7, "ftol": 1e-14},
        )
        # At round-off the line search may stop early. Accept a stationary point only.
        if not result.success and np.abs(result.jac).max() > 1e-4:
            raise ValueError(result.message)
        x = result.x.reshape(-1, 2)
        ratio = errors(x)[1] / target
        x *= ratio.sum() / (ratio @ ratio)
    u, v, t = x[faces].transpose(1, 0, 2)
    if np.any(np.linalg.det(np.stack([v - u, t - u], axis=1)) <= 0):
        raise ValueError("UV fold detected")

    def metric(points):
        e = errors(points)[2]
        return {
            "rms_pct": float(np.sqrt(np.mean(e * e)) * 100),
            "p95_pct": float(np.percentile(abs(e), 95) * 100),
        }

    return (
        (x - x.min(0)) * pitch,
        faces,
        {
            "regular": metric(seed),
            "optimized": metric(x),
            "vertices": len(x),
            "triangles": len(faces),
            "angle_weight": float(angle_weight),
        },
    )


def chart(a, step=1, angle_weight=0.0):
    if step <= 0:
        raise ValueError("Invalid pitch")
    uv, f, stats = flatten(a, angle_weight)
    uv /= step
    tri = Triangulation(*uv.T, triangles=f)
    w, h = (np.ceil(uv.max(0) / 4).astype(int) + 1) * 4
    if int(w) * int(h) > 8000000:
        raise ValueError("Crop or increase step")
    y, x = np.indices((h, w))
    idx = tri.get_trifinder()(x, y)
    ok = idx >= 0
    face = f[idx[ok]]
    points = np.c_[x[ok], y[ok]]
    t = uv[f]
    inv = np.linalg.inv((t[:, 1:] - t[:, :1]).transpose(0, 2, 1))
    ab = np.einsum("nij,nj->ni", inv[idx[ok]], points - t[idx[ok], 0])
    weights = np.c_[1 - ab.sum(1), ab]

    def interpolate(p):
        out = np.full((h, w, 3), np.nan, dtype="f")
        out[ok] = np.einsum("ni,nij->nj", weights, p.reshape(-1, 3)[face])
        return out

    xyz = interpolate(a)
    dy, dx = np.gradient(a, axis=(0, 1))
    n = interpolate(np.cross(dx, dy))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    if not np.isfinite(n[ok]).all():
        raise ValueError("Degenerate normal")
    return xyz, n, ok, uv, f, stats


def render(a, ct, origin, out, step=1, voxel_um=2.399, radius=32, angle_weight=0.0):
    if radius < 0 or ct.ndim != 3 or voxel_um <= 0:
        raise ValueError("Invalid sampling")
    xyz, n, mask, uv, f, stats = chart(a, step, angle_weight)
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    h, w = mask.shape
    stats.update(
        pixel_um=step * voxel_um, shape=[2 * radius + 1, h, w], pixels=int(mask.sum())
    )
    np.savez_compressed(out / "chart.npz", xyz=xyz, normal=n, valid=mask)
    vol = np.lib.format.open_memmap(
        out / "surface.npy", mode="w+", dtype="float32", shape=(2 * radius + 1, h, w)
    )
    good = mask.copy()
    for i, offset in enumerate(range(-radius, radius + 1)):
        ijk = (xyz + n * offset - origin)[..., ::-1]
        vol[i] = map_coordinates(
            ct, np.moveaxis(ijk, -1, 0), order=1, output=np.float32, cval=np.nan
        )
        good &= np.isfinite(vol[i])
    vol.flush()
    stats["complete_profiles"] = int(good.sum())
    if not good.any():
        raise ValueError("CT does not cover chart, check XYZ origin")
    np.save(out / "complete.npy", good)
    texture = np.zeros_like(mask, dtype=np.uint8)
    mid = vol[max(0, radius - 4) : radius + 5].mean(0)
    low, high = np.percentile(mid[good], [1, 99])
    texture[good] = np.clip((mid[good] - low) * 255 / max(high - low, 1e-6), 0, 255)
    Image.fromarray(texture).save(out / "texture.png")
    with open(out / "sheet.obj", "w") as file:
        file.write("mtllib sheet.mtl\nusemtl papyrus\n")
        np.savetxt(file, a.reshape(-1, 3), fmt="v %.6f %.6f %.6f")
        np.savetxt(
            file,
            np.c_[(uv[:, 0] + 0.5) / w, 1 - (uv[:, 1] + 0.5) / h],
            fmt="vt %.9f %.9f",
        )
        for face in f + 1:
            file.write("f " + " ".join(f"{k}/{k}" for k in face) + "\n")
    (out / "sheet.mtl").write_text("newmtl papyrus\nKd 1 1 1\nmap_Kd texture.png\n")
    (out / "metrics.json").write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tifxyz")
    p.add_argument("volume")
    p.add_argument("output")
    p.add_argument("--origin", type=int, nargs=3, required=True)
    p.add_argument("--step", type=float, default=1)
    p.add_argument("--voxel-um", type=float, default=2.399)
    p.add_argument("--radius", type=int, default=32)
    p.add_argument(
        "--angle-weight",
        type=float,
        default=0.0,
        help="0 keeps the v0.1 length objective; 1 is a compromise; 30 is near LSCM angles",
    )
    arg = p.parse_args()
    print(
        render(
            read(arg.tifxyz),
            np.load(arg.volume, mmap_mode="r"),
            arg.origin,
            arg.output,
            arg.step,
            arg.voxel_um,
            arg.radius,
            arg.angle_weight,
        )
    )
