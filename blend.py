"""Blend overlapping ink-prediction windows and compare blending rules fairly.

Manifest (JSON), paths relative to the manifest file:
  {"windows": [{"segment": ID, "y": 0, "x": 64, "scores": "w.npy"}, ...],
   "tiles":   [{"segment": ID, "y": 0, "x": 0, "ref": "t.npz"}, ...]}
scores: float (S, D, H, W), probabilities for S seeds and D depth positions.
ref:    npz with bool arrays mask and truth of one tile. Only mask is scored.
y, x:   top-left pixel in the segment chart. ID must identify scan and segment.

python blend.py manifest.json outdir
"""

import csv, json, sys
from pathlib import Path
import numpy as np


def weights(name, h, w):
    """Strictly positive window weights, so a single window is always usable."""
    if name == "equal":
        return np.ones((h, w))
    if name == "hann":
        return np.outer(np.hanning(h + 2)[1:-1], np.hanning(w + 2)[1:-1])
    raise ValueError(f"Unknown rule {name}")


def edge_distance(h, w):
    y, x = np.indices((h, w))
    return np.minimum(np.minimum(y, h - 1 - y), np.minimum(x, w - 1 - x))


def overlap(a, b, n, m):
    """Overlapping range in tile coordinates and window coordinates."""
    lo, hi = max(a, b), min(a + n, b + m)
    return (slice(lo - a, hi - a), slice(lo - b, hi - b)) if hi > lo else None


def blend(tile, shape, windows, rule):
    """tile (y, x), shape (h, w), windows [(y, x, scores)] -> (S, D, h, w)."""
    total = None
    norm = np.zeros(shape)
    for y, x, s in windows:
        v = overlap(tile[0], y, shape[0], s.shape[-2])
        u = overlap(tile[1], x, shape[1], s.shape[-1])
        if v is None or u is None:
            continue
        k = rule(*s.shape[-2:]) if callable(rule) else weights(rule, *s.shape[-2:])
        if total is None:
            total = np.zeros((*s.shape[:-2], *shape))
        k = k[v[1], u[1]]
        total[..., v[0], u[0]] += s[..., v[1], u[1]] * k
        norm[v[0], u[0]] += k
    if total is None:
        raise ValueError("No window covers the tile")
    with np.errstate(invalid="ignore"):
        return np.where(norm > 0, total / norm, np.nan)


def counts(truth, score, threshold=0.5):
    return np.bincount(2 * truth.astype(int) + (score > threshold), minlength=4)


def rates(c):
    tn, fp, fn, tp = (float(k) for k in c)
    return {
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "fpr": fp / max(tn + fp, 1),
        "recall": tp / max(tp + fn, 1),
    }


def average_precision(truth, score):
    if not truth.any():
        return float("nan")
    order = np.argsort(-score, kind="stable")
    t, s = truth[order], score[order]
    last = np.r_[s[1:] != s[:-1], True]
    tp = np.cumsum(t)[last]
    n = np.flatnonzero(last) + 1
    return float(np.sum(np.diff(np.r_[0, tp]) * tp / n) / tp[-1])


def edge_profile(pairs, width=8):
    """Brier error of single windows by distance to the window edge.

    pairs: [(scores (H, W), truth, mask)]. A flat profile favours equal weights,
    which average more evidence. A profile rising at the edge favours tapering.
    """
    err, num = {}, {}
    for s, t, m in pairs:
        ring = edge_distance(*s.shape) // width
        for r in np.unique(ring[m]):
            q = m & (ring == r)
            err[r] = err.get(r, 0) + float(np.sum((s[q] - t[q]) ** 2))
            num[r] = num.get(r, 0) + int(q.sum())
    return {int(r) * width: err[r] / num[r] for r in sorted(err)}


def load(manifest):
    path = Path(manifest)
    spec = json.loads(path.read_text())
    seen, windows, tiles = set(), {}, []
    for w in spec["windows"]:
        key = (w["segment"], w["y"], w["x"])
        if key in seen:
            raise ValueError(f"Duplicate window {key}")
        seen.add(key)
        s = np.load(path.parent / w["scores"]).astype(float)
        if s.ndim != 4 or not np.isfinite(s).all() or s.min() < 0 or s.max() > 1:
            raise ValueError(f"Bad scores {key}")
        windows.setdefault(w["segment"], []).append((w["y"], w["x"], s))
    covered = {}
    for t in spec["tiles"]:
        r = np.load(path.parent / t["ref"])
        mask, truth = r["mask"], r["truth"]
        if mask.dtype != bool or truth.dtype != bool or mask.shape != truth.shape:
            raise ValueError("mask and truth must be equal-shape bool arrays")
        for y0, x0, h, w in covered.setdefault(t["segment"], []):
            if overlap(t["y"], y0, mask.shape[0], h) and overlap(t["x"], x0, mask.shape[1], w):
                raise ValueError("Tiles overlap, pixels would be counted twice")
        covered[t["segment"]].append((t["y"], t["x"], *mask.shape))
        tiles.append((t["segment"], t["y"], t["x"], mask, truth))
    return windows, tiles


def compare(manifest, rules=("equal", "hann")):
    """Per-segment rows with identical pixels for every rule."""
    windows, tiles = load(manifest)
    data, pairs = {}, {}
    for seg, y, x, mask, truth in tiles:
        maps = {r: blend((y, x), mask.shape, windows[seg], r).mean((0, 1)) for r in rules}
        m = mask & np.all([np.isfinite(v) for v in maps.values()], axis=0)
        d = data.setdefault(seg, {r: [] for r in (*rules, "truth")})
        d["truth"].append(truth[m])
        for r in rules:
            d[r].append(maps[r][m])
        for wy, wx, s in windows[seg]:
            v = overlap(wy, y, s.shape[-2], mask.shape[0])
            u = overlap(wx, x, s.shape[-1], mask.shape[1])
            if v is None or u is None:
                continue
            mm = np.zeros(s.shape[-2:], bool)
            tt = mm.copy()
            mm[v[0], u[0]] = mask[v[1], u[1]]
            tt[v[0], u[0]] = truth[v[1], u[1]]
            pairs.setdefault(seg, []).append((s.mean((0, 1)), tt, mm))
    rows, profiles = [], {}
    for seg, d in data.items():
        t = np.concatenate(d["truth"])
        for r in rules:
            p = np.concatenate(d[r])
            rows.append(
                {"segment": seg, "rule": r, "pixels": len(t), **rates(counts(t, p)),
                 "ap": average_precision(t, p), "brier": float(np.mean((p - t) ** 2))}
            )
        profiles[seg] = edge_profile(pairs[seg])
    return rows, profiles


def summary(rows, profiles, center=40):
    """Per segment: edge/center error ratio and Hann minus equal for AP and F1.

    threshold_effect marks segments where AP and F1 disagree on the better rule,
    so the F1 difference at 0.5 does not reflect better ranking of pixels.
    """
    by = {(r["segment"], r["rule"]): r for r in rows}
    out = []
    for seg, p in profiles.items():
        inner = [v for k, v in p.items() if k >= center]
        hann, equal = by[seg, "hann"], by[seg, "equal"]
        ap, f1 = hann["ap"] - equal["ap"], hann["f1"] - equal["f1"]
        usable = 0 in p and inner and np.mean(inner) > 0
        out.append(
            {"segment": seg, "edge_to_center": p[0] / float(np.mean(inner)) if usable else None,
             "ap_hann_minus_equal": ap, "f1_hann_minus_equal": f1,
             "threshold_effect": bool(np.isfinite(ap) and ap * f1 < 0)}
        )
    return out


if __name__ == "__main__":
    rows, profiles = compare(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=False)
    with (out / "segments.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    (out / "edge-profile.json").write_text(json.dumps(profiles, indent=2) + "\n")
    brief = summary(rows, profiles)
    (out / "summary.json").write_text(json.dumps(brief, indent=2) + "\n")
    for r in (*rows, *brief):
        print(r)
