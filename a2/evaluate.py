Papyrus Unroll A2: independent held-out ink detection validation.

Paired evaluation engine comparing metric UV flattening vs LSCM on independently
labeled, held-out papyrus surfaces.

Primary endpoint: paired difference in average precision (PR-AUC).
Secondary: precision, recall, F1 at an independently fixed threshold, geometric
distortion (edge RMS, area MAE), and coverage. Uncertainty via spatial block
bootstrap with sensitivity to block size. Per-surface results, negative results
and exclusions are reported.

No CT volumes, model weights, or labels are committed here. External data is
referenced by identifier + hash only (see A2-PROTOCOL.md).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


def pr_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Average precision (area under the precision-recall curve)."""
    scores = np.asarray(scores, dtype=float).ravel()
    labels = np.asarray(labels, dtype=int).ravel().clip(0, 1)
    n_pos = int(labels.sum())
    if n_pos == 0 or scores.size == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    labels_sorted = labels[order]
    tp = np.cumsum(labels_sorted)
    fp = np.cumsum(1 - labels_sorted)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    ap = float(np.sum((recall - recall_prev) * precision))
    return float(np.clip(ap, 0.0, 1.0))


def metrics_at_threshold(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    scores = np.asarray(scores, dtype=float).ravel()
    labels = np.asarray(labels, dtype=int).ravel().clip(0, 1)
    pred = (scores >= threshold).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    support = int(labels.sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / support if support > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": support,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def _block_index_1d(n_points: int, block_size: int) -> np.ndarray:
    return np.arange(n_points) // max(1, int(block_size))


def block_bootstrap(metric_scores, lscm_scores, labels, mask, block_size, n_boot, seed=0, threshold=0.5, metric="pr_auc_diff") -> dict:
    metric_scores = np.asarray(metric_scores, dtype=float).ravel()
    lscm_scores = np.asarray(lscm_scores, dtype=float).ravel()
    labels = np.asarray(labels, dtype=int).ravel().clip(0, 1)
    mask = np.asarray(mask, dtype=bool).ravel()
    valid = mask & (labels >= 0)
    idx = np.nonzero(valid)[0]
    n_points = int(idx.size)
    if n_points == 0:
        return {"block_size": int(block_size), "n_boot": int(n_boot), "n_blocks": 0, "n_points": 0, "observed": 0.0, "ci_low": 0.0, "ci_high": 0.0, "distribution": [], "metric": metric}
    bids = _block_index_1d(n_points, block_size)
    n_blocks = int(bids.max()) + 1
    rng = np.random.default_rng(seed)
    def paired_diff(sel):
        ms = metric_scores[sel]
        ls = lscm_scores[sel]
        lb = labels[sel]
        if metric == "pr_auc_diff":
            return pr_auc(ms, lb) - pr_auc(ls, lb)
        elif metric == "f1_diff":
            return metrics_at_threshold(ms, lb, threshold)["f1"] - metrics_at_threshold(ls, lb, threshold)["f1"]
        else:
            raise ValueError(f"unknown metric {metric}")
    observed = float(paired_diff(idx))
    dist = []
    for _ in range(n_boot):
        chosen_blocks = rng.integers(0, n_blocks, size=n_blocks)
        sel_blocks = np.isin(bids, chosen_blocks)
        sel = idx[sel_blocks]
        if sel.size == 0:
            dist.append(0.0)
            continue
        dist.append(float(paired_diff(sel)))
    dist = np.asarray(dist, dtype=float)
    ci_low = float(np.percentile(dist, 2.5))
    ci_high = float(np.percentile(dist, 97.5))
    return {
        "block_size": int(block_size),
        "n_boot": int(n_boot),
        "n_blocks": int(n_blocks),
        "n_points": int(n_points),
        "observed": float(observed),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_contains_zero": bool(ci_low <= 0.0 <= ci_high),
        "distribution": dist.tolist(),
        "metric": metric,
    }


def edge_rms_and_area_mae(uv, faces, xyz) -> dict:
    uv = np.asarray(uv, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
    p = xyz
    edge_pairs = np.unique(np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    i, j = edge_pairs[:, 0], edge_pairs[:, 1]
    def size(v):
        return np.linalg.norm(v[i] - v[j], axis=1)
    s_uv = size(uv)
    s_p = size(p)
    ratio = s_uv / s_p
    _scale = ratio.sum() / (ratio @ ratio) if (ratio @ ratio) > 0 else 1.0
    rms_pct = float(np.sqrt(np.mean((s_uv / s_p - 1.0) ** 2)) * 100)
    def area(v):
        t = v[faces]
        cross = np.cross(t[:, 0] - t[:, 1], t[:, 2] - t[:, 1])
        return 0.5 * np.linalg.norm(cross, axis=1)
    a_uv = area(uv)
    a_p = area(p)
    a_uv_n = a_uv / a_uv.sum() * a_p.sum() if a_uv.sum() > 0 else a_uv
    area_mae = float(np.mean(np.abs(a_uv_n / a_p - 1.0)) * 100) if a_p.sum() > 0 else 0.0
    return {"edge_rms_pct": rms_pct, "area_mae_pct": area_mae}


def coverage(mask) -> float:
    mask = np.asarray(mask, dtype=bool)
    return float(mask.mean()) if mask.size else 0.0


@dataclass
class SurfaceResult:
    surface_id: str
    n_labeled: int
    n_pos: int
    n_neg: int
    threshold: float
    metric_pr_auc: float
    lscm_pr_auc: float
    pr_auc_diff: float
    metric: dict
    lscm: dict
    bootstrap: dict
    geometry_metric: dict
    geometry_lscm: dict
    coverage_metric: float
    coverage_lscm: float
    eligible: bool = True
    exclusion_reason: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "surface_id": self.surface_id,
            "eligible": self.eligible,
            "exclusion_reason": self.exclusion_reason,
            "n_labeled": self.n_labeled,
            "n_pos": int(self.n_pos),
            "n_neg": int(self.n_neg),
            "threshold": self.threshold,
            "metric_pr_auc": self.metric_pr_auc,
            "lscm_pr_auc": self.lscm_pr_auc,
            "pr_auc_diff": self.pr_auc_diff,
            "metric": self.metric,
            "lscm": self.lscm,
            "bootstrap": self.bootstrap,
            "geometry_metric": self.geometry_metric,
            "geometry_lscm": self.geometry_lscm,
            "coverage_metric": self.coverage_metric,
            "coverage_lscm": self.coverage_lscm,
        }


def evaluate_surface(surface_id, metric_scores, lscm_scores, labels, mask, *, threshold=0.5, block_sizes=(8, 16, 32), n_boot=200, seed=20261217, uv_metric=None, faces_metric=None, xyz_metric=None, uv_lscm=None, faces_lscm=None, xyz_lscm=None, eligible=True, exclusion_reason=None) -> SurfaceResult:
    metric_scores = np.asarray(metric_scores, dtype=float).ravel()
    lscm_scores = np.asarray(lscm_scores, dtype=float).ravel()
    labels = np.asarray(labels, dtype=int).ravel().clip(0, 1)
    mask = np.asarray(mask, dtype=bool).ravel()
    if not eligible:
        return SurfaceResult(surface_id=surface_id, n_labeled=0, n_pos=0, n_neg=0, threshold=threshold, metric_pr_auc=0.0, lscm_pr_auc=0.0, pr_auc_diff=0.0, metric={}, lscm={}, bootstrap={}, geometry_metric={}, geometry_lscm={}, coverage_metric=0.0, coverage_lscm=0.0, eligible=False, exclusion_reason=exclusion_reason)
    sel = np.nonzero(mask)[0]
    n_labeled = int(sel.size)
    n_pos = int(labels[sel].sum()) if n_labeled else 0
    n_neg = n_labeled - n_pos
    m_pr = pr_auc(metric_scores[sel], labels[sel]) if n_labeled else 0.0
    l_pr = pr_auc(lscm_scores[sel], labels[sel]) if n_labeled else 0.0
    diff = m_pr - l_pr
    metric_thr = metrics_at_threshold(metric_scores[sel], labels[sel], threshold) if n_labeled else {}
    lscm_thr = metrics_at_threshold(lscm_scores[sel], labels[sel], threshold) if n_labeled else {}
    bootstrap = {}
    for bs in block_sizes:
        bootstrap[f"block_{bs}"] = block_bootstrap(metric_scores, lscm_scores, labels, mask, block_size=bs, n_boot=n_boot, seed=seed, threshold=threshold, metric="pr_auc_diff")
    geom_metric = {}
    geom_lscm = {}
    if uv_metric is not None and faces_metric is not None and xyz_metric is not None:
        geom_metric = edge_rms_and_area_mae(uv_metric, faces_metric, xyz_metric)
    if uv_lscm is not None and faces_lscm is not None and xyz_lscm is not None:
        geom_lscm = edge_rms_and_area_mae(uv_lscm, faces_lscm, xyz_lscm)
    return SurfaceResult(surface_id=surface_id, n_labeled=n_labeled, n_pos=n_pos, n_neg=n_neg, threshold=threshold, metric_pr_auc=float(m_pr), lscm_pr_auc=float(l_pr), pr_auc_diff=float(diff), metric=metric_thr, lscm=lscm_thr, bootstrap=bootstrap, geometry_metric=geom_metric, geometry_lscm=geom_lscm, coverage_metric=float(coverage(mask)), coverage_lscm=float(coverage(mask)), eligible=True, exclusion_reason=None)


def summarize(results) -> dict:
    eligible = [r.to_dict() if hasattr(r, "to_dict") else r for r in results if getattr(r, "eligible", True)]
    diffs = [r["pr_auc_diff"] for r in eligible if "pr_auc_diff" in r]
    return {
        "n_surfaces": len(eligible),
        "mean_pr_auc_diff": float(np.mean(diffs)) if diffs else 0.0,
        "median_pr_auc_diff": float(np.median(diffs)) if diffs else 0.0,
        "n_improved": int(sum(1 for d in diffs if d > 0)) if diffs else 0,
        "n_worsened": int(sum(1 for d in diffs if d < 0)) if diffs else 0,
        "n_unchanged": int(sum(1 for d in diffs if d == 0)) if diffs else 0,
        "surfaces": eligible,
    }


def write_results(summary: dict, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2))
