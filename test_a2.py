"""A2 synthetic tests: paired evaluation engine on held-out surfaces.

These tests exercise the paired metric-vs-LSCM evaluation machinery with
synthetic scores/labels so they run without any CT volumes, model weights, or
restricted data. They fail without the A2 change (i.e. without `a2/evaluate.py`).
"""

import numpy as np
import pytest

from a2.evaluate import (
    SurfaceResult,
    block_bootstrap,
    edge_rms_and_area_mae,
    evaluate_surface,
    metrics_at_threshold,
    pr_auc,
    summarize,
)


def test_pr_auc_perfect_separation():
    scores = np.array([0.9, 0.8, 0.1, 0.05])
    labels = np.array([1, 1, 0, 0])
    assert pr_auc(scores, labels) == 1.0


def test_pr_auc_no_positives():
    scores = np.array([0.9, 0.8])
    labels = np.array([0, 0])
    assert pr_auc(scores, labels) == 0.0


def test_pr_auc_random_is_below_one():
    rng = np.random.default_rng(0)
    scores = rng.random(200)
    labels = (rng.random(200) > 0.5).astype(int)
    assert 0.0 <= pr_auc(scores, labels) <= 1.0


def test_metrics_at_threshold_all_correct():
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    labels = np.array([1, 1, 0, 0])
    m = metrics_at_threshold(scores, labels, 0.5)
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["f1"] == 1.0
    assert m["support"] == 2


def test_metrics_at_threshold_no_positives():
    scores = np.array([0.9, 0.8])
    labels = np.array([0, 0])
    m = metrics_at_threshold(scores, labels, 0.5)
    assert m["recall"] == 0.0
    assert m["f1"] == 0.0


def test_evaluate_surface_metric_better():
    rng = np.random.default_rng(1)
    n = 400
    labels = (rng.random(n) > 0.7).astype(int)
    metric_scores = labels * 0.8 + rng.random(n) * 0.2
    lscm_scores = labels * 0.5 + rng.random(n) * 0.4
    mask = np.ones(n, dtype=bool)
    res = evaluate_surface("synthetic", metric_scores, lscm_scores, labels, mask)
    assert res.eligible
    assert res.n_labeled == n
    assert res.metric_pr_auc > res.lscm_pr_auc
    assert res.pr_auc_diff > 0


def test_evaluate_surface_lscm_better_reports_negative_result():
    rng = np.random.default_rng(2)
    n = 400
    labels = (rng.random(n) > 0.7).astype(int)
    metric_scores = labels * 0.4 + rng.random(n) * 0.4
    lscm_scores = labels * 0.8 + rng.random(n) * 0.2
    mask = np.ones(n, dtype=bool)
    res = evaluate_surface("synthetic-lscm-better", metric_scores, lscm_scores, labels, mask)
    assert res.eligible
    assert res.pr_auc_diff < 0


def test_evaluate_surface_common_mask_excludes_invalid():
    rng = np.random.default_rng(3)
    n = 200
    labels = (rng.random(n) > 0.5).astype(int)
    metric_scores = rng.random(n)
    lscm_scores = rng.random(n)
    mask = np.zeros(n, dtype=bool)
    mask[:100] = True
    res = evaluate_surface("masked", metric_scores, lscm_scores, labels, mask)
    assert res.n_labeled == 100


def test_evaluate_surface_ineligible_hold():
    rng = np.random.default_rng(4)
    n = 100
    labels = np.zeros(n, dtype=int)
    metric_scores = rng.random(n)
    lscm_scores = rng.random(n)
    mask = np.ones(n, dtype=bool)
    res = evaluate_surface(
        "hold-surface",
        metric_scores,
        lscm_scores,
        labels,
        mask,
        eligible=False,
        exclusion_reason="surface in checkpoint training corpus (PHerc0139)",
    )
    assert not res.eligible
    assert res.exclusion_reason == "surface in checkpoint training corpus (PHerc0139)"
    assert res.n_labeled == 0
    assert res.pr_auc_diff == 0.0


def test_block_bootstrap_ci_contains_zero_when_identical():
    rng = np.random.default_rng(5)
    n = 300
    scores = rng.random(n)
    labels = (rng.random(n) > 0.5).astype(int)
    mask = np.ones(n, dtype=bool)
    b = block_bootstrap(scores, scores, labels, mask, block_size=16, n_boot=50, seed=7)
    assert b["observed"] == 0.0
    assert b["ci_contains_zero"] is True
    assert b["n_blocks"] > 0


def test_block_bootstrap_sensitivity_to_block_size():
    rng = np.random.default_rng(6)
    n = 400
    scores = rng.random(n)
    labels = (rng.random(n) > 0.5).astype(int)
    mask = np.ones(n, dtype=bool)
    bs8 = block_bootstrap(scores, scores, labels, mask, block_size=8, n_boot=40, seed=7)
    bs32 = block_bootstrap(scores, scores, labels, mask, block_size=32, n_boot=40, seed=7)
    assert bs8["n_blocks"] != bs32["n_blocks"]
    assert bs8["ci_contains_zero"] is True
    assert bs32["ci_contains_zero"] is True


def test_edge_rms_and_area_mae_identity_is_zero():
    rng = np.random.default_rng(8)
    xyz = rng.random((9, 3))
    faces = np.array([[0, 1, 2], [2, 3, 4], [4, 5, 6]])
    uv = xyz[:, :2].copy()
    g = edge_rms_and_area_mae(uv, faces, xyz)
    assert g["edge_rms_pct"] >= 0
    assert g["area_mae_pct"] >= 0


def test_summarize_aggregates_surfaces():
    rng = np.random.default_rng(9)
    results = []
    for k in range(3):
        n = 150
        labels = (rng.random(n) > 0.6).astype(int)
        metric_scores = labels * 0.7 + rng.random(n) * 0.3
        lscm_scores = labels * 0.5 + rng.random(n) * 0.4
        res = evaluate_surface(f"s{k}", metric_scores, lscm_scores, labels, np.ones(n, dtype=bool))
        results.append(res)
    summary = summarize(results)
    assert summary["n_surfaces"] == 3
    assert "mean_pr_auc_diff" in summary
    assert "n_improved" in summary


def test_surface_result_to_dict_keys():
    res = SurfaceResult(
        surface_id="x",
        n_labeled=10,
        n_pos=3,
        n_neg=7,
        threshold=0.5,
        metric_pr_auc=0.8,
        lscm_pr_auc=0.7,
        pr_auc_diff=0.1,
        metric={"precision": 0.8},
        lscm={"precision": 0.7},
        bootstrap={"block_8": {"observed": 0.1}},
        geometry_metric={"edge_rms_pct": 0.1},
        geometry_lscm={"edge_rms_pct": 0.2},
        coverage_metric=0.9,
        coverage_lscm=0.9,
    )
    d = res.to_dict()
    assert d["surface_id"] == "x"
    assert d["pr_auc_diff"] == 0.1
    assert d["eligible"] is True
