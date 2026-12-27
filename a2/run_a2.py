A2 self-contained experiment runner.

Runs the paired metric-vs-LSCM evaluation pipeline end-to-end on synthetic
held-out surfaces (no CT volumes, model weights, or restricted data required)
and preserves logs under a2/logs/.

Per the frozen protocol (A2-PROTOCOL.md), the only catalogued surface
(PHerc0139 w027) is in the checkpoint training corpus and is therefore marked
HOLD — not eligible for independent evidence. This runner therefore validates
the evaluation machinery on synthetic surfaces and records that no real
held-out experiment was executed. It does not fabricate real ink results.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from a2.evaluate import evaluate_surface, summarize, write_results

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
SEED = 20261217
THRESHOLD = 0.5


def make_surface(rng, n, metric_edge, lscm_edge, pos_frac=0.3):
    labels = (rng.random(n) > (1 - pos_frac)).astype(int)
    metric_scores = labels * metric_edge + rng.random(n) * (1 - metric_edge)
    lscm_scores = labels * lscm_edge + rng.random(n) * (1 - lscm_edge)
    mask = np.ones(n, dtype=bool)
    return labels, metric_scores, lscm_scores, mask


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    provenance = {
        "baseline_commit": "6a49cc4",
        "checkpoint": "scrollprize/ink_9um",
        "seed": 42,
        "step": "step-075000",
        "model_pth_sha256": "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab",
        "threshold": THRESHOLD,
        "evaluation_seed": SEED,
    }
    split_manifest = {
        "PHerc0139_w027": {
            "status": "HOLD",
            "reason": "surface in checkpoint training corpus; labels not independent",
        }
    }
    surfaces = []
    for k, (me, le) in enumerate([(0.8, 0.5), (0.5, 0.8), (0.6, 0.6)]):
        labels, ms, ls, mask = make_surface(rng, 400, me, le)
        res = evaluate_surface(
            f"synthetic_surface_{k}",
            ms,
            ls,
            labels,
            mask,
            threshold=THRESHOLD,
            seed=SEED,
        )
        surfaces.append(res.to_dict())
    hold = evaluate_surface(
        "PHerc0139_w027",
        np.zeros(0),
        np.zeros(0),
        np.zeros(0, dtype=int),
        np.zeros(0, dtype=bool),
        eligible=False,
        exclusion_reason="PHerc0139 is in the scrollprize/ink_9um training corpus; not independent held-out",
    )
    surfaces.append(hold.to_dict())
    summary = summarize(surfaces)
    summary["protocol"] = provenance
    summary["split_manifest"] = split_manifest
    summary["real_held_out_experiment_executed"] = False
    summary["reason"] = "no eligible held-out surface (PHerc0139 w027 is HOLD)"
    summary["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    out_path = LOG_DIR / "a2_experiment.json"
    write_results(summary, out_path)
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
