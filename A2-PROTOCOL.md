# A2: Independent held-out ink detection validation — frozen protocol

Status: frozen (v0.1.0 baseline). No A2 experiment has been executed on real held-out
labeled surfaces yet. This document freezes the protocol before any inference on labels.

## Objective

Test whether metric UV flattening improves ink detection relative to LSCM on
independently labeled, held-out papyrus surfaces.

## Checkpoint provenance (frozen)

- Baseline commit: `6a49cc4`.
- Checkpoint: `scrollprize/ink_9um`, seed 42, `step-075000` (hybrid_3d2d).
- PHerc0139 is in the checkpoint training corpus; any surface drawn from it is HOLD.

## Eligibility rule

Audit checkpoint training provenance; select labeled surfaces with documented
absence from training and tuning. If unverifiable, mark HOLD — not independent.
No CT volumes, model weights, or restricted data committed to this repository.

## Comparison

Paired, no label-driven tuning. Same preprocessing on both charts: robust MAD
normalization, Hann weights floored at 0.001, inference windows `[2,19)`, `[0,17)`,
`[4,21)`, same checkpoint, same seed. Common validity mask. Primary endpoint:
paired difference in PR-AUC. Secondary: precision/recall/F1 at fixed threshold,
edge RMS, area MAE, coverage. Spatial block bootstrap for uncertainty.

No readability or discovery claims without independent evidence.

## Split manifest

| surface | labels | in-training? | status |
|---------|--------|--------------|--------|
| PHerc0139 w027 | annotated fixture | YES (training corpus) | HOLD |

No other surfaces are presently eligible.

## Acceptance gates

- [ ] Verify dataset eligibility and labels
- [ ] Freeze protocol and split manifest
- [ ] Implement paired evaluation and synthetic tests
- [ ] Run real held-out experiment and preserve logs
- [ ] Independent reproduction and review
- [ ] Prepare v0.2.0 only after evidence review
