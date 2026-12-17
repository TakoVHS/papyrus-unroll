# A2 candidate: PHerc0846B

Source: https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels
Entry: PHerc0846B/z11lasagna/z11_hand_strokes_v1 (published 2026-12-12).
Dataset card reports 359 hand strokes, 61.7 mm² ink, 270.9 mm² background, reference role, quality 5; CC BY-NC 4.0. Surface tifxyz and labeled 3D points are supplied. CT frame: PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr level 0. No surface layers supplied.

Official checkpoint documentation lists training scrolls 0139, 1667, Paris4, 0814: https://scrollprize.org/open_problems/ink_detection . Candidate is outside these scrolls, but exact checkpoint provenance and label independence still need verification.

Freeze source revision and file hashes; inspect provenance and label generation, validate coordinate axes and scale, sample identical physical positions for both flattenings, use original human labels only. No model-derived labels. Select crop by geometry and label coverage before prediction. Report coverage and paired AP with spatial block uncertainty. No A2 inference performed yet.
