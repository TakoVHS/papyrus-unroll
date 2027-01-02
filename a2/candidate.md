# A2 candidate: PHerc0846B

Status, 2 January 2027: **not accepted as an independent test.** No A2 inference was performed.

Source: https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels (CC BY-NC 4.0), card and provenance files read on 2 January 2027. CT frame: PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr level 0. Neither entry ships surface layers.

The `scrollprize/ink_9um` checkpoints are documented as trained on PHerc0139, 1667, Paris4 and 0814 (https://scrollprize.org/tutorial5). PHerc0846B is outside that list.

## z11lasagna/z11_hand_strokes_v1 (12 December 2026)
359 strokes, 61.7 mm² ink, 270.9 mm² background. The dataset card lists it as quality 5, independent of any model. Its `provenance.json` says the strokes were drawn by hand with three 2D ink readings, the CT picture and a 3D reading as backgrounds. The readings are not identified.

Consequence: agreement with these labels may partly measure agreement with other ink networks. A score here supports transfer to another scroll only with that caveat.

## koenders_b03_wsmv3/koenders_b03_wsmv3_hand_strokes_v1 (21 December 2026)
67 traced letters, 138.75 mm² ink. Provenance: 20 confirmed First Letters, 6 confirm another reading, 41 await papyrologist review. Ink only, no background labels, so false positives and precision cannot be measured. It overlaps part of z11lasagna.

## Conditions for reopening
1. Labels drawn from CT or infrared without ink predictions in view, or a list of the networks shown to the annotator that excludes `ink_9um` and models trained on its outputs.
2. Labeled background.
3. Source revision, file hashes, axes, scale and the evaluated region fixed before inference.
4. One evaluation, average precision reported with spatial-block uncertainty.
