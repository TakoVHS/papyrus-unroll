# Papyrus Unroll — metric UV flattening for carbonized Herculaneum scrolls
Roman Adriashkin · TAKOVHS · December 2026 Progress Prize candidate

[Public implementation](https://github.com/TakoVHS/papyrus-unroll) · [Review package](https://github.com/TakoVHS/papyrus-unroll/blob/main/evidence/Papyrus-Review.zip)

Papyrus Unroll converts an existing rectangular tifxyz trace into a metric chart, textured OBJ and depth stack with an explicit coverage mask. A CPU solver minimizes relative length errors along sheet-grid edges and both diagonals. The goal is to preserve local sampling scale for downstream readers. Area preservation was measured separately.

We compared identical connectivity with libigl 2.6.3 LSCM using top-corner anchors and a fitted scale. On PHerc0139 w027, relative edge RMS fell from 0.202% to 0.106%, and normalized triangle-area MAE from 0.329% to 0.087%. Three PHerc1667 w013 crops also had smaller length and area errors. LSCM preserved angles better on all four patches. On w027 our mean absolute angle error was 0.0641° versus 0.0355° for LSCM. The patches are small. This tradeoff is expected given the objective.

The 200-vertex trace has 342 triangles. Barycentric rasterization produced 1,052,770 complete 65-layer profiles at 2.399 µm across a 1,632 × 808 canvas (79.8%). The other 265,886 cells lie outside the chart. All in-chart profiles were finite. Coverage measures sampling support only. See [sampling and reproduction](https://github.com/TakoVHS/papyrus-unroll/blob/main/SAMPLING.md).

For a separate downstream check we re-rendered both charts independently from native CT, pooling 84 planes to 21 at 9.596 µm. With the same scrollprize/ink_9um seed42 step-075000 checkpoint and central 17 planes, mean raw sigmoid output at matched interior locations was 0.2723 (metric) and 0.2602 (LSCM). This single-patch result has no independent ink labels. A higher score could reflect false positives. PHerc0139 occurs in the training corpus. We claim neither new text nor improved readability. A blinded comparison on labeled held-out surfaces is the next test.
