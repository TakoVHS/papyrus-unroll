# Papyrus Unroll
CPU reference implementation for metric UV flattening of a **single already traced rectangular sheet patch**. MIT covers code only. No scan, ink, or model data are included.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python unroll.py sheet.tifxyz ct.npy output --origin 0 0 0 --voxel-um 2.399 --radius 32
```

Input: three finite equal-size H×W x.tif, y.tif and z.tif grids with no holes. Coordinates must be in the same isotropic voxel units as ct.npy (ZYX array). Supply the XYZ origin of the CT crop. Keep a halo of at least radius + 2 around the patch. --step is the UV pitch in voxels. Crop before using; raster limit 8 million pixels. Output: UV-textured OBJ/MTL, texture preview, chart coordinates, coverage masks, depth-first float32 surface.npy and metrics. Ignore incomplete profiles. Full coverage does not verify winding identity.

The solver starts from a uniform lattice, minimizes relative squared length residuals over horizontal, vertical and both diagonal edges using L-BFGS, checks local orientation and rasterizes barycentrically. Normals use interpolated surface tangents' cross products. Texture uses a centered slab of up to nine samples. The metric labelled regular uses median input pitch. The optional comparison script fits a better global scale for each baseline. The core renderer does no automatic segmentation or inter-winding correction. Separate inference scripts are in a1. Avoid creased or self-intersecting surfaces. No guarantee of a global optimum.

Optional comparison: install libigl==2.6.3, then call baseline.benchmark(a, folder) on the same XYZ array after render with step=1. Metrics in order: relative length RMS percent, mean absolute relative area error percent after total-area normalization, mean absolute angle error in degrees. LSCM uses two top corners, scale fitted for edge error. Preview resamples the same texture for geometry comparison only. With the default length objective LSCM preserves angles better on all four small test patches. See angle preservation below. Benchmark does not establish improved reading.

## Angle preservation
`--angle-weight` (default 0, the v0.1 chart) adds an area-weighted conformal penalty to the length objective. `python benchmark_patches.py` recomputes the table offline from the traced patches in the review archive. Cells are edge RMS % / normalized area MAE % / mean angle error in degrees, lower is better.

| Patch | weight 0 | weight 1 | weight 30 | LSCM |
|---|---|---|---|---|
| PHerc0139 w027 | 0.106 / 0.087 / 0.0641 | 0.137 / 0.192 / 0.0382 | 0.172 / 0.268 / 0.0354 | 0.202 / 0.329 / 0.0355 |
| PHerc1667 2_37_11_16 | 0.341 / 0.336 / 0.2680 | 0.406 / 0.574 / 0.2110 | 0.486 / 0.751 / 0.1994 | 0.491 / 0.765 / 0.1994 |
| PHerc1667 2_54_12_20 | 0.374 / 0.362 / 0.2408 | 0.440 / 0.554 / 0.1760 | 0.556 / 0.814 / 0.1652 | 0.584 / 0.869 / 0.1663 |
| PHerc1667 2_9_13_19 | 0.326 / 0.318 / 0.2311 | 0.402 / 0.625 / 0.1616 | 0.484 / 0.816 / 0.1504 | 0.490 / 0.825 / 0.1503 |

Weight 30 reaches LSCM angle error within 0.0002 degrees with smaller length and area error on these patches. Weight 1 keeps angles within 8% of LSCM and cuts length error by 17-32%. The weights were chosen on the same four patches, so treat this as a description of the tradeoff, not a held-out result. LSCM here uses two fixed corners. Other conformal solvers were not compared.

## Comparing window blending
`python blend.py manifest.json outdir` blends overlapping ink-prediction windows with equal and Hann weights, scores both on identical labeled pixels per segment (F1, false-positive rate, recall, average precision, Brier) and reports single-window error by distance to the window edge. The file header documents the manifest.

Why it matters: a tapered window discards evidence, equal weights trust unreliable borders. Synthetic tests show both outcomes. With uniform error equal weights win, with degraded borders Hann wins. Check the edge profile of your model on development segments before fixing a rule, and compare average precision as well as F1 at one threshold, because blending also shifts scores.

### Exploratory scroll result, 2 January 2027
Equal and Hann weights were compared once on 10 labeled segments (8 main segments and one discovery segment of PHerc0139, one segment of PHerc1667) with the public `scrollprize/ink_9um` checkpoints, two seeds, three depth positions, threshold 0.5. F1 and average precision (AP) in percent. Ratio is the single-window Brier error in the outer 8 pixels divided by the error at 40 pixels or more from the edge.

| Segment | F1 Hann / equal | AP Hann / equal | AP gain of Hann | Ratio |
|---|---|---|---|---|
| PHerc0139 w045 | 80.23 / 79.13 | 88.64 / 90.66 | -2.02 | 1.054 |
| PHerc0139 w030 | 97.49 / 97.36 | 98.64 / 99.23 | -0.59 | 1.122 |
| PHerc1667 w029 | 71.40 / 73.96 | 85.10 / 85.25 | -0.14 | 1.152 |
| PHerc0139 w044 | 96.59 / 96.96 | 99.13 / 99.64 | -0.51 | 1.155 |
| PHerc0139 w041 | 98.68 / 98.65 | 99.96 / 99.95 | +0.01 | 1.167 |
| PHerc0139 w043 | 98.90 / 98.74 | 99.98 / 99.97 | +0.01 | 1.181 |
| PHerc0139 w035 | 98.01 / 97.79 | 99.83 / 99.80 | +0.02 | 1.189 |
| PHerc0139 w039 | 97.89 / 97.79 | 99.87 / 99.85 | +0.02 | 1.189 |
| PHerc0139 w029_2025010827 | 65.99 / 63.57 | 79.22 / 76.68 | +2.54 | 1.199 |
| PHerc0139 w040 | 97.75 / 97.59 | 99.82 / 99.80 | +0.02 | 1.264 |

- The ranking agrees with the edge hypothesis: Spearman correlation of ratio and AP gain is 0.95 (0.93 from the rounded values shown here). The rule (at least 0.5 on six segments) was written before this calculation.
- F1 and AP prefer different rules in two segments. On PHerc1667 w029 equal weights gain 2.55 points of F1 but only 0.14 points of AP, so most of that F1 difference is a shift of scores around 0.5. **Do not choose a blending rule from F1 at one threshold.**

Limits. Hann and equal weights had been compared on these tiles before, so the result is exploratory. Error rises at the edge in every segment, hence the case of a flat profile is untested on real data. In five segments the AP gain is below 0.03 points. The network probably saw most of these labels in training. The observed crossover between 1.155 and 1.167 was found after the fact and is not a recommended cutoff. This is not a blind test and not a new reading. Values: `evidence/window-blending-2027-01-02.csv`, derived from Vesuvius Challenge data and labels, CC BY-NC 4.0.

## Evaluation
[Progress Prize summary](Progress-Prize.md) · [Mesh sampling and A1](SAMPLING.md) · [Geometry evidence](evidence/Papyrus-Review.zip)

The separate review archive contains derived visualization assets under CC BY-NC 4.0, excluded from the MIT software license.
