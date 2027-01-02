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

Why it matters: a tapered window discards evidence, equal weights trust unreliable borders. Synthetic tests show both outcomes. With uniform error equal weights win, with degraded borders Hann wins. Check the edge profile of your model on development segments before fixing a rule, and compare average precision as well as F1 at one threshold, because blending also shifts scores. No scroll result is claimed for this tool yet.

## Evaluation
[Progress Prize summary](Progress-Prize.md) · [Mesh sampling and A1](SAMPLING.md) · [Geometry evidence](evidence/Papyrus-Review.zip)

The separate review archive contains derived visualization assets under CC BY-NC 4.0, excluded from the MIT software license.
