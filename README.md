# Papyrus Unroll
CPU reference implementation for metric UV flattening of a **single already traced rectangular sheet patch**. MIT covers code only. No scan, ink, or model data are included.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python unroll.py sheet.tifxyz ct.npy output --origin 0 0 0 --voxel-um 2.399 --radius 32
```

Input: three finite equal-size H×W x.tif, y.tif and z.tif grids with no holes. Coordinates must be in the same isotropic voxel units as ct.npy (ZYX array). Supply the XYZ origin of the CT crop. Keep a halo of at least radius + 2 around the patch. --step is the UV pitch in voxels. Crop before using; raster limit 8 million pixels. Output: UV-textured OBJ/MTL, texture preview, chart coordinates, coverage masks, depth-first float32 surface.npy and metrics. Ignore incomplete profiles. Full coverage does not verify winding identity.

The solver starts from a uniform lattice, minimizes relative squared length residuals over horizontal, vertical and both diagonal edges using L-BFGS, checks local orientation and rasterizes barycentrically. Normals use interpolated surface tangents' cross products. Texture uses a centered slab of up to nine samples. The metric labelled regular uses median input pitch. The optional comparison script fits a better global scale for each baseline. The core renderer does no automatic segmentation or inter-winding correction. Separate inference scripts are in a1. Avoid creased or self-intersecting surfaces. No guarantee of a global optimum.

Optional comparison: install libigl==2.6.3, then call baseline.benchmark(a, folder) on the same XYZ array after render with step=1. Metrics in order: relative length RMS percent, mean absolute relative area error percent after total-area normalization, mean absolute angle error in degrees. LSCM uses two top corners, scale fitted for edge error. Preview resamples the same texture for geometry comparison only. LSCM preserved angles better on all four small test patches. Benchmark does not establish improved reading.

## Evaluation
[Progress Prize summary](Progress-Prize.md) · [Mesh sampling and A1](SAMPLING.md) · [Geometry evidence](evidence/Papyrus-Review.zip)

The separate review archive contains derived visualization assets under CC BY-NC 4.0, excluded from the MIT software license.
