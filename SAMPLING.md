# Mesh refinement and sampling
The supplied w027 trace is a 10 × 20 lattice, hence 9 × 19 × 2 triangles. Optimization keeps the connectivity. At each integer pixel inside the UV triangulation we use three barycentric weights to interpolate global XYZ and the cross product of grid tangents, then normalize the latter. The dense raster does not add independent mesh observations. Trilinear CT samples span −32 through +32 voxels. The original 65-plane validity mask equals the raster mask exactly. Of 1,318,656 canvas cells, 265,886 lie outside the triangles. Material classification was not applied. Edge RMS is measured over both axes and both diagonals. Area MAE normalizes each chart to the same total area first.

## A1 replication
Use a fresh clone on Linux with Python 3.12, at least 4 GB available RAM and sufficient disk. From the repository root:
```bash
pip install -r requirements.txt libigl==2.6.3 torch einops zarr tifffile
cd a1
python bootstrap.py
python getsrc.py
python slim.py
python native.py
python prepare.py
python run.py
python compare.py
```
Downloads the [public CT](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/), [annotated fixture and network](https://github.com/ScrollPrize/villa/tree/3f7e0de539003b2391d99851cb9a84391cb2dbb9) and [weights](https://huggingface.co/scrollprize/ink_9um). Check upstream terms before use. The CPU adapter omits two unused optional model imports in the local source copy. It loads all checkpoint tensors strictly. It does not invoke the upstream CLI.

For each chart we sample offsets −41…42 at native pitch from 236 CT blocks. No depth padding. Round each 4×4 XY mean and then each four-plane Z mean to uint8. Store OME-Zarr v2. Zero fill outside the chart. Use only fully covered 4×4 cells for mask summaries. Inference uses 128² patches, stride 32 plus final edge, clipped 1–99 percentile robust MAD normalization, sigmoid, Hann weights floored at 0.001. Model inputs are overlapping depth windows [2,19), [0,17), [4,21). No tuning against labels.

The matched estimate samples the same 100,000 barycentric locations weighted by 3D triangle area (seed 20261217), excluding locations within 8 pooled pixels of either invalid mask. Scores are bilinearly sampled at 86,561 remaining locations. Spatial dependence and patch context preclude treating them as independent trials. See a1/results.json for mask, matched and whole-canvas statistics. The old LSCM preview is for geometry only. A1 never uses its colors as CT input.

Review assets are derivative renderings of Vesuvius Challenge open data (PHerc0139 and PHerc1667), CC BY-NC 4.0. See NOTICE inside the review ZIP. The MIT license applies to original code only. No CT arrays, training examples, model parameters or ink prediction images are distributed here.
