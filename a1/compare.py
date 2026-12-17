import numpy as np, tifffile,json
from scipy.ndimage import map_coordinates,distance_transform_edt
import matplotlib.pyplot as plt
from pathlib import Path
root=Path('a1')
data=[np.load(root/(tag+'.npz')) for tag in ('metric','lscm')]
from native import grid
obj=grid().reshape(-1,3)
faces=data[0]['f'];assert np.array_equal(faces,data[1]['f'])
tri=obj[faces];areas=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
rng=np.random.default_rng(20261217)
idx=rng.choice(len(faces),100000,p=areas/areas.sum());weights=rng.dirichlet([1,1,1],len(idx))
coords=[((np.einsum('ni,nij->nj',weights,d['uv'][faces[idx]])-1.5)/4)[:,::-1].T for d in data]
keep=np.logical_and.reduce([map_coordinates(distance_transform_edt(d['mask']),c,order=1)>8 for c,d in zip(coords,data)])
def summary(arr):
 return dict(N=arr.size,mean=float(arr.mean()),p95=float(np.percentile(arr,95)),frac_gt_half=float((arr>.5).mean()))
res={}
fig,ax=plt.subplots(2,1,figsize=(10,10),layout='constrained')
for j,(d,c,tag) in enumerate(zip(data,coords,['metric','lscm'])):
 res[tag]={}
 for start in [2,0,4]:
  x=tifffile.imread(root/f'{tag}-{start}.tif')
  res[tag][start]=dict(mask=summary(x[d['mask']]),all=summary(x),matched=summary(map_coordinates(x,c[:,keep],order=1)))
  if start==2:
   m=ax[j].imshow(np.where(d['mask'],x,np.nan),vmin=.25,vmax=.75,cmap='magma')
   ax[j].set_title(('TAKOVHS' if j==0 else 'LSCM')+' | PHerc0139 w027 | seed42 75000 | layers 2–18')
   ax[j].axis('off')
fig.colorbar(m,ax=ax,label='Raw model score · no verified ink labels',shrink=.65)
fig.savefig(root/'A1.png',dpi=155)
(root/'stats.json').write_text(json.dumps(res,indent=2))
for k,v in res.items():
 print(k,v[2], [r['matched']['mean'] for r in v.values()])
