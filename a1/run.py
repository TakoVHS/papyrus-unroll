from net import model,torch
import numpy as np,zarr,tifffile
from pathlib import Path
w=np.maximum(.001,np.outer(np.hanning(128),np.hanning(128)))
def starts(n):return sorted(set(range(0,n-127,32))|{n-128})
@torch.inference_mode()
def predict(vol):
 h,b=vol.shape[1:];p=np.zeros((h,b));den=p.copy()
 for y in starts(h):
  for x in starts(b):
   sl=np.s_[y:y+128,x:x+128]
   a=vol[:,sl[0],sl[1]].astype('f')
   sd=a.std()
   a=np.clip(a,*np.percentile(a,[1,99])).astype('f')
   a-=np.median(a);a/=1.4826*np.median(abs(a)) or sd or 1
   out=model(torch.from_numpy(a[None,None]))['ink']
   if isinstance(out,(list,tuple)):out=out[0]
   p[sl]+=out.sigmoid().numpy().squeeze()*w;den[sl]+=w
 return (p/den).astype('f')
for label in ['metric','lscm']:
 path=Path('a1')/label
 vol=zarr.open_group(str(path)+'.zarr',mode='r')['0'][:]
 for start in [2,0,4]:
  pred=predict(vol[start:start+17])
  tifffile.imwrite(f'{path}-{start}.tif',pred)
  print(label,start,pred.min(),pred.max(),flush=True)
