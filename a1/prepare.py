from native import *
from scipy.ndimage import map_coordinates
import sys;sys.path.insert(0,"..");import unroll
import igl,zarr,json
a=grid()
k=keys();lo=np.min(k,0);hi=np.max(k,0)+1
ct=np.full((hi-lo)*128,np.nan,'f')
hashes={x.split()[1]:x.split()[0] for x in manifest.read_text().splitlines()}
for key in k:
 s=tuple(slice(i*128,i*128+128) for i in key-lo)
 raw=(root/name(key)).read_bytes()
 assert hashlib.sha256(raw).hexdigest()==hashes[name(key)]
 ct[s]=np.frombuffer(raw,'u1').reshape(128,128,128)
original=unroll.flatten
def lscm(a):
 uv,f,stats=original(a)
 p=np.ascontiguousarray(a.reshape(-1,3))
 ls,_=igl.lscm(p,f.astype('int64'),np.array([0,19]),np.array([[0.,0.],[1.,0.]]))
 top,bottom=np.split(f,2)
 e=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]],np.c_[top[:,1],bottom[:,2]]])
 i,j=np.unique(np.sort(e,axis=1),axis=0).T
 def size(v):return np.linalg.norm(v[i]-v[j],axis=1)
 r=size(ls)/size(p);ls*=r.sum()/(r@r);ls-=ls.min(0)
 return ls,f,stats
for method,tag in [(original,'metric'),(lscm,'lscm')]:
 unroll.flatten=method
 xyz,n,mask,uv,f,_=unroll.chart(a)
 h,w=mask.shape
 print(tag,h,w,mask.sum(),flush=True)
 pooled=[]
 for z in range(-41,43,4):
  group=[]
  for dz in range(z,z+4):
   val=map_coordinates(ct,np.moveaxis(((xyz+n*dz)[...,::-1]-lo*128),-1,0),order=1,output='f',cval=np.nan)
   assert np.array_equal(np.isfinite(val),mask)
   group.append(np.rint(np.nan_to_num(val).reshape(h//4,4,w//4,4).mean((1,3))))
  pooled.append(np.rint(np.mean(group,axis=0)))
 data=np.array(pooled,dtype='u1')
 path=Path('a1')/tag
 g=zarr.open_group(str(path)+'.zarr',mode='w',zarr_format=2)
 g.create_array('0',data=data,chunks=(21,128,128))
 g.attrs['multiscales']=[dict(version='0.4',axes=[dict(name=i,type='space',unit='micrometer') for i in 'zyx'],datasets=[dict(path='0',coordinateTransformations=[dict(type='scale',scale=[9.596]*3)])])]
 np.savez(str(path)+'.npz',mask=mask.reshape(h//4,4,w//4,4).all((1,3)),uv=uv,f=f)
