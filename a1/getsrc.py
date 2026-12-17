import json,concurrent.futures,urllib.request,pathlib,hashlib
t=json.load(open('tree'))
def get(x):
 p=x['path'];dest=pathlib.Path(p.split('vesuvius/src/')[-1])
 if dest.exists():return
 dest.parent.mkdir(parents=True,exist_ok=True)
 try:
  b=urllib.request.urlopen('https://raw.githubusercontent.com/ScrollPrize/villa/'+t['sha']+'/'+p,timeout=35).read()
  assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==x['sha']
  dest.write_bytes(b)
 except Exception:print(p)
with concurrent.futures.ThreadPoolExecutor(12) as pool:list(pool.map(get,[x for x in t['tree'] if x['path'].startswith(('vesuvius/src/vesuvius/models/utilities/','vesuvius/src/vesuvius/models/build/','vesuvius/src/vesuvius/ink_detection/models/','vesuvius/src/vesuvius/ink_detection/config','vc_reader/src/cpp/transforms/cpu/normalization.hpp')) and x['path'].endswith(('.py','.hpp'))]))
