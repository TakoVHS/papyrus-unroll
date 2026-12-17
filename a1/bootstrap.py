from pathlib import Path
from urllib.request import urlopen
import hashlib,shutil
sha='3f7e0de539003b2391d99851cb9a84391cb2dbb9'
def fetch(url,name,digest):
 p=Path(name);p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists():
  with urlopen(url,timeout=150) as s,p.open('wb') as f:shutil.copyfileobj(s,f)
 if hashlib.sha256(p.read_bytes()).hexdigest()!=digest:raise ValueError(name)
fetch('https://huggingface.co/scrollprize/ink_9um/resolve/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42/step-075000.pth','model.pth','e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab')
for line in Path('mesh.sha256').read_text().splitlines():
 digest,k=line.split()
 fetch(f'https://raw.githubusercontent.com/ScrollPrize/villa/{sha}/lasagna/tests/data/offset_ct_snap/pherc0139_lot4_23_w027/start.tifxyz/'+k,'experiments/w027/cache/start/'+k,digest)
Path('docs').mkdir(exist_ok=True);shutil.copy('native.sha256','docs/native.sha256')
Path('tree').write_bytes(urlopen(f'https://api.github.com/repos/ScrollPrize/villa/git/trees/{sha}?recursive=1').read())
Path('a1').mkdir(exist_ok=True)
