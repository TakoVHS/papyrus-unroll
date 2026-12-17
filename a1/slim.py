from pathlib import Path
p=Path('vesuvius/models/build/build_network_from_config.py')
s=p.read_text()
for name in ['primus_wrapper','pretrained_backbones.dinov2']:
 s='\n'.join(l for l in s.split('\n') if not l.startswith('from .'+name+' import'))
p.write_text(s)
