import torch
torch.set_num_threads(4)
from vesuvius.ink_detection.config import InkConfig
from vesuvius.ink_detection.models.model import make_model
c=torch.load('model.pth',map_location='cpu',weights_only=True)
cfg=InkConfig.from_mapping(c['config'])
model=make_model(cfg);print(model.load_state_dict(c['model'],strict=True));model.eval()
if __name__=='__main__':
 with torch.no_grad():
  v=model(torch.zeros((1,1,17,128,128)))
  print(type(v),v.keys() if isinstance(v,dict) else v.shape)
