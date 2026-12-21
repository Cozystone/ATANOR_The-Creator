from learn16 import *
base=agent()[0].cell.state_dict()
rng=torch.Generator(device=M.DEV).manual_seed(160714)
for k in range(6):
    d={key:torch.randn(x.shape,generator=rng,device=x.device)*(.00015 if k%2==0 else .00045) for key,x in base.items()}
torch.save({key:x-d[key] for key,x in base.items()},dst/'learn16_rejected.pt')
