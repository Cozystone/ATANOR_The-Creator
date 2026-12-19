"""Replay held-fixed development experiences. Relabel without changing the physical trace."""
from discover import Discover,torch
import numpy as np
from pathlib import Path
@torch.no_grad()
def replay():
    torch.manual_seed(411)
    p=Path(__file__).resolve().parents[2]/'docs/gen1/devsense.npz'
    with np.load(p) as d:
        x=torch.tensor(d['x'],device='cuda')
        a=torch.tensor(d['a'],device='cuda').long()
    obs=torch.randperm(x.shape[-1],device=x.device)
    cmd=torch.randperm(9,device=x.device)
    ctrls=[Discover(len(x),'self') for _ in range(3)]
    history=[]
    for t in range(x.shape[1]):
        maps=[]
        for j,c in enumerate(ctrls):
            m=c.route(x[:,t,obs] if j==1 else x[:,t])
            c.sent(cmd[a[:,t]] if j==2 else a[:,t])
            maps.append(cmd.argsort()[m[:,cmd]] if j==2 else m)
        history.append(torch.stack([(maps[0]!=m).any(1) for m in maps[1:]]))
    for j,c in enumerate(ctrls[1:]):
        f=obs[c.feature] if j==0 else c.feature
        diff=torch.stack(history)[:,j]
        print(j,'selected sensor mismatch',int((f!=ctrls[0].feature).sum()),'gate mismatch',int((c.use!=ctrls[0].use).sum()),'map mismatch animals',int(diff.any(0).sum()),'ticks',int(diff.sum()))
if __name__=='__main__':replay()
