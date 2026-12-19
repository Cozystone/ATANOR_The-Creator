import os,sys,hashlib,json
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'tools/avatar'))
os.environ['AVATAR_REST_PITCH']='12'
import move_in as M,avatar_world as W
out=base/'docs/return20'
names=['u600','s1ctl_1','s1_babble0.2_1','s1b_babble0.2h5_1']
def models():
    for k in names:
        p=Path(os.environ['CORES'])/('avatar_none_rest12_'+k+'.pt')
        sha=hashlib.sha256(p.read_bytes()).hexdigest()
        if k=='u600': assert sha=='9831cc81c1aaa4a6377966e86e4ca653c2e901975d01a1f078bc5564e98bc199'
        net=M.R.RoomCore(128).to(M.DEV)
        M.enter(net)
        net.load_state_dict(torch.load(p,weights_only=True,map_location=M.DEV),strict=True)
        yield k,sha,net.eval()
class World(W.World):
    def __init__(self,n,seed):
        super().__init__(n,seed=seed)
        self.streams=[np.random.default_rng([seed,100,i]) for i in range(n)]
    def _free(self,i,*args,**kw):
        if hasattr(self,'streams'): self.rng=self.streams[i]
        return super()._free(i,*args,**kw)
def record(path,rows):
    (out/path).write_text(json.dumps(rows,allow_nan=False),encoding='utf8')
@torch.no_grad()
def main():
    rows={}
    for k,sha,net in models():
        lives=[]
        for seed in range(620100,620104):
            w=World(64,seed)
            trace=[]
            M.roll(net,w,beat=lambda b:trace.append(torch.stack([b.al.float(),b.a.float(),b.felt])))
            w.pool.shutdown()
            al,a,r=torch.stack(trace).transpose(0,1)
            count=(F.one_hot(a.long(),9)*al[:,:,None]).sum(0)
            v=torch.stack([w.alive.float(),al.sum(0),((r>.5)*al).sum(0),((r<-.3)*al).sum(0),count.max(1).values/al.sum(0),count[:,5:].sum(1)/al.sum(0)],1)
            lives.extend(v.cpu().tolist())
            print(k,seed,v.mean(0).tolist(),flush=True)
        rows[k]=dict(sha=sha,lives=lives)
        record('lives.json',rows)
if __name__=='__main__': main()
