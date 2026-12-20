"""Matched grid-style developmental conditions, physical body only."""
from resume601 import *
class Changes(W.World):
    def __init__(s,n,seed,share):
        super().__init__(n,seed=seed,peer='none')
        rng=np.random.default_rng(seed+20000000)
        tick=rng.integers(64,128,n)
        tick[rng.permutation(n)[int(n*share):]]=99999
        s.tick=torch.as_tensor(tick,device=M.DEV)
    def step(s,a):
        if 64<=s.t<128:
            mask=(s.tick==s.t)[:,None]
            s.role=torch.where(mask,s.role.roll(1,1),s.role)
            s.val=torch.where(mask,s.val.roll(1,1),s.val)
            s.food=s.role.argmin(1).cpu().numpy()
        return super().step(a)
def trial(share):
    verify()
    net,opt,g=load(dst/'resume601_origin.pt')
    for u in range(1,13):
        w=Changes(128,9990300+u,share)
        net.train()
        lives=M.live(net,w,g,sample=0.)
        w.pool.shutdown()
        M.grow_step(net,opt,lives)
        print(share,u,w.alive.sum().item(),flush=True)
    save(cache/f'joint4_turn{share}.pt',612,net,opt,g)
    net.eval()
    stats=[]
    for p in [1.,0.]:
        w=Changes(512,9990350,p)
        lives=M.live(net,w,g,sample=0.)
        w.pool.shutdown()
        t=w.tick.clamp_max(127)
        live=lives['AL'][t,torch.arange(512,device=M.DEV)].bool()
        hit=((lives['F']>0)&(torch.arange(len(lives['F']),device=M.DEV)[:,None]>=t)).any(0)
        stats.append([p,int(live.sum()),int((hit&live).sum()),int(w.alive.sum())])
    print(stats)
    (dst/f'joint4_turn{share}.json').write_text(json.dumps(stats))
if __name__=='__main__':
    import sys
    trial(float(sys.argv[1]))
