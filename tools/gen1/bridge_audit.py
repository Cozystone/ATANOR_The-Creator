"""Post hoc resource accounting by replay of logged decisions. No model updates."""
from bridge_room import *
@torch.no_grad()
def audit(seed,mode):
    data=np.load(dst/f'bridge_{seed}_{mode}.npz')
    log=torch.tensor(data['log'],device=M.DEV)
    w=World(len(log),seed)
    total=torch.zeros(len(log),6,device=M.DEV)
    for t in range(384):
        assert (w.alive==log[:,t,1]).all()
        before=w.store.clone()
        al=w.alive.clone()
        _,k,_=w.step(log[:,t,0].long())
        food=(k>=0)&(w.role[torch.arange(len(log),device=M.DEV),k]==0)
        overflow=(before+.3-w.drain-1).clamp_min(0)*food
        total+=torch.stack([food,food&(before<.3),food&(before>.7),overflow,al&(before<.3),al],1)
    w.pool.shutdown()
    assert np.array_equal(torch.stack([w.alive,w.meals,w.harms],1).cpu().numpy(),data['checkpoints'][1,:,:3])
    print(seed,mode,total.sum(0),flush=True)
    np.save(dst/f'bridge_audit{seed}_{mode}.npy',total.cpu().numpy())
if __name__=='__main__':
    verify()
    for k in [9950300,9950302,9950301,9950303]:
        for m in ['mute_0.0','residenergy_0.25']:audit(k,m)
