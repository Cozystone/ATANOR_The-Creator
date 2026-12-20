from bridge_room import *
# Identical logged path, never allow a hypothetical survivor to act after its recorded death.
@torch.no_grad()
def bound(seed,mode):
    data=np.load(dst/f'bridge_{seed}_{mode}.npz')
    log=torch.tensor(data['log'],device=M.DEV)
    w=World(len(log),seed); reserve=w.store.double().clone()
    for t in range(384):
        _,k,_=w.step(log[:,t,0].long())
        reserve+=torch.where(k<0,0.,w.val[torch.arange(len(log),device=M.DEV),k]).double()-w.drain
    w.pool.shutdown()
    assert np.array_equal(torch.stack([w.alive,w.meals,w.harms],1).cpu().numpy(),data['checkpoints'][1,:,:3])
    return torch.stack([w.alive,reserve>1.e-6,reserve],1).cpu().numpy()
if __name__=='__main__':
    verify()
    for m in ['mute_0.0','residenergy_0.25']:
        a=np.concatenate([bound(seed,m) for seed in range(9950300,9950304)])
        print(m,a[:,:2].sum(0),flush=True)
        np.save(dst/f'bridge_reserve_{m}.npy',a)
