"""Secondary diagnostics, matched 512-world endpoints, no revision of the stop criterion."""
from pair34_eval import *
@torch.no_grad()
def run(tag):
    net,_,_,code=begin()
    k=json.loads((dst/f'pair34_{tag}.json').read_text())['history'][-1]['step']
    snap=lambda j:torch.load(folder/f'{tag}_{j}.pt',map_location=M.DEV,weights_only=True)
    before=snap(k-10);after=snap(k)
    after.update({name:v for name,v in before.items() if name.startswith('far.')})
    assert net.load_state_dict(after,strict=False).missing_keys==['mem32.weight']
    net.eval()
    w=W.World(N,32924000)
    try:
        sw.play(w,Agent(net,N,code),384)
        old=np.load(dst/f'pair34_e25{tag}.npz')['general'][:,0]
        z=np.column_stack([old,w.alive.cpu().numpy()])
    finally:w.pool.shutdown()
    np.savez_compressed(dst/f'pair34_far{tag}.npz',rows=z)
    print(tag,z.mean(0),flush=True)
if __name__=='__main__':
    for t in sys.argv[1:]:run(t)
