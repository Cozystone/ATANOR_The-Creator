"""Same update count for each B/C pair. Compute fixed step ten and common endpoint."""
from pair34_eval import *
@torch.no_grad()
def paired(tag,k):
    out=dst/f'pair34_match{tag}_{k}.npz'
    if out.exists():return
    n,_,_,code=begin()
    d=torch.load(folder/f'{tag}_{k}.pt',weights_only=True,map_location=M.DEV)
    m=n.load_state_dict(d,strict=False)
    assert m.missing_keys==['mem32.weight'] and not m.unexpected_keys
    n.eval()
    def make(size,swap):return Agent(n,size,code)
    np.savez_compressed(out,own=probes(tag,make,'own'))
if __name__=='__main__':
    for s,k in enumerate([60,50,60,70,10]):
        for j in sorted(set([10,k])):
            for t in 'BC':paired(t+str(s),j)
