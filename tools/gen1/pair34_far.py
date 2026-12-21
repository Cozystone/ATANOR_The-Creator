"""New draw, paired by world. Terminal net vs replacing far alone by previous checkpoint."""
from pair34 import *
@torch.no_grad()
def verify_far(tag):
    n,_,_,code=begin()
    k=json.loads((dst/f'world32_train{tag[1]}.json').read_text())[-1]['step']
    snap=lambda j:torch.load(folder/f'{tag}_{j}.pt',map_location=M.DEV,weights_only=True)
    before=snap(k-10);after=snap(k)
    results=[]
    for restore in [False,True]:
        n.load_state_dict({name:(before[name] if restore and name.startswith('far.') else v) for name,v in after.items()})
        n.eval();blocks=[]
        for j in range(4):
            w=W.World(512,34230000+j)
            try:
                sw.play(w,Agent(n,512,code),384)
                blocks.append(w.alive.cpu().numpy())
            finally:w.pool.shutdown()
        results.append(np.concatenate(blocks))
    rows=np.stack(results,1).astype(float)
    np.savez_compressed(dst/f'pair34_far{tag}.npz',rows=rows)
    gap=rows[:,1]-rows[:,0]
    print(tag,rows.mean(0),gap.mean(),np.quantile(np.random.default_rng(3404).choice(gap,(4096,len(gap))).mean(1),[.025,.975]),flush=True)
if __name__=='__main__':
    for tag in ['A1','A3','A4']:verify_far(tag)
