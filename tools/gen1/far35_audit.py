from pair34 import *
@torch.no_grad()
def audit(tag):
    net,_,_,code=begin()
    old=tag.startswith(('freq','home'))
    steps=range(0,301,50) if old else [r['step'] for r in json.loads((dst/f'pair34_{tag}.json').read_text())['history']][-2:] if tag!='H' else [0]
    if tag=='base':return
    for k in steps:
        if old: state=rs.load(cache/(tag if k else 'home12')/f'{k}.pt')[0].state_dict()
        else: state=torch.load(folder/f"{tag if tag!='H' else 'A0'}_{k}.pt",map_location=M.DEV,weights_only=True)
        assert net.load_state_dict(state,strict=False).missing_keys==([] if tag.startswith(('A','H')) else ['mem32.weight'])
        net.eval()
        for n,seed in ([(128,32004000)] if old else [(512,35000000)]):
            w=W.World(n,seed)
            try:
                c=Agent(net,n,code)
                for t in range(384):
                    a=c.act(M.sense9(w.picture(),c.r,w.store,c.last,w.body()))
                    al=w.alive.clone();dr,_,_=w.step(a);c.observe(a,al,dr)
                z=w.alive.cpu().numpy()
                np.save(dst/f'far35_{tag}_{k}.npy',z)
                print(tag,k,z.mean(),flush=True)
            finally:w.pool.shutdown()
if __name__=='__main__':
    for tag in sys.argv[1:]:audit(tag)
