"""Matched continuation from the first joint cohort with both developmental distributions."""
from joint4_again import *
import inspect
mix=cache/'joint4_mix'
mix.mkdir(exist_ok=True)
def train():
    torch.save(torch.cat([torch.load(p/'joint4_data.pt',weights_only=True,map_location='cpu') for p in (cache,work)]),mix/'joint4_data.pt')
    src=inspect.getsource(T.train).replace('range(601)','range(1601)').replace('100,300,600','900,1600').replace('1.5,2.5','2.75,3.5')
    ns=dict(vars(T),cache=mix)
    exec(src,ns)
    ns['train']()
if __name__=='__main__':
    if sys.argv[1]=='train':train()
    else:
        net=birth()
        for tag in sys.argv[1:]:
            m=model(net,mix/f'joint4_{tag}.pt')
            for arm in ('on','off','loop'):
                l,y=run(net,m,arm,9990600,192)
                i,t,v,r=events(l)
                row=[float(y.mean()),float(l[:,192:,0].mean()),float(r.any(1).mean()),int(((l[:,:,5]==0)&(l[:,:,2]<.3)).sum())]
                print(tag,arm,row,flush=True)
                (dst/f'joint4_mix_{tag}_{arm}.json').write_text(json.dumps(row))
