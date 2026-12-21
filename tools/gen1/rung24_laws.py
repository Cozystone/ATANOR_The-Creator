from rung24 import *
# Physical snapshots and realized repeat outcomes; no reward-law inputs to reader.
@torch.no_grad()
def collect(law):
    src=inspect.getsource(record.__wrapped__).replace('rows=[];', 'rows=[];snap=[];').replace('c.observe(a,al,dr)','snap.append(x.cpu());c.observe(a,al,dr)').replace('return torch.stack(rows)','return torch.stack(rows),torch.stack(snap),w.drain')
    ns=globals().copy();exec(src,ns)
    v,x,drain=ns['record'](24130000+['color','place','time','order'].index(law),False,law)
    i,j=torch.where(v[:,:,-3].bool())
    cue=x[i,j];keys=v[i,j,:16];h=v[i,j,665:793]
    t=torch.stack([i,j,v[i,j,-2],v[i,j,-1]],1)
    torch.save((cue,keys,h,t,drain),cache/f'rung24_{law}.pt')
    print(law,len(i),t[:,2].unique(return_counts=True),flush=True)
if __name__=='__main__':
    for law in sys.argv[1:]:collect(law)
