"""World rows and cross-checks for independent inspection."""
from joint4_final import *
def archive():
    verify()
    cfg=json.loads((dst/'joint4_final.json').read_text())
    digest=cfg.pop('id')
    assert hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()==digest
    for name in ['joint4_final.pt','resume601_origin.pt']:
        assert hashlib.sha256((dst/name).read_bytes()).hexdigest()==cfg[name]
    net=birth()
    m=model(net,dst/'joint4_final.pt')
    print('L2',float((m.origin.detach()-net.far[0].weight[:,128:].detach()).norm()))
    table={}
    for arm in ['on','loop','off','base','manual','gen1']:
        rows=[]
        for seed in range(9990700,9990704):
            with np.load(cache/f'joint4_mix{arm}_{seed}.npz') as z:l,y=z['log'],z['y']
            i,t,v,r=events(l)
            def hits(sel):
                return [np.bincount(i[sel],a,minlength=512) for a in (r[sel].any(1),None)]
            h=(l[:,:,2]<.3)&(l[:,:,0]>0)
            rows.append(np.column_stack([*hits(t>=0),*hits(v[:,0,2]<.3),y,((l[:,:,5]==0)&h).sum(1),h.sum(1),l[:,::96,0],l[:,192:,0].sum(1)]))
        a=table[arm]=np.concatenate(rows).astype(np.int32)
        print(arm,a[:,:7].sum(0))
    np.savez_compressed(dst/'joint4_worlds.npz',**table)
    for arm in ['loop','off','base','manual','gen1']:
        d=table['on'][:,4]-table[arm][:,4]
        print(arm,(d>0).sum(),(d<0).sum())
if __name__=='__main__':archive()
