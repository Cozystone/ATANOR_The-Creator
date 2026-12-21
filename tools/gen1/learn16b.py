from learn16 import *
def extend():
    verify()
    base=agent()[0].cell.state_dict()
    rng=torch.Generator(device=M.DEV).manual_seed(160714)
    dirs=[{key:torch.randn(x.shape,generator=rng,device=x.device)*(.00015 if k%2==0 else .00045) for key,x in base.items()} for k in range(8)]
    old=json.loads((dst/'learn16_train.json').read_text())
    root=np.array(old['root'])
    scores=np.array([r['scores'] for r in old['log']])
    grad=(scores[::2]-scores[1::2]).T/2
    coeff=np.linalg.pinv(grad)@np.array([.001,.007,.001])
    direction={key:sum(float(a)*d[key] for a,d in zip(coeff,dirs)) for key in base}
    center=base
    best=0.
    log=json.loads((dst/'learn16b_train.json').read_text())['log'] if (dst/'learn16b_train.json').exists() else []
    for k in range(20):
        if k<4:
            origin=base
            delta={key:x*[.125,.25,.5,1.][k] for key,x in direction.items()}
        elif k%2==0:
            origin=center
            delta={key:torch.zeros_like(x) for key,x in base.items()}
            key='weight_hh'
            inds=torch.randperm(384,device=M.DEV,generator=rng)[:4]
            delta[key][inds]=torch.randn((4,128),device=M.DEV,generator=rng)*.00025
        else:delta={key:-x for key,x in delta.items()}
        trial={key:x+delta[key] for key,x in origin.items()}
        if k<len(log):
            if log[k]['accepted']:center,best=trial,log[k]['merit']
            continue
        v=np.mean([probe('train',trial,160000+j,256,law)[:,:,4].mean(1) for j,law in enumerate(['place','time'])],0)
        e,l,s=(v-root).tolist()
        merit=l-max(0,s,e)
        ok=e>=0 and s>=0 and merit>best
        if ok:center,best=trial,merit
        log.append(dict(k=k,scores=v.tolist(),accepted=ok,merit=merit))
        print(k,v,merit,ok,flush=True)
        (dst/'learn16b_train.json').write_text(json.dumps(dict(root=root.tolist(),log=log),indent=2))
        torch.save(center,dst/'learn16b.pt')
    print('final',best)
if __name__=='__main__':extend()

