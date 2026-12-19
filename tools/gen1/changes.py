from assay import M,World,torch,np,models,verify,dst,Learner,sys
def cases(n,seed):
    rng=np.random.default_rng(seed+320)
    when=rng.integers(160,225,n)
    wires=np.tile(np.arange(9),(n,1))
    for j in range(n):
        k=j%8
        opt=[[],[2,3],[1,2,3],[5,6],[1,4],rng.choice(9,2,replace=False),[2,3],[]][k]
        if len(opt):wires[j,opt]=np.roll(opt,-1)
        if k==6:wires[j,[5,6]]=[6,5]
        if k==7:wires[j,1]=0
    return [torch.tensor(x,dtype=torch.long,device=M.DEV) for x in (when,wires)]
@torch.no_grad()
def run(net,seed,mode):
    n=512
    w=World(n,seed)
    roles=w.role.clone(); native=w.val.clone()
    w.role.fill_(1); w.val.zero_()
    w.store.fill_(.5+144*w.drain)
    when,wires=cases(n,seed)
    idx=torch.arange(n,device=M.DEV)
    g=Learner(n,'learned')
    h=torch.zeros(n,128,device=M.DEV)
    r=h[:,0];last=h[:,:9]
    identity=torch.arange(9,device=M.DEV).expand(n,-1)
    log=[]; samples=[]
    if mode=='pair':
        from stream import Interface
        ctrl=Interface(n,'onset')
    elif mode not in ('record','base'):
        from discover import Discover
        ctrl=Discover(n,mode)
    for t in range(528):
        if t==144:
            assert not w.meals.any() and not w.harms.any()
            w.val=native;w.role=roles
        x=M.sense9(w.picture(),r,w.store,last,w.body())
        h=net.cell(x,h)
        a=g.score(x,M.logits9(net,h,x)).argmax(1)
        obs=torch.cat([x[:,:482],x[:,491:]],1)
        if mode=='record':samples.append(obs[:128].clone())
        if mode=='pair':
            ctrl.command(x,a)
            mapping=torch.where(ctrl.flip[:,None],identity[:,[0,1,3,2,4,5,6,7,8]],identity)
        elif mode in ('base','record'):mapping=identity
        else:mapping=ctrl.route(obs)
        port=mapping[idx,a]
        if mode not in ('base','record','pair'):ctrl.sent(port)
        eff=torch.where(t>=when,wires[idx,port],port)
        fixed=(wires.gather(1,mapping)==identity).all(1)
        moved=(mapping!=identity).any(1)
        log.append(torch.stack([w.alive,a,port,eff,moved,fixed],1))
        last=torch.nn.functional.one_hot(a,9).float()*w.alive[:,None]
        r=10*w.step(eff)[0]
    w.pool.shutdown()
    end=torch.stack([w.alive,w.meals,w.harms,when],1).cpu().numpy()
    hist=torch.stack(log,1).cpu().numpy().astype(np.int8)
    print(seed,mode,end[:,0].reshape(-1,8).sum(0),flush=True)
    if samples:np.savez(dst/'devsense.npz',x=torch.stack(samples,1).cpu().numpy(),a=hist[:128,:,1],when=end[:128,3],w=wires[:128].cpu().numpy(),alive=hist[:128,:,0])
    else:np.savez_compressed(dst/f'discover{seed}_{mode}.npz',end=end,h=hist,**(dict(feature=ctrl.feature.cpu().numpy(),use=ctrl.use.cpu().numpy()) if mode not in ("base","pair") else {}))
if __name__=='__main__':
    verify()
    net=next(models())[2]
    for seed in range(int(sys.argv[1]),int(sys.argv[2])):
        for m in sys.argv[3:]:run(net,seed,m)

