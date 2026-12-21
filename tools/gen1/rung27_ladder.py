from rung27 import *
import rung26_first as before
@torch.no_grad()
def replay(v,s):
    net,g=parent('home12')
    bank=Four(512,Slots(net,512,g).slow,cutoff(s))
    stored=[];writes=[]
    for x in v:
        x=x.to(M.DEV);q=x[:,:16]
        stored.append(torch.stack([bank.read(q),bank.read(q,True)],1).cpu())
        last=F.one_hot(x[:,-7].long(),9)*x[:,-6,None]
        dr=x[:,-1]*10
        writes.append(torch.stack([(last[:,4]>0)&(dr.abs()>bank.cut),x[:,-3]>0],1))
        bank.write(q,last,dr)
    a,e=torch.cat(writes).T
    return torch.stack(stored),[int(k.sum()) for k in (a,a&e,e)]
@torch.no_grad()
def dissect():
    env=vars(before).copy()
    src=inspect.getsource(before.check.__wrapped__).split('    d={}')[0]+'    return a,S,net'
    exec(src,env)
    a,S,net=env['check']()
    q=a[:,:16];raw=a[:,16:80].reshape(-1,16,4)
    n=a[:,80:89];z=a[:,89:665].view(-1,64,9)
    w=net.far[2].weight[:,:,None];orig=score(n,z,w)
    assert (orig.argmax(1)==4).all()
    res={}
    for s in (6,7):
        r=base(s,'old',net)
        def stats(mem):
            d=r(q,mem);p=score(n,z+d,w)
            return p.argmax(1)!=4,torch.stack([mem.flatten(1).norm(dim=1),F.normalize(mem.flatten(1)).norm(dim=1),d.abs().mean((1,2)),(p-orig).abs().amax(1),orig.topk(2).values.diff(dim=1).abs().flatten(),(p.max(1).values-p[:,4])],1)
        pre,_=stats(raw);post,v=stats(S);zero,_=stats(S*0)
        assert not zero.any()
        for tag,cut in [('D',thresh(s)),('E',threshold(s))]:
            lost=(a[:,-1]>0)&pre&(n.std(1)>cut)
            rest=lost&post
            res[tag+str(s)]=dict(lost=int(lost.sum()),rest=int(rest.sum()),no_signal=int((zero&rest).sum()),mean=v[rest].mean(0).tolist(),median=v[rest].median(0).values.tolist())
    print(res,flush=True)
    (dst/'rung27_first.json').write_text(json.dumps(res,indent=2))

@torch.no_grad()
def check():
    for b in (0,1):
        v=torch.load(cache/f'rung24base{b}.pt',weights_only=True,map_location='cpu')
        for s in (6,7):
            x=v.flatten(0,1)
            x=x[x[:,-6]>0]
            opened=x[:,80:89].std(1)>threshold(s)
            y=x[:,-5]>0
            counts=[int(k.sum()) for k in [opened&y,opened&~y,~opened&y,~opened&~y]]
            src=inspect.getsource(diag.analyze.__wrapped__).replace("r=reader(seed,mode,net)","r=base(seed,'old',net)").replace("d=r(q,s);e=r(q,t)","gate=(n.std(1)>threshold)[:,None,None];d=r(q,s)*gate;e=r(q,t)*gate")
            mem,writes=replay(v,s)
            src=src.replace('for b in v.split(16):','for b,mt in zip(v.split(16),mem.split(16)):').replace('gate=(n.std','s,t=mt.to(M.DEV).flatten(0,1).unbind(1);gate=(n.std')
            ns=dict(globals(),threshold=threshold(s),mem=mem);exec(src,ns)
            a=ns['analyze'](v,s,'F')
            net,g=parent('home12');c=agent(s,'F',b)(net,512,g,'on')
            w=room(512,27100000,'color')
            seen=torch.zeros_like(w.role,dtype=torch.bool)
            count=torch.zeros(4,device=M.DEV,dtype=torch.long)
            try:
                for i in range(384):
                    x=M.sense9(w.picture(),c.r,w.store,c.last,w.body())
                    act=c.act(x);ok,k=now(w);al=w.alive.clone()
                    m=ok&seen[c.i,k];o=c.opened
                    count+=torch.stack([(t&al).sum() for t in [o&m,o&~m,~o&m,~o&~m]])
                    dr,hit,_=w.step(act)
                    ix=(hit>=0)&al&(dr.abs()>.015)
                    seen[c.i[ix],hit[ix]]=True
                    c.observe(act,al,dr)
            finally:w.pool.shutdown()
            print(b,s,counts,count.tolist(),flush=True)
            (dst/f'rung27_ladderF{b}{s}.json').write_text(json.dumps(dict(ref=dict(counts=counts,rows=a),live=count.tolist(),writes=writes)))
if __name__=='__main__':dissect();check()


