from rung26 import *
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
            ns=dict(globals(),threshold=threshold(s));exec(src,ns)
            a=ns['analyze'](v,s,'E')
            net,g=parent('home12');c=agent(s,'E',b)(net,512,g,'on')
            w=room(512,26100000,'color')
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
            (dst/f'rung26_ladderE{b}{s}.json').write_text(json.dumps(dict(ref=dict(counts=counts,rows=a),live=count.tolist())))
if __name__=='__main__':check()

