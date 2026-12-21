"""Remove earlier large writes, preserving retrieval addresses and all small writes."""
from rung26 import *
@torch.no_grad()
def check():
    v=torch.load(cache/'rung24base0.pt',map_location='cpu',weights_only=True)
    net,g=parent('home12')
    c=Slots(net,512,g)
    src=inspect.getsource(Slots.act)
    gate=src[src.index('k=s.RC'):src.index('s.token,s.valid')]
    import textwrap
    exec("def recall(s):\n    "+gate.strip(),globals())
    out=[];res=[]
    for x in v:
        x=x.to(M.DEV)
        if c.tick%96==48:c.night()
        c.q=x[:,:16];recall(c)
        ix=(x[:,-3]>0)&(x[:,-5]==0)
        out.append(x[ix]);res.append(c.S[ix])
        c.r=10*x[:,-1];use=c.eye[x[:,-7].long()]*x[:,-6,None]
        fed=(c.r>0)&(use[:,4]>0)
        same=F.cosine_similarity(c.q,c.ta[:,0])>.9
        c.ta=torch.where(fed[:,None,None],torch.stack([c.q,torch.where(same[:,None],c.ta[:,1],c.ta[:,0])],1),c.ta)
        c.search=c.search&~fed
        c.S=c.slow.write(c.S,c.q,use*(1-x[:,-3,None]),c.r)
        c.tick+=1
    a=torch.cat(out);S=torch.cat(res)
    n=a[:,80:89];z=a[:,89:665].view(-1,64,9)
    d={}
    for seed in (6,7):
        r=base(seed,'old',net)
        for label,cut in [('D',thresh(seed)),('E',threshold(seed))]:
            def cancel(A):
                p=r(a[:,:16],A)
                return score(n,z+p*(n.std(1)>cut)[:,None,None],net.far[2].weight[:,:,None]).argmax(1)!=4
            pre=cancel(a[:,16:80].view(-1,16,4));post=cancel(S)
            d[label+str(seed)]=[[int((m&sign).sum()) for m in [pre,pre&~post,~pre&post,post]] for sign in [a[:,-1]>0,a[:,-1]<0]]
    print(len(a),d)
    (dst/'rung26_first.json').write_text(json.dumps(d))
if __name__=='__main__':check()
