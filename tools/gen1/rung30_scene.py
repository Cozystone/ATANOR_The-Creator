"""Matched sensory replays, counterbalanced sign, within-condition donor swap."""
from rung30_fit import *
def column(tag,block,other,n,net,g):
    c=actor(tag,block)(net,n,g,'on')
    if other:
        # Rotate across worlds only, never across target assignment groups.
        def donor(q,other=False):
            x=[a.reshape(-1,2048,*a.shape[1:]).roll(1,1).flatten(0,1) for a in (c.bank.keys,c.bank.values,c.bank.valid)]
            return retrieve(q,*x)
        c.bank.read=donor
    return c
@torch.no_grad()
def test(tag,b,law):
    x,d=torch.load(cache/f"rung30_{'place' if law in ('place','same') else 'color'}.pt",weights_only=True,map_location=M.DEV)
    if law in ('color','mirror'):
        pic=x[:,0,:480].reshape(-1,3,10,16)
        if law=='mirror':pic=pic.mean(1,keepdim=True).expand_as(pic)
        x[:,0,:480]=pic.flatten(1)
        x[:,1]=x[:,0].clone()
        x[:,1,:480]=(pic.flip(-1) if law=='mirror' else pic.roll(1,1)).flatten(1)
    if law=='same':x[:,1]=x[:,0].clone()
    if law=='time':x[:,0,481]=.45
    net,g=parent('home12');answers=[];audit=[];trials=[]
    if tag.startswith('R'):
        model=reader30(int(tag[1]))
        fn=lambda q,m:modify(model,q,m)
    elif tag!='home':fn=raw(int(tag[1]),'old',net)
    for other in ([False] if tag=='home' else [False,True]):
        groups=[]
        # One history per assignment, both queries scored off unchanged copies.
        import copy
        for flip in range(3 if law=='time' else 2):
            c=column(tag,b,other,len(x),net,g)
            alive=torch.ones(len(x),device=M.DEV,dtype=torch.bool)
            watch=not other and tag!='home'
            labels=torch.full((len(x),4),-1,device=M.DEV)
            def probe(z,y):
                clone=copy.copy(c)
                for key,val in vars(c).items():
                    if torch.is_tensor(val):setattr(clone,key,val.clone())
                correct=(clone.act(z)==4)==bool(y)
                groups.append(correct)
                if watch:
                    bank=clone.bank
                    sim=F.cosine_similarity(bank.keys,clone.q[:,None],dim=2).masked_fill(~bank.valid,-2.)
                    match=(labels==j)&bank.valid&(bank.values.abs().sum((2,3))>0)
                    hit=match.gather(1,sim.argmax(1,keepdim=True)).flatten()
                    audit.append(torch.stack([match.any(1),hit,clone.opened,correct],1))
                    right=bank.values[torch.arange(len(x),device=M.DEV),match.long().argmax(1)]*match.any(1)[:,None,None]
                    def trial(cut,force=False):
                        twin=copy.copy(c)
                        for k,v in vars(c).items():
                            if torch.is_tensor(v):setattr(twin,k,v.clone())
                        twin.threshold=cut
                        if force:twin.reader=lambda q,_:fn(q,right)
                        return (twin.act(z)==4)==bool(y)
                    trials.append(torch.stack([trial(-1.),trial(float('inf')),trial(-1.,True)],1))
            for beat in range(48 if law=='time' else 34):
                if law=='time':
                    j=((beat+1)//12+flip)%3
                    if beat in (25,36,47) and j!=1:probe(x[:,0],j==0)
                    cue=beat in (0,12,24)
                    delta=[W.GAIN,0.,-W.HARM][j]
                    z=x[:,0].clone()
                else:
                    cue=beat%17==0
                    j=beat//17
                    z=x[:,j].clone()
                    delta=W.GAIN if j==flip else -W.HARM
                if not cue:
                    z[:,:480]=0;z[:,480]=c.r;z[:,482:491]=c.last
                a=c.act(z)
                if cue:a.fill_(4)
                store=z[:,481]
                dr=W.O.whole((store+(delta if cue else 0.)-d).clamp(0,1))-W.O.whole(store)
                if watch:
                    bank=c.bank
                    weak=bank.values.square().sum((2,3)).masked_fill(~bank.valid,-1).argmin(1)
                    labels[(dr!=0),weak[dr!=0]]=j if cue else -1
                c.observe(a,alive,dr)
            if law!='time':
                for j in range(2):probe(x[:,j],j==flip)
        answers.append(torch.stack(groups,1).cpu().numpy())
    z=np.stack(answers,2)
    print(tag,b,law,z.mean((0,1)),flush=True)
    np.savez_compressed(dst/f'rung30_b{tag}_{b}{law}.npz',rows=z,arms=torch.stack(trials,1).cpu().numpy() if trials else np.empty(0),trace=torch.stack(audit,1).cpu().numpy() if audit else np.empty(0))
if __name__=='__main__':
    for law in sys.argv[1:]:
        for tag in ['home']+[m+str(s) for s in (6,7,8) for m in 'KR']:
            for b in (0,1):test(tag,b,law)


