"""Paired G8 and ranking ladder on previously collected fixed paths."""
from rung28 import *
@torch.no_grad()
def quiet():
    net,g=parent('home12')
    for b in (0,1):
        v=torch.load(cache/f'rung24base{b}.pt',weights_only=True,map_location='cpu')
        for s in (6,7,8):
            results={}
            for mode in 'K':
                tag=mode+str(s); c=actor(tag,b)(net,512,g,'on')
                reader=(read if mode=='F' else raw)(s,'old',net)
                vals=[]
                for step in v:
                    x=step.to(M.DEV);q=x[:,:16];n=x[:,80:89];z=x[:,89:665].view(-1,64,9)
                    opened=n.std(1)>c.threshold
                    a=c.bank.read(q);t=c.bank.read(q,True)
                    d=reader(q,a)*opened[:,None,None];e=reader(q,t)*opened[:,None,None]
                    w=net.far[2].weight[:,:,None]
                    off=score(n,z,w);own=score(n,z+d,w);swap=score(n,z+e,w)
                    best=own.topk(2).values
                    orig=off.argmax(1);new=own.argmax(1);alt=swap.argmax(1)
                    alive=x[:,-6]>0
                    vals.append(torch.stack([alive,x[:,-5],opened,(a-t).abs().mean((1,2)),(d-e).abs().mean((1,2)),(own-swap).abs().amax(1),best[:,0]-best[:,1],new!=alt,new!=orig,x[:,-3],((new==4)==(x[:,-1]>0)).float()-((alt==4)==(x[:,-1]>0)).float(),orig!=x[:,-7],c.bank.valid.any(1)],1))
                    c.bank.write(q,F.one_hot(x[:,-7].long(),9)*alive[:,None],x[:,-1]*10)
                z=torch.cat(vals).cpu().numpy()
                z=z[z[:,0]>0];assert not z[:,11].any()
                summary=[]
                for m in (0,1):
                    r=z[z[:,1]==m]
                    summary.append([len(r),*r[:,2:9].mean(0,dtype=float),float(r[r[:,9]>0,10].mean()),float(r[:,12].mean())])
                results[tag]=summary
                print(b,tag,1-summary[0][7],summary[1][8],flush=True)
            (dst/f'rung28_quiet{b}{s}.json').write_text(json.dumps({**json.loads((dst/f'rung28_quiet{b}{s}.json').read_text()),**results}))
if __name__=='__main__':quiet()

