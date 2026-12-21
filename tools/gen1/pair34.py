"""Paired B/C controls and replay-only A checkpoints; no change to grow_step."""
from world32_train import *
from home12 import Switch
import os
folder=cache/'pair34';folder.mkdir(exist_ok=True)
def start(tag):
    if tag.startswith('A'):return begin()
    net,opt,gen=rs.load(cache/'home12/300.pt')
    frozen,g=parent('home12')
    assert int(opt.state[net.cell.weight_hh]['step'])==600
    assert all(torch.equal(v,frozen.state_dict()[k]) for k,v in net.state_dict().items())
    return net,opt,gen,Slots(frozen,1,g)
def core(tag,net,n,code):
    return Agent(net,n,code) if tag.startswith('A') else Real(net,n,code.genes,'on')
@torch.no_grad()
def monitor(tag,net,code):
    net.eval()
    w=W.World(128,32004000)
    c=core(tag,net,128,code)
    hs=[]
    try:
        for t in range(384):
            a=c.act(M.sense9(w.picture(),c.r,w.store,c.last,w.body()))
            al=w.alive.clone();dr,_,_=w.step(a);c.observe(a,al,dr)
            hs.append(c.h[al])
    finally:w.pool.shutdown()
    v=torch.cat(hs);eig=torch.linalg.eigvalsh(torch.cov(v.T.double()))
    q=dict(survive=w.alive.float().mean().item(),dead=(v.std(0)<.001).float().mean().item(),sat=((v.abs()>=.99).float().mean(0)>=.95).float().mean().item(),dim=float(eig.sum().square()/eig.square().sum()))
    w=Rooms(128,34000000)
    c=core(tag,net,128,code);logs=[]
    try:
        for t in range(191):
            a=c.act(M.sense9(w.picture(),c.r,w.store,c.last,w.body()))
            al=w.alive.clone();dr,k,_=w.step(a);c.observe(a,al,dr)
            logs.append(torch.stack([k>=0,dr>0],1))
    finally:w.pool.shutdown()
    z=torch.stack(logs,1).cpu().numpy()[np.arange(128)[:,None],w.cut[:,None]+np.arange(96)]
    hit,good=z.transpose(2,0,1)
    hit&=w.cut[:,None]+np.arange(96)<w.cuts[:,1,None]
    cnt=hit.cumsum(1)
    first=(hit&good&(cnt==1)).any(1);three=(hit&good&(cnt<=3)).any(1)
    q.update(first=first.mean(),later=(three&~first).mean(),three=three.mean())
    return q

def parts(net,opt,old):
    out={}
    for name in ('cell','pre','prex','far','mem32'):
        ps=[(k,p) for k,p in net.named_parameters() if k.split('.')[0]==name]
        if not ps:continue
        def rms(v):return float(torch.cat([t.flatten() for t in v]).square().mean().sqrt())
        out[name]=[rms([p.detach()-old[k] for k,p in ps]),rms([opt.state[p]['exp_avg_sq'].sqrt() for k,p in ps]) if all('exp_avg_sq' in opt.state.get(p,{}) for k,p in ps) else None]
        if name=='far':out[name].append(rms([net.opt_far.state[p]['exp_avg_sq'].sqrt() for k,p in ps]))
    return out

def train(tag):
    s=int(tag[1]);isA=tag[0]=='A'
    net,opt,gen,code=start(tag)
    hist=[];deltas=[];first=0
    file=folder/f'{tag}.pt';log=dst/f'pair34_{tag}.json'
    if file.exists():
        d=torch.load(file,map_location='cpu',weights_only=True)
        net.load_state_dict(d['model']);opt.load_state_dict(d['adam']);net.opt_far.load_state_dict(d['far'])
        gen.set_state(d['generator']);first=d['u']+1
        r=json.loads(log.read_text());hist=r['history'][:d['u']//10+1];deltas=r['updates'][:d['u']]
        if hist[-1]['stop'] or first>300:return
    if isA:orig=json.loads((dst/f'world32_train{s}.json').read_text())
    now=time.monotonic()
    for k in range(first,301):
        if k:
            old={n:p.detach().clone() for n,p in net.named_parameters()}
            seed=32100000+1000*s+k
            if isA:update(net,opt,gen,code,seed)
            else:
                net.train();w=(Switch if tag[0]=='C' else Rooms)(128,seed)
                try:batch=M.live(net,w,gen,sample=0.)
                finally:w.pool.shutdown()
                M.grow_step(net,opt,batch)
                del batch
            deltas.append(parts(net,opt,old))
        if k%10==0:
            q=monitor(tag,net,code)
            if k==0:assert q['survive']==.671875
            q.update(step=k,stop=q['survive']<.671875-.08)
            if isA:
                assert q['survive']==orig[k//10]['survive'],(tag,k,q)
                if k==orig[-1]['step']:
                    end=torch.load(dst/f'world32_end{s}.pt',map_location=M.DEV,weights_only=True)
                    q['exact']=all(torch.equal(v,end[name]) for name,v in net.state_dict().items())
            hist.append(q)
            print(tag,k,q['survive'],q['later'],q['stop'],round(time.monotonic()-now),flush=True)
            log.write_text(json.dumps(dict(history=hist,updates=deltas)))
            rs.save(file.with_suffix('.tmp'),k,net,opt,gen);file.with_suffix('.tmp').replace(file)
            torch.save(net.state_dict(),folder/f'{tag}_{k}.pt')
            if q['stop'] or k==300:
                if isA:assert q['exact']
                torch.save(net.state_dict(),dst/f'pair34_end{tag}.pt')
                return
if __name__=='__main__':
    for tag in sys.argv[1:]:train(tag)

