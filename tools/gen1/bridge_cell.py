"""Event-gated Hebbian plasticity of original GRU input weights only."""
from bridge_room import *
from torch.nn.functional import normalize
@torch.no_grad()
def trial(net,n,seed,mode,step,T=384):
    w=World(n,seed);g=Learner(n,'learned')
    h=torch.zeros(n,128,device=M.DEV);r=h[:,0];last=h[:,:9]
    eye=torch.eye(9,device=h.device);log=[];cell=net.cell
    origin=cell.weight_ih[:,:480].reshape(384,3,160)
    weight=cell.weight_ih.repeat(n,1,1)
    bias=cell.bias_ih.repeat(n,1)
    I=torch.eye(3,device=h.device)
    matrix=I.repeat(n,1,1)
    old=None; avg=None
    checkpoints=[]; first=torch.full((n,),T,device=h.device); updates=torch.zeros_like(first)
    for t in range(T):
        x=M.sense9(w.picture(),r,w.store,last,w.body())
        pic=x[:,:480].reshape(n,3,160)
        # Apply the event update AFTER computing the sensory response. All arms
        # use identical batched native GRU, including no-write arm.
        q=torch.bmm(weight,x.unsqueeze(-1)).squeeze(-1)+bias
        u,v,j=q.chunk(3,1)
        b,c,d=torch.nn.functional.linear(h,cell.weight_hh,cell.bias_hh).chunk(3,1)
        h=torch.lerp((j+(u+b).sigmoid()*d).tanh(),h,(v+c).sigmoid())
        a=g.score(x,M.logits9(net,h,x)).argmax(1)
        last=eye[a]*w.alive[:,None]
        log.append(torch.stack([a,w.alive],1))
        event=(r.abs()>.35)&w.alive
        first=torch.where(event&(first==T),t,first);updates+=event
        ix=event.nonzero().flatten()
        if len(ix):
            before=old[ix];after=pic[ix]
            delta=before-after
            # Dominant disappearing local contrast, pooled across locations.
            ctr=before-before.mean(2,keepdim=True)
            power=delta.square().sum(1)*ctr.square().sum(1)
            key=before if 'raw' in mode else ctr
            if 'difference' in mode:key=delta
            key=normalize((key*power[:,None]).sum(2))
            if 'rotate' in mode:key=key.roll(1,1)
            val=r[ix].sign()
            if 'rev' in mode:val=-val
            if 'pos' in mode:val=val.clamp_min(0)
            if 'neg' in mode:val=val.clamp_max(0)
            if 'mute' in mode:val=val*0
            if 'plus' in mode:val=val.abs()
            corr=matrix[ix]-I
            gate=key
            if 'resid' in mode:
                # Local whitening against the spatially varying empirical reference.
                bg=normalize(avg[ix].mean(2))
                gate=normalize(key-bg*(key*bg).sum(1,keepdim=True))
                key=normalize((before*power[:,None]).sum(2)-avg[ix].mean(2)*power.sum(1,keepdim=True))
                if 'energy' in mode:key=bg
                if 'shuf' in mode:gate=gate.roll(1,1)
            if 'quiet' in mode:
                bg=normalize(after.mean(2))
                gate=normalize(key-bg*(key*bg).sum(1,keepdim=True))
                if 'orth' in mode:key=gate
            corr+=step*val[:,None,None]*key[:,:,None]*gate[:,None,:]
            matrix[ix]=I+corr/corr.norm(dim=(1,2),keepdim=True).clamp_min(1)
            if 'resid' in mode:
                corr=matrix[ix]-I
                bias[ix]=cell.bias_ih-torch.einsum('ocp,ncd,ndp->no',origin,corr,avg[ix])
            weight[ix,:,:480]=torch.einsum('ocp,ncd->nodp',origin,matrix[ix]).flatten(2)
        if avg is None:avg=pic.clone()
        else:avg.lerp_(pic,.035)
        old=pic
        r=10*w.step(a)[0]
        if (t+1)%192==0:
            checkpoints.append(torch.stack([w.alive,w.meals,w.harms,first,updates],1).cpu().numpy())
            if (t+1)%384==0:print(seed,mode,t+1,checkpoints[-1][:,:3].sum(0),flush=True)
    w.pool.shutdown()
    y=torch.stack([w.alive,w.meals,w.harms],1).cpu().numpy()
    print(mode,step,seed,y.sum(0),flush=True)
    np.savez_compressed(dst/f'bridge_{seed}_{mode}_{step}.npz',y=y,checkpoints=np.stack(checkpoints),log=torch.stack(log,1).cpu().numpy())
if __name__=='__main__':
    verify();net=next(models())[2]
    for seed in range(int(sys.argv[1]),int(sys.argv[2])):
        for spec in sys.argv[3:]:
            mode,step=spec.split(':');trial(net,512,seed,mode,float(step),1152 if seed>=9950300 else 384)




