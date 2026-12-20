from omit_diag import *
from omit_read import load
@torch.no_grad()
def run(net,s,mode):
    l=load('fixed',s,1)[0]
    n=len(l);w=World(n,s);g=Learner(n,'learned')
    if mode=='manual':manual=Route(n,'simple')
    h=torch.zeros(n,128,device=M.DEV);r=h[:,0];last=h[:,:9]
    eye=torch.eye(9,device=h.device);idx=torch.arange(n,device=h.device)
    start=torch.full((n,),500,device=h.device,dtype=torch.long)
    old=torch.as_tensor(l,device=h.device)
    log=[];feat=torch.zeros(n,128+9*3+4,device=h.device)
    for t in range(384):
        x=M.sense9(w.picture(),r,w.store,last,w.body())
        h=net.cell(x,h)
        z=M.logits9(net,h,x);b=g.score(x,z);delta=b-z
        habit=z.argmax(1);a=b.argmax(1);prop=delta.argmax(1)
        p=x[:,:480].reshape(n,3,160).transpose(1,2)
        sim=torch.nn.functional.normalize(p,dim=2)@g.keys.mT
        vis=((sim>.996)&(g.val[:,None]>.35)).any(2)&(p.amax(2)>.68)&(torch.arange(160,device=h.device)[None]>=48)
        al=w.alive.clone();visible=vis.any(1)&al
        conflict=visible&(delta.amax(1)>0)&(prop!=habit)
        _,d,peer=w._rays(w.pos,w.yaw[:,None]);dist,k=d[:,:,0].min(1)
        reach=al&(dist<=W.REACH)&(dist<peer[:,0])&(w.role[idx,k]==0)
        first=(start==500)&conflict&~reach&(old[:,t,6]>=16)&(t>=128)&(t<=352)
        start[first]=t
        margin=z[idx,habit]-z[idx,prop]
        features=torch.cat([h,z,delta,g.n,torch.stack([w.store,vis.sum(1),margin,delta.amax(1)],1)],1)
        feat[first]=features[first]
        chose=a==prop
        if mode=='manual':a=torch.where(t>=start,manual.score(x,z).argmax(1),a)
        if mode=='other':a=torch.where(first,torch.where(chose,habit,prop),a)
        if mode=='habit':a=torch.where((t>=start)&(t<start+32),habit,a)
        last=eye[a]*al[:,None]
        dr,hit,_=w.step(a);r=10*dr
        meal=(hit>=0)&(w.role[idx,hit]==0)&al
        log.append(torch.stack([a,reach,meal,al,r,visible,conflict,chose,habit,prop],1))
    w.pool.shutdown()
    z=torch.stack(log,1).cpu().numpy();u=start.cpu().numpy()
    mask=np.arange(384)<u[:,None]
    if mode=='normal':mask[:]=True
    assert np.array_equal(z[:,:,0][mask],l[:,:,1][mask])
    assert np.array_equal(z[:,:,4][mask],l[:,:,3][mask])
    assert np.array_equal(z[:,:,1][mask],((l[:,:,0]>0)&(l[:,:,4]==0))[mask])
    print(s,mode,(u<384).sum(),flush=True)
    np.savez_compressed(dst/f'arbit_{s}_{mode}.npz',z=z,t=u,x=feat.cpu().numpy())
if __name__=='__main__':
    verify();net=next(models())[2]
    if sys.argv[1]=='manual':
        for s in map(int,sys.argv[2:]):run(net,s,'manual')
        sys.exit()
    for s in map(int,sys.argv[1:]):
        for m in ('normal','other','habit'):run(net,s,m)
