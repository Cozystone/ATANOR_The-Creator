from bridge_room import *
from assay import W
@torch.no_grad()
def diagnostic(net,seed,mode):
    n=512;w=World(n,seed);g=Learner(n,'learned');m=Route(n,'simple')
    h=torch.zeros(n,128,device=M.DEV);r=h[:,0];last=h[:,:9]
    eye=torch.eye(9,device=h.device);log=[]
    cols=W.O.COLS.to(M.DEV);i=torch.arange(n,device=M.DEV)
    for t in range(384):
        x=M.sense9(w.picture(),r,w.store,last,w.body())
        h=net.cell(x,h);z=M.logits9(net,h,x)
        if t==128:snapshot=torch.cat([x,h,z],1).cpu().numpy()
        if mode in ('manual','fork','one'):manual=m.score(x,z)
        if mode=='base':a=z.argmax(1)
        elif mode=='manual' or (mode=='fork' and t>=128):a=manual.argmax(1)
        else:a=g.score(x,z).argmax(1)
        if mode=="one" and t==128:a=manual.argmax(1)
        _,d,peer=w._rays(w.eye,w.gaze[:,None]-cols[None])
        z,k=d.min(1)
        far=w._dbfar.gather(1,k[:,None])[:,0]*cols.cos()
        zn=(z*cols.cos()).clamp_min(.05)
        lo=-W.O.FY*(w.box_h-W.O.EYE)
        top=torch.minimum(lo/zn,lo/far.clamp_min(.05))
        bottom=W.O.FY*W.O.EYE/zn
        bias=.5-W.O.HOR+(W.O.FY*w.pitch.tan())[:,None]
        pixels=((bottom-bias).floor().clamp(-1,39)-(top-bias).ceil().clamp(0,40)+1).clamp_min(0)
        count=torch.zeros(n,3,device=M.DEV).scatter_add_(1,w.role.gather(1,k),torch.where(z.isfinite()&(z<=peer),pixels,0))
        _,d,peer=w._rays(w.pos,w.yaw[:,None]);dist,obj=d[:,:,0].min(1)
        reach=torch.where((dist<=W.REACH)&(dist<peer[:,0]),w.role[i,obj],3)
        al=w.alive.clone();store=w.store.clone()
        last=eye[a]*al[:,None]
        change,hit,_=w.step(a);r=10*change
        contact=torch.where(hit>=0,w.role[i,hit],3)
        log.append(torch.stack([al,a,store,r,reach,contact,*count.unbind(1)],1))
    w.pool.shutdown()
    y=torch.stack([w.alive,w.meals,w.harms],1).cpu().numpy()
    print(mode,seed,y.sum(0),flush=True)
    np.savez_compressed(dst/f'omit_{seed}_{mode}.npz',y=y,x=snapshot,log=torch.stack(log,1).cpu().numpy())
if __name__=='__main__':
    verify();net=next(models())[2]
    for seed in range(int(sys.argv[1]),int(sys.argv[2])):
        for mode in sys.argv[3:]:diagnostic(net,seed,mode)
