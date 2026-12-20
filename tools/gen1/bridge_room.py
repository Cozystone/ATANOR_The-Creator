from assay import M,World,Learner,models,verify,torch,np,dst,sys
from route import Route
@torch.no_grad()
def run(net,n,seed,mode):
    w=World(n,seed)
    g=Route(n,'simple') if mode=='manual' else Learner(n,'learned')
    h=torch.zeros(n,128,device=M.DEV);r=h[:,0];last=h[:,:9]
    eye=torch.eye(9,device=h.device);log=[]
    for t in range(384):
        x=M.sense9(w.picture(),r,w.store,last,w.body())
        h=net.cell(x,h)
        a=g.score(x,M.logits9(net,h,x)).argmax(1)
        last=eye[a]*w.alive[:,None]
        log.append(torch.stack([a,w.alive],1))
        r=10*w.step(a)[0]
    w.pool.shutdown()
    y=torch.stack([w.alive,w.meals,w.harms],1).cpu().numpy()
    print(mode,seed,y.sum(0),flush=True)
    np.savez_compressed(dst/f'bridge_{seed}_{mode}.npz',y=y,log=torch.stack(log,1).cpu().numpy())
if __name__=='__main__':
    verify();net=next(models())[2]
    for seed in range(9950100,9950102):
        for mode in ('fixed','manual'):run(net,512,seed,mode)
