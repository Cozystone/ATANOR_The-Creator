"""One uninterrupted room. No intervention in the tagged controller."""
from assay import World,M,torch,np,models,verify,dst,Learner
import sys
def neckless(w):
    gaze,eye=w.gaze,w.eye
    w.gaze=w.yaw
    w.eye=w.pos+.1*w.pitch.cos()[:,None]*torch.stack([w.yaw.cos(),w.yaw.sin()],1)
    try:return w.picture()
    finally:w.gaze,w.eye=gaze,eye

class Room(World):
    def picture(self):
        if self.mask:return neckless_view(self)
        return super().picture()

def neckless_view(w):
    w.mask=False
    try:return neckless(w)
    finally:w.mask=True

def visible(pic,col):
    v=pic.reshape(len(pic),3,160).transpose(1,2)[:,48:]
    unit=torch.nn.functional.normalize
    return (((unit(v,dim=2)@unit(col,dim=2).transpose(1,2))>.996)&(v.amax(2)>.68)[:,:,None]).any(1)

@torch.no_grad()
def play(net,seed,mode,n=512):
    w=Room(n,seed)
    w.mask=mode.endswith('mask')
    g=Learner(n,'learned')
    if mode.startswith('agent'):
        from instrumental import Credit
        if 'Rate' in mode:
            from rate import Rate
            policy=Rate(n,mode)
        else:policy=Credit(n,mode)
    log=[]
    prev=torch.zeros(n,3,dtype=torch.bool,device=M.DEV)
    def choose(t,lg,x,h):
        nonlocal prev
        score=g.score(x,lg)
        a=score.argmax(1)
        if mode.startswith('agent'):a=policy.act(x,score)
        v=visible(x[:,:480],w.col)
        flat=visible(torch.nn.functional.avg_pool2d(neckless(w),4).flatten(1),w.col) if not w.mask else v
        extra=v&~flat
        log.append(torch.stack([w.alive,a,w.meals,w.harms,w.nyaw,(extra&~prev).any(1),extra.any(1),w.store,(v&~prev).any(1),score.argmax(1)],1))
        prev=v
        return a
    M.roll(net,w,act=choose)
    w.pool.shutdown()
    z=torch.stack(log,1).cpu().numpy()
    end=torch.stack([w.alive,w.meals,w.harms],1).cpu().numpy()
    np.savez_compressed(dst/f'life{seed}_{mode}.npz',z=z,end=end)
    al=z[:,:,0]>0
    print(seed,mode,end.sum(0),((z[:,:,5]*al).sum()),(al&np.isin(z[:,:,1],[5,6])).sum(),flush=True)
if __name__=='__main__':
    verify()
    net=next(models())[2]
    for mode in sys.argv[2:]:play(net,int(sys.argv[1]),mode)
