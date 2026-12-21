from rung23_eval import *
@torch.no_grad()
def run(seed,law):
    data=torch.load(cache/'rung23_b.pt',weights_only=True,map_location=M.DEV)
    x=torch.cat([d[0] for d in data])[:2048]
    logs=[]
    class C(bind(seed,'on')):
        def act(s,x):
            a=super().act(x)
            if s.tick==34:
                dw=s.reader(s.q,s.S)
                other=s.reader(s.q,s.S.roll(1,0))
                h=s.h;m=s.net
                ha=torch.cat([h[:,None].expand(-1,9,-1),s.eye.expand(len(h),-1,-1)],2)
                near=m.fore(ha,x[:,None].expand(-1,9,-1))[:,:,480]
                z=F.linear(h,m.far[0].weight[:,:128],m.far[0].bias)[:,:,None]
                def score(p):return near+((z+p).tanh()*m.far[2].weight[:,:,None]).sum(1)
                own=score(s.p);foreign=score(s.p+(other-dw))
                top=own.topk(2).values
                logs.append(torch.stack([s.S.abs().sum((1,2))>0,s.fire,(s.S-s.S.roll(1,0)).abs().mean((1,2)),(dw-other).abs().mean((1,2)),(own-foreign).abs().amax(1),top[:,0]-top[:,1],a,foreign.argmax(1)],1))
            return a
    q,s,a,y=scene_log(C,x,data[0][1],law)
    z=torch.cat(logs)
    out=torch.cat([z,torch.stack([a!=z[:,7],(a==4)==y.bool(),(z[:,7]==4)==y.bool()],1)],1).cpu().numpy()
    print(seed,law,out.mean(0),flush=True)
    np.savez_compressed(dst/f'rung23_ladder{seed}_{law}.npz',rows=out)
if __name__=='__main__':
    for i in range(2):
        for law in ('color','mirror'):run(i,law)
