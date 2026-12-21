"""Post-hoc strength sensitivity only. No weights, no policy selection."""
from rung30_fit import *

@torch.no_grad()
def check():
    x,d=get(30)
    w=parent('home12')[0].far[2].weight[:,:,None]
    print('seed gain acc useful harmful pushes_right')
    for s in (6,7,8):
        r=reader30(s)
        q,m,n,z,t=sample(x,d,r)
        def margin(change):
            p=score(n,z+change,w)
            return p[:,4]-torch.cat([p[:,:4],p[:,5:]],1).amax(1)
        v=modify(r,q,m)
        old=margin(0);ok=(old>0)==t.bool()
        for gain in (1,2,4,8,16):
            new=margin(v*gain)
            now=(new>0)==t.bool()
            print(s,gain,*[round(100*float(a.float().mean()),3) for a in (now,now&~ok,ok&~now,(new-old)*(2*t.float()-1)>0)])
if __name__=='__main__':check()
