"""Read-only cross-seed check on real contacts. Assess the learned ranking target."""
from rung30_fit import *
@torch.no_grad()
def probe():
    net,_=parent('home12')
    print('data reader n positive action4 correct_positive correct_negative balanced')
    for seed in range(3):
        a,_=pack(seed)
        z=F.linear(a[:,:128],net.far[0].weight[:,:128],net.far[0].bias)[:,:,None]+a[:,208:784].reshape(-1,64,9)
        action=a[:,784].long()
        y=a[:,785]>0
        for s in (0,6,7,8):
            change=modify(reader30(s),a[:,128:144],a[:,144:208]) if s else 0
            p=score(a[:,786:795],z+change,net.far[2].weight[:,:,None])
            pick=p.argmax(1)==action
            t=pick[y].float().mean()
            f=(~pick[~y]).float().mean()
            print(seed+6,s,len(a),*[round(float(v)*100,2) for v in (y.float().mean(),(action==4).float().mean(),t,f,(t+f)/2)],flush=True)
if __name__=='__main__':probe()
