"""First reversal only as a frozen G6 evaluation. No optimizer."""
from rung25_near import *
@torch.no_grad()
def evaluate(mode,block,s):
    data=[];net,g=parent('home12')
    for j in range(4):
        seed=(25120000 if mode=='C' else 25220000)+j
        w=room(512,seed,'color')
        c=agent(s,'home' if s==0 else mode,block)(net,512,g,'on')
        try:
            play(w,c,96)
            change(w,'color',seed+100)
            y,_=play(w,c,288)
            data.append(y[:,:,4].amax(1).cpu().numpy())
        finally:w.pool.shutdown()
    z=np.concatenate(data)
    print(mode,block,s,z.mean(),flush=True)
    np.savez_compressed(dst/f'rung25_switch{mode}{block}{s}.npz',rows=z)
if __name__=='__main__':
    for s in [0,6,7]:evaluate(sys.argv[1],int(sys.argv[2]),s)
