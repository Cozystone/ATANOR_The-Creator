from key22_eval import *
@torch.no_grad()
def run(tag):
    cls,net,g,mode=load('home' if tag=='homeerase' else tag)
    if tag=='homeerase':cls,g=Erase,(g,None)
    cases=[]
    for j in range(4):
        seed=22800000+10*j
        w=room(512,seed,'color')
        c=cls(net,512,g,mode)
        log=[]
        try:
            play(w,c,96)
            for k in range(7):
                change(w,'color',seed+100+k)
                y,_=play(w,c,96)
                log.append(torch.stack([y[:,0,2],y[:,:,4].amax(1),y[:,-1,1]],1).numpy())
        finally:w.pool.shutdown()
        cases.append(np.stack(log))
    z=np.concatenate(cases,1)
    np.savez_compressed(dst/f'key22_seven_{tag}.npz',rows=z)
    print(tag,z.sum(1),np.mean(z[:,:,1].sum(1)/z[:,:,0].sum(1)),flush=True)
if __name__=='__main__':
    for tag in (sys.argv[1:] or ['home','erase','bare','homeerase']):run(tag)

