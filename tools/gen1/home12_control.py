from home12_eval import *
@torch.no_grad()
def control(tag):
    net,g=get(tag)
    results=[]
    for protect in [False,True]:
        c=Real(net,512,g,'on')
        w=room(512,10205000,'color')
        try:
            play(w,c,96,protect)
            change(w,'color',10205001)
            y=[]
            for reset in [False,True]:
                v=fork(w)
                if not reset:v.store=w.store.clone()
                z,_=play(v,twin(c,'carry'),96)
                y.append(z[:,:,4].max(1).values)
            results.append(torch.stack(y))
            print(tag,protect,w.alive.sum(),torch.stack(y).mean(1),flush=True)
        finally:w.pool.shutdown()
    np.savez_compressed(dst/f'home12_control_{tag}.npz',y=torch.stack(results).numpy())
if __name__=='__main__':control(sys.argv[1])
