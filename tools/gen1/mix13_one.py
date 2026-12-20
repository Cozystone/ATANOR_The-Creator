"""Natural test after one switch. Childhood only is protected where specified."""
from mix13_eval import *
@torch.no_grad()
def one(tag,protected):
    net,g=get(tag)
    results=[]
    for i in range(2):
        c=Real(net,512,g,'on')
        w=room(512,10305000+i,'color')
        try:
            play(w,c,96,protected)
            change(w,'color',10305200+i)
            y,_=play(w,c,288)
            food=y[:,:,4].numpy()
            alive=y[:,-1,1].numpy()
            results.append(np.column_stack([y[:,0,2].numpy(),food[:,:96].max(1),food.max(1),alive,alive*food.max(1)]))
            print(tag,protected,i,results[-1].mean(0),flush=True)
        finally:w.pool.shutdown()
    np.savez_compressed(dst/f'mix13_one_{tag}_{int(protected)}.npz',rows=np.concatenate(results))
if __name__=='__main__':
    for tag in sys.argv[1:]:
        for protect in [False,True]:one(tag,protect)
