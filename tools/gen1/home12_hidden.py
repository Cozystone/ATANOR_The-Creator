from home12_eval import *
@torch.no_grad()
def run(tag):
    net,g=get(tag)
    n=512
    c=Real(net,n,g,'on')
    w=room(n,10209000,'color')
    rows=[]
    try:
        play(w,c,96,True)
        change(w,'color',10209001)
        for mode in ['carry','clear_h','only_h','all']:
            d=twin(c,'all' if mode in ['only_h','all'] else 'carry')
            if mode=='only_h':d.h=c.h.clone()
            if mode=='clear_h':d.h.zero_()
            y,_=play(fork(w),d,96)
            rows.append(y[:,:,4].max(1).values)
            print(tag,mode,float(rows[-1].mean()),flush=True)
    finally:w.pool.shutdown()
    np.savez_compressed(dst/f'home12_hidden_{tag}.npz',y=torch.stack(rows).numpy())
if __name__=='__main__':run(sys.argv[1])
