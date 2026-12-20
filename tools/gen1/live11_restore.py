from live11_eval import *
@torch.no_grad()
def isolate(mode):
    net,g=get('new')
    parent,_=get('base')
    altered=[k for k,v in net.state_dict().items() if not torch.equal(v,parent.state_dict()[k])]
    print(altered)
    assert all(k.startswith(('cell.','far.')) for k in altered)
    getattr(net,mode).load_state_dict(getattr(parent,mode).state_dict())
    c=Real(net,256,g,'on')
    w=room(256,10102200,'color')
    rows=[]
    try:
        play(w,c,96,True)
        for k in range(3):
            change(w,'color',10102300+k)
            y,_=play(fork(w),twin(c,'carry'),96)
            rows.append(y)
            if k<2:play(w,c,96,True)
    finally:w.pool.shutdown()
    np.savez_compressed(dst/f'live11_reset_{mode}.npz',log=torch.stack(rows).numpy())
if __name__=='__main__':isolate(sys.argv[1])
