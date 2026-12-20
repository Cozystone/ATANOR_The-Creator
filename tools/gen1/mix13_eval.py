from pair10_joint import *
from joint4 import life as native
from due_order import events

def get(tag):
    net,g=make()
    if tag=='vital':return net,g
    assert tag in ['home12','mix13']
    hashes=json.loads((dst/f'{tag}_refit.json').read_text())
    for f in [tag+'.pt',tag+'_refit.pt']:
        assert hashlib.sha256((dst/f).read_bytes()).hexdigest()==hashes[f]
    net.load_state_dict(torch.load(dst/(tag+'.pt'),map_location=M.DEV,weights_only=True))
    return net,model(net,dst/(tag+'_refit.pt'))

def ordinary(tag):
    net,g=get(tag);rows=[]
    for k in range(4):
        l,y=native(net,g,'on',10300000+k,512,384,None,None,True)
        ix,_,v,h=events(l)
        rows.append(np.column_stack([np.bincount(ix,h.any(1),minlength=512),np.bincount(ix,minlength=512),y]))
        print(tag,k,y.mean(),h.any(1).mean(),flush=True)
    np.savez_compressed(dst/f'mix13_{tag}_ordinary.npz',rows=np.concatenate(rows))

def summarize(y):
    whole,end,al,touch,food,harm=y.numpy().transpose(2,0,1)
    first=(touch.cumsum(1)==1)&(touch>0)
    need=(first&(food==0)).any(1)
    return np.column_stack([96-(food.cumsum(1)>0).sum(1),food.max(1),al[:,0],end[:,-1],
        whole.mean(1),touch.max(1),((touch.cumsum(1)>1)&(food.cumsum(1)==0)&(harm>0)).sum(1),need,need*food.max(1)])

@torch.no_grad()
def assay(tag,law,protect,stable=False):
    net,g=get(tag)
    c=Real(net,256,g,'on')
    w=room(256,10301000+(law=='order'),law)
    results=[]
    try:
        play(w,c,96,protect)
        for k in range(7):
            seed=10302000+k
            if not stable:change(w,law,seed)
            rows=[]
            modes=['carry','memory','all'] if tag=='mix13' and not stable else ['carry']
            for mode in modes:
                b=fork(w)
                if stable:
                    for j in range(k+1):change(b,law,10302000+j)
                rows.append(summarize(play(b,twin(c,mode),96)[0]))
            rows.append(summarize(play(w,c,96,protect)[0]))
            results.append(np.stack(rows))
            print(tag,law,protect,stable,k,rows[0][:,1].mean(),rows[0][:,2].sum(),flush=True)
    finally:w.pool.shutdown()
    np.savez_compressed(dst/f'mix13_{tag}_{law}_{int(protect)}_{int(stable)}.npz',rows=np.stack(results))
if __name__=='__main__':
    for case in sys.argv[2:]:
        if case=='ordinary':ordinary(sys.argv[1])
        else:assay(sys.argv[1],case.split('-')[0],'-p' in case,'-s' in case)
