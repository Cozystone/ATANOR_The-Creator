from pair10_joint import *
from joint4 import life as native_life
from due_order import events
def baseline(tag):
    net,g=make()
    if tag=='new':g=model(net,dst/'pair10.pt')
    rows=[]
    for i in range(4):
        l,y=native_life(net,g,'on',10013000+i,512,384,None,None,True)
        ix,t,v,h=events(l)
        hits=np.bincount(ix,h.any(1),minlength=512)
        count=np.bincount(ix,minlength=512)
        rows.append(np.column_stack([hits,count,y]))
        print(tag,i,y.mean(),hits.sum()/count.sum(),flush=True)
    np.savez_compressed(dst/f'pair10_preserve_{tag}.npz',a=np.concatenate(rows))
if __name__=='__main__':baseline(sys.argv[1])
