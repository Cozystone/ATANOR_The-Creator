"""Diagnostic only. Refit copies of far on disjoint rooms, no test feedback."""
from forks import *
import copy
def batches():
    for j in range(int((cache/'count').read_text())):
        yield torch.load(cache/f'{j}.pt',map_location=M.DEV,weights_only=True)
def compare():
    torch.manual_seed(441)
    net=next(models())[2]
    data=[]
    for s,v,m in batches():
        data.append((s[-1,:,497:502],s[-1,:,-128:],v,m))
    lg,h,v,m=map(torch.cat,zip(*data))
    z=torch.cat([h[:,None].expand(-1,5,-1),torch.eye(9,device=M.DEV)[None,:5].expand(len(h),-1,-1)],2)
    far=net.far(z).detach()[...,0]
    i=torch.arange(len(m),device=M.DEV)
    train=(i%2==0)&m
    test=(i%2==1)&m
    print('n baseline hit/lost, tied maxima, random hit',int(m.sum()),metrics(v[m],lg[m].argmax(1)).mean(0).tolist(),float(((v[m]==v[m].amax(1,True)).sum(1)>1).float().mean()),float((v[m]==v[m].amax(1,True)).float().mean()))
    pred={'base':lg,'far':far,'near':lg-far}
    for name in ['preferred','uniform','all']:
        head=copy.deepcopy(net.far)
        opt=torch.optim.Adam(head.parameters(),lr=.002)
        a=lg.argmax(1) if name=='preferred' else torch.randint(5,(len(v),),device=M.DEV)
        for _ in range(200):
            p=head(z)[...,0]
            d=(p-v).square()
            loss=(d if name=='all' else d[i,a])[train].mean()
            opt.zero_grad();loss.backward();opt.step()
        pred[name]=head(z).detach()[...,0]
    res={k:metrics(v[test],p[test].argmax(1)).mean(0).tolist() for k,p in pred.items()}
    print(res)
    (dst/'diagnostic.json').write_text(json.dumps(res))
if __name__=='__main__':compare()
