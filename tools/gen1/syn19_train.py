from syn19 import *
def run(arm):
    assert json.loads((dst/'syn19_audit.json').read_text())['original']==[0.,0.]
    net,opt,p,po=init()
    if arm=='c':p=None
    def path(k):return folder/f'{arm}_{k}.pt'
    start=0;log=[]
    for k in range(300,0,-10):
        if path(k).exists():
            d=torch.load(path(k),map_location='cpu',weights_only=True)
            net.load_state_dict(d['net']);opt.load_state_dict(d['opt']);net.opt_far.load_state_dict(d['far'])
            if p:p.load_state_dict(d['p']);po.load_state_dict(d['po'])
            start=k;log=d['log'];break
    def savepoint(k):
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),far=net.opt_far.state_dict(),p=p.state_dict() if p else None,po=po.state_dict(),log=log),path(k))
    if not start:savepoint(0)
    chosen=300
    for k in range(start+1,301):
        net.train()
        D=live(net,p,Triple(128,150600+k))
        loss=grow(net,opt,D,p,po,arm)
        if k%10==0:print(arm,k,loss['foretell'],flush=True)
        if k%50==0:
            net.eval()
            def ordinary(obj):
                w=W.World(128,seed=191010)
                live(net,obj,w)
                return int(w.alive.sum())
            w=Triple(128,191011)
            y=live(net,p,w)
            row=dict(k=k,home=ordinary(p),off=ordinary(None),alpha=torch.quantile(p.alpha.detach().abs().flatten(),torch.tensor([.5,.9,1.],device=M.DEV)).tolist() if p else [])
            for name,t in [('first',w.cut),('third',w.more[1][1])]:
                mask=torch.arange(384,device=M.DEV)[:,None]>=torch.tensor(t,device=M.DEV)
                row[name]=[int(y['AL'][t,np.arange(128)].sum()),int(((y['F']>0)&mask).any(0).sum())]
            log.append(row)
            print(arm,row,flush=True)
            (dst/f'syn19_{arm}.json').write_text(json.dumps(log))
            if arm!='c':
                file=dst/'syn19_c.json'
                while not file.exists() or len(json.loads(file.read_text()))<k//50:time.sleep(5)
                if json.loads(file.read_text())[k//50-1]['home']-row['home']>128*.08:
                    chosen=k-50
                    break
        if k%10==0:savepoint(k)
    d=torch.load(path(chosen),map_location='cpu',weights_only=True)
    torch.save(dict(net=d['net'],p=d['p'],step=chosen),dst/f'syn19_{arm}.pt')
    print('selected',arm,chosen)
if __name__=='__main__':run(sys.argv[1])
