from rung25_gate import *
@torch.no_grad()
def ladder(v,s):
    a=factory(diag.analyze.__wrapped__,reader=reader)(v,s,'C')
    x=v.flatten(0,1)
    x=x[x[:,-6]>0]
    t=json.loads((dst/'rung25_fit.json').read_text())[s-6]['threshold']
    opened=match(x[:,:16].to(M.DEV),x[:,16:80].reshape(-1,16,4).to(M.DEV)).cpu()>t
    y=x[:,-5]>0
    counts=[int(k.sum()) for k in [opened&y,opened&~y,~opened&y,~opened&~y]]
    print(s,counts,flush=True)
    return dict(rows=a,counts=counts)
@torch.no_grad()
def run():
    for b in (0,1):
        baseline=torch.load(cache/f'rung24base{b}.pt',weights_only=True,map_location='cpu')
        for s in (6,7):
            ref=ladder(baseline,s)
            src=inspect.getsource(diag.record.__wrapped__).replace("Slots(net,n,g,'off')","candidate(net,n,g,'on')")
            ns=dict(vars(diag),candidate=cls(s,'C',b));exec(src,ns)
            v=ns['record'](25100000,bool(b))
            x=v.flatten(0,1);x=x[x[:,-6]>0]
            threshold=json.loads((dst/'rung25_fit.json').read_text())[s-6]['threshold']
            opened=match(x[:,:16].to(M.DEV),x[:,16:80].reshape(-1,16,4).to(M.DEV)).cpu()>threshold
            y=x[:,-5]>0
            counts=[int(k.sum()) for k in [opened&y,opened&~y,~opened&y,~opened&~y]]
            print('live',b,s,counts,flush=True)
            (dst/f'rung25_ladder{b}{s}.json').write_text(json.dumps(dict(ref=ref,live=counts)))
if __name__=='__main__':run()
