"""Replay the ten individual updates from the saved pre-drop optimizer snapshot."""
from pair34 import *
def focus(tag):
    f=folder/f'{tag}_before.pt'
    while not f.exists():time.sleep(5)
    time.sleep(1)
    n,opt,g,code=start(tag)
    d=torch.load(f,map_location='cpu',weights_only=True)
    n.load_state_dict(d['model']);opt.load_state_dict(d['adam']);n.opt_far.load_state_dict(d['far'])
    g.set_state(d['generator'])
    ref=json.loads((dst/f'world32_train{tag[1]}.json').read_text())
    assert d['u']==ref[-2]['step']
    hist=[]
    for k in range(d['u']+1,d['u']+11):
        update(n,opt,g,code,32100000+int(tag[1])*1000+k)
        q=monitor(tag,n,code);q['step']=k
        print(tag,k,q['survive'],q['dim'],flush=True);hist.append(q)
    target=torch.load(dst/f'world32_end{tag[1]}.pt',map_location=M.DEV,weights_only=True)
    assert all(torch.equal(v,target[key]) for key,v in n.state_dict().items())
    (dst/f'pair34_focus{tag}.json').write_text(json.dumps(hist,indent=2))
if __name__=='__main__':
    for t in sys.argv[1:]:focus(t)
