"""E9 readout. Original trajectory up to the choice, including recorded action context."""
from diagnose import batches
from organ import *
arms=['base','body','bodywrong','memory','memorywrong','guide','guidewrong']

@torch.no_grad()
def choices():
    records=[]
    for s,v,m in batches():
        s=s[:,m]
        v=v[m]
        lg=s[-1,:,497:506]
        act=[lg[:,:5].argmax(1)]
        for mode in arms[1::2]:
            agent=Organ(len(v),mode)
            for row in s:
                out=agent.score(row[:,:497],row[:,497:506])
            act.extend([out[:,:5].argmax(1),(lg+(out-lg).roll(1,1))[:,:5].argmax(1)])
        records.append(torch.cat([v,torch.stack(act,1)],1).cpu().numpy())
    np.savetxt(dst/'choice.csv',np.concatenate(records),fmt='%.10g',delimiter=',',header=','.join(['v'+str(j) for j in range(5)]+arms))

def ci(d):
    rng=np.random.default_rng(200)
    draws=np.concatenate([rng.choice(d,(250,len(d))).mean(1) for _ in range(20)])
    return np.round([d.mean(),*np.percentile(draws,[2.5,97.5])],6).tolist()

def report():
    r=np.loadtxt(dst/'choice.csv',delimiter=',')
    v=r[:,:5]
    best=v.max(1)
    print('N, chance, unique',len(v),(v==best[:,None]).mean(),((v==best[:,None]).sum(1)==1).sum())
    regret={}
    for j,mode in enumerate(arms):
        a=r[:,5+j].astype(int)
        gap=best-v[np.arange(len(v)),a]
        regret[mode]=gap/(best-v.mean(1))
        print(mode,'hit, lost, changed, better, worse',np.round([(gap==0).mean(),regret[mode].mean(),(a!=r[:,5]).sum(),(regret[mode]<regret['base']).sum(),(regret[mode]>regret['base']).sum()],5))
    lives={}
    for p in sorted(dst.glob('*.json')):
        if p.stem=='diagnostic':continue
        y=np.array(json.loads(p.read_text()))
        lives[p.stem]=y[:,0]
        print(p.stem,int(y[:,0].sum()),y.mean(0).round(4))
    for name,ref in [('body','base'),('memory','base'),('guide','base'),('body','bodywrong'),('memory','memorywrong'),('guide','guidewrong'),('memory','body'),('guide','memory')]:
        print(name,ref,'regret reduction',ci(regret[ref]-regret[name]))
        if name in lives and ref in lives:
            d=lives[name]-lives[ref]
            print('survival',ci(d),int((d>0).sum()),int((d<0).sum()))
if __name__=='__main__':
    if 'score' in sys.argv:choices()
    report()
