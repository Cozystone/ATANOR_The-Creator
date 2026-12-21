from pair34_stats import *
def matches():
    table('pair|step|first %|2 or 3 %|within 3 %|wait|2 or 3 gap pp paired 95%')
    w=np.random.default_rng(34801).multinomial(512,np.full(512,1/512),size=4096)/512
    for ks in [[10]*5,[60,50,60,70,10]]:
        vals=[]
        for i,k in enumerate(ks):
            x=np.stack([np.load(root/f'pair34_match{t}{i}_{k}.npz')['own'][:,:4] for t in 'BC'])
            vals.append(x)
            g=x[0,:,1]-x[1,:,1]
            l,h=np.quantile(100*(w@g),[.025,.975])
            row(f'B{i}/C{i}',k,*[f'{a*f:.2f}/{b*f:.2f}' for a,b,f in zip(*x.mean(1),[100]*3+[1])],f'{100*g.mean():+.2f} [{l:+.2f},{h:+.2f}]')
        row('mean','-',*[f'{a*f:.2f}/{b*f:.2f}' for a,b,f in zip(*np.mean(vals,axis=(0,2)),[100]*3+[1])],'-')
    table('line|first|2 or 3|reset 2 or 3|reach before|reach reset|contact before|contact reset|2 or 3 reset vs retained on shared contact opportunities')
    for t in tags:
        d=probe(t);a,b=d['own'],d['reset']
        common=(a[:,6]*b[:,6])>0
        row(t,*map(fmt,[a[:,0],a[:,1],b[:,1],a[:,5],b[:,5],a[:,6],b[:,6]]),fmt(b[common,1])+'/'+fmt(a[common,1]))
    for m in 'ABC':
        x=np.stack([probe(m+str(j))['own'] for j in range(5)])
        print(m,'endpoints mean',np.round(x.mean((0,1))[:4],5))
if __name__=='__main__':matches()
