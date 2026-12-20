from due_order import *
for mode in ('fixed','manual'):
    i,t,v,r=events(load(mode)[0])
    ok=v[:,:4,0].all(1)&~r[:,:4].any(1)&(i>=1024)
    i,t,a,y=i[ok],t[ok],v[ok,:4,1].astype(int),r[ok,4:].any(1)
    seq=a@np.array([1,10,100,1000])
    key=np.sort(a[:,:3],axis=1)@np.array([1,10,100])+1000*a[:,3]
    counts=np.zeros((1024,4),int)
    for j,n in enumerate(i):
        prev=(i==n)&(t+32<=t[j])&(key==key[j])
        same=prev&(seq==seq[j]);other=prev&~same
        counts[n-1024]+=[same.any(),other.any(),same.any() and other.any(),
          same.any() and other.any() and y[prev].min()!=y[prev].max()]
    print(mode,len(i),counts.sum(0),(counts>0).sum(0))
