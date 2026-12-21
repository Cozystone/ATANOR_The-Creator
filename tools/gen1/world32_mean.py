from rung31_stats import *
r,a,b,d=map(np.concatenate,zip(*(load(i) for i in range(3))))
i=np.arange(len(a))
gap=(d[i,a].astype(float)-d[i,b].astype(float)).cumsum(1)*(2*r[:,4:5]-1)
for j in (0,1):
    m=(r[:,1]!=r[:,2])==j
    for h in (32,48,64,96):
        g=gap[m,:h].mean(1)
        sel=abs(g)>1e-6
        print(['contact','turn'][j],h,sel.sum(),len(g),round(100*(g[sel]>0).mean(),3))
