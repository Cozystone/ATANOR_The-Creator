from cross37_stats import *
def age_ci():
    # Same world weights across checkpoints, ages, and lineages. No new training.
    weights=np.random.default_rng(3701).multinomial(512,np.full(512,1/512),size=4096)/512
    weights=np.vstack([np.full(512,1/512),weights])
    def values(t):
        a=np.load(root/f'cross37_age{t}.npy')
        v=weights@a
        u,p,p2,y,se,ae,d,m,s,w,e=(v/v[:,:,:1]).transpose(2,0,1)
        return np.stack([se**.5,ae,d,p-y,w,e**.5],2)
    h=values('home')
    # Aggregate numerators and live-beat counts before estimating ratios.
    a=np.mean([np.load(root/f'cross37_age0{i}.npy') for i in range(5)],0)
    v=weights@a
    u,p,p2,y,se,ae,d,m,s,w,e=(v/v[:,:,:1]).transpose(2,0,1)
    z=np.stack([se**.5,ae,d,p-y,w,e**.5],2)
    table('contrast|RMSE|MAE|travel|bias|forward share|truncated RMSE')
    for name,c in [('late 0 - home',z[2]-h[2]),('0 late - middle',z[2]-z[1]),('home late - middle',h[2]-h[1]),('difference in changes',z[2]-z[1]-h[2]+h[1])]:
        lo,hi=np.percentile(c[1:],[2.5,97.5],axis=0)
        row(name,*[f'{v:.4f} [{l:.4f},{r:.4f}]' for v,l,r in zip(c[0],lo,hi)])
if __name__=='__main__':age_ci()
