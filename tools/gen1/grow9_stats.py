from assay import np,json,dst
def stats():
    rng=np.random.default_rng(5561)
    out={}
    for law in ['color','order']:
        d={tag:np.load(dst/f'grow9_{tag}_{law}.npz')['rows'].T for tag in
           ['young','parent','carry','memory','block','youngblock','static']}
        idx=rng.integers(512,size=(4000,512))
        def ci(x):
            return [x.mean().item(),*np.percentile(x[idx].mean(1),[2.5,97.5]).tolist()]
        def reach(a,i):
            return a[3][i].sum(-1)/a[4][i].sum(-1)
        y,p,c,m,b,z,s=d.values()
        r=dict(faster=ci(y[1]-c[1]),extra=ci((b[1]-c[1])-(z[1]-y[1])),
               survival=ci(y[2]-p[2]),over_static=ci(s[1]-c[1]),
               young_gain=ci(z[1]-y[1]),carry_gain=ci(b[1]-c[1]))
        if law=='color':
            r['reach']=[reach(y,np.arange(512))-reach(p,np.arange(512)),*np.percentile(reach(y,idx)-reach(p,idx),[2.5,97.5])]
            r['reach_rates']={k:reach(a,np.arange(512)) for k,a in d.items()}
        print(law,r)
        r['means']={k:a.mean(1).tolist() for k,a in d.items()}
        if (dst/f'grow9_seq_{law}_0.npz').exists():
            a,u=[np.load(dst/f'grow9_seq_{law}_{k}.npz')['rows'] for k in (0,1)]
            idx=rng.integers(128,size=(4000,128))
            late=a[-3:].mean(0)
            r['seq']=dict(faster=ci(a[:3,1].mean(0)-late[1]),memory=ci(late[3]-late[2]),
                          stable=ci(u[-3:,1].mean(0)-late[1]),early=a[:3,1].mean().item(),late=late[1].mean().item(),
                          by_switch=a.mean(2).tolist())
            print(law,str(r['seq'])[:360])
        out[law]=r
    (dst/'grow9_stats.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':stats()
