from rung23_stats import *
def estimate(z):
    a=z.mean(0)
    rng=np.random.default_rng(24056)
    b=np.concatenate([a[rng.integers(len(a),size=(64,len(a)))].mean(1) for _ in range(64)])
    return [float(a.mean()),*np.quantile(b,[.025,.975]).tolist()]
out={}
for s in ('24011','24012'):
    a=read('capacity_'+s+'_test')
    out[s]=dict(score=estimate(a[:,:,6]),gain=estimate(a[:,:,6]-a[:,:,7]))
for s in ('4','5'):
    for law in ('color','mirror'):
        a=read('b'+s+'_'+law)[:,:,:,1]
        out[s+law]=dict(score=estimate(a[:,:,1]),gain=estimate(a[:,:,1]-a[:,:,2]),null=estimate(a[:,:,1]-a[:,:,4]))
    for k in ('home','homeerase','learn'):
        out[s+k]=report('1',read('3_'+s+'on'),read('3_'+k))
print(out)
def convert(x):
    if isinstance(x,dict):return {k:convert(v) for k,v in x.items()}
    if isinstance(x,np.ndarray):return convert(x.tolist())
    if isinstance(x,list):return [convert(i) for i in x]
    return x if np.isfinite(x) else None
(dst/'rung23_capacity_results.json').write_text(json.dumps(convert(out),indent=2,allow_nan=False))
