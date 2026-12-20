from assay import dst,np,json

def read(block):
    return np.concatenate([np.load(dst/f'age8_{k}_{block}.npz')['rows'] for k in range(2)],axis=1)
on,stop=read(0),read(1)
rng=np.random.default_rng(904)
idx=rng.integers(1024,size=(4000,1024))
def estimate(x):
    return [x.mean().item(),*np.percentile(x[idx].mean(1),[2.5,97.5]).tolist()]
def report(a):
    f,s,ok,live,count=a.T
    eligible=f<288
    return dict(first=f.mean().item(),second=s.mean().item(),two192=(s<192).mean().item(),
                eligible=int(eligible.sum()),repeat96=((s-f<=96)&(ok>0))[eligible].mean().item(),
                survival=live.mean().item())
gain=stop[:,:,1]-on[:,:,1]
result={age:dict(on=report(on[j]),blocked=report(stop[j]),saved=estimate(gain[j]),
                faster=estimate(on[0,:,1]-on[j,:,1]),additional=estimate(gain[j]-gain[0]))
        for j,age in enumerate([0,96,384])}
print(result)
(dst/'age8_summary.json').write_text(json.dumps(result,indent=2))
