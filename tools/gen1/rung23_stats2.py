from rung23_stats import *
out={}
for s in ('2','3'):
    for law in ('color','mirror'):
        for t in ('b','delayed'):
            a=read(t+s+'_'+law)[:,:,:,-1].mean(0)
            for j in (0,2,-1):
                out[t+s+law+str(j)]=report('B',a[:,1:2] if t=='b' else a[:,:1],a[:,j:j+1] if j>=0 else np.full((2048,1),.5))
            if t=='delayed':
                out[t+s+law+'empty']=report('B',a[:,:1],a[:,1:2])
                del out[t+s+law+'0']
    for k in ('home',s+'empty'):
        v=report('1',read('2_'+s+'on'),read('2_'+k))
        out[s+'on_'+k]=v
        print(s,k,v)
(dst/'rung23_results2.json').write_text(json.dumps(out,default=lambda x:x.tolist(),indent=2,allow_nan=False))
