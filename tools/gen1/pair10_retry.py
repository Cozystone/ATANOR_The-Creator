"""Conditional descriptive retry rate and cohort-level guard against control erosion."""
from assay import dst,np,json
out={}
for law in ['color','order']:
    report={}
    data=[]
    for tag in ['new','base']:
        log=np.load(dst/f'pair10_{tag}_{law}_0.npz')['log']
        q=log[...,0].mean(-1)
        data.append(q)
        hit=log[...,3]>0
        food=log[...,4]>0
        first=hit&(hit.cumsum(-1)==1)
        need=(first&~food).any(-1)
        report[tag]=[[(int((food[s,i].any(-1)&need[s,i]).sum()),int(need[s,i].sum())) for i in [0,1]] for s in [slice(0,3),slice(-3,None)]]
    new,base=data
    def calc(sl):
        x=new[sl].mean((0,2));b=base[sl].mean((0,2))
        return float(x[0]-max(x[1],b[1])),float(b[0]-b[1])
    report['cohort_guard']=calc(slice(-3,None))[0]-max(calc(slice(0,3)))
    print(law,report)
    out[law]=report
(dst/'pair10_retry.json').write_text(json.dumps(out,indent=2))
