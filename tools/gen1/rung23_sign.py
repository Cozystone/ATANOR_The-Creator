from rung23_repeat import *
@torch.no_grad()
def audit(seed):
    rows=[]
    for rnd in (1,3):
        for j in range(4):
            w=Triple(512,23100000+10000*rnd+100*seed+j)
            cuts=torch.stack([w.mask]+[m[2] for m in w.more],1)
            assert w.t==0
            w.pool.shutdown()
            z,u=torch.load(directory(rnd,seed)/f'{j}.pt',map_location='cpu',weights_only=True)
            for ix,(v,t,c) in enumerate(zip(z.split(32),u.split(32),cuts.split(32))):
                k=F.normalize(v[:,:,128:144].to(M.DEV).float(),dim=2)
                t=t.to(M.DEV)
                outcome=(t[:,:,1].abs()>.15)&(t[:,:,2]>0)
                repeated=((k@k.transpose(1,2)).tril(-2)>.98)&outcome[:,None,:]
                i,h=torch.where(outcome)
                prev=(repeated[i,h]*torch.arange(1,385,device=M.DEV)).amax(1)-1
                switches=((c[i]>prev[:,None])&(c[i]<=h[:,None])).sum(1)
                same=t[i,h,1].sign()==t[i,prev,1].sign()
                rows.append(torch.stack([i+32*ix+512*j+2048*(rnd==3),h,prev,switches,same,t[i,h,1]>0],1).cpu().numpy())
    a=np.concatenate(rows)
    np.savez_compressed(dst/f'rung23_sign{seed}.npz',rows=a)
    r=a[a[:,2]>=0]
    assert len(r)==[12068,12445][seed]
    for b in (r,r[r[:,3]==0],r[r[:,3]>0],r[r[:,3]==1],r[r[:,3]>=2]):
        print(seed,len(b),b[:,4].sum(),b[:,4].mean(),flush=True)
if __name__=='__main__':
    for seed in (0,1):audit(seed)
