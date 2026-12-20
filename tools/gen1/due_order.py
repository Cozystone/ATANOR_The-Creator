from omit_read import load,root,ci,np
def events(l):
    seen=(l[:,:,6]>=16)&(l[:,:,0]>0);seen[:,:32]=False
    age=np.full(len(l),9);op=np.zeros_like(seen)
    for t in range(353):
        op[:,t]=seen[:,t]&(age>=8)&(l[:,t,4]!=0)
        age=np.where(l[:,t,5]==0,9,np.where(seen[:,t],0,age+1))
    i,t=np.where(op)
    win=l[i[:,None],t[:,None]+np.arange(32)]
    reach=(win[:,:,0]>0)&(win[:,:,4]==0)
    return i,t,win,reach
def play(seed,actions):
    from assay import World,M,W,torch
    w=World(len(actions),seed)
    a=torch.as_tensor(actions,device=M.DEV,dtype=torch.long)
    idx=torch.arange(len(a),device=M.DEV)
    res=[]
    for t in range(384):
        w.picture()
        _,d,peer=w._rays(w.pos,w.yaw[:,None]);dist,obj=d[:,:,0].min(1)
        res.append(w.alive&(dist<=W.REACH)&(dist<peer[:,0])&(w.role[idx,obj]==0))
        w.step(a[:,t])
    w.pool.shutdown()
    return torch.stack(res,1).cpu().numpy()
def replay(mode):
    rows=[]
    for s in range(9960100,9960104):
        l=load(mode,s,1)[0]
        i,t,v,r=events(l)
        taken=set();acts=l[:,:,1].astype(int);chosen=[]
        for k,(n,start) in enumerate(zip(i,t)):
            if n in taken or not v[k,:4,0].all() or (v[k,:4,5]!=3).any():continue
            other=np.flatnonzero(v[k,:3,1]!=v[k,0,1])
            if not len(other):continue
            taken.add(n);chosen.append(k)
            j=start+other[0]
            acts[n,start],acts[n,j]=acts[n,j],acts[n,start]
        orig=play(s,l[:,:,1])
        assert np.array_equal(orig,(l[:,:,0]>0)&(l[:,:,4]==0))
        alt=play(s,acts)
        for k in chosen:
            n=i[k];start=t[k]
            assert np.array_equal(orig[n,:start+1],alt[n,:start+1])
            rows.append((s,n,start,r[k].any(),alt[n,start:start+32].any(),v[k,:,0].all()))
        print(mode,s,len(rows),flush=True)
    z=np.array(rows);np.savetxt(root/f'due_order_{mode}.csv',z,delimiter=',',fmt='%d',header='seed,index,start,original,swap,alive32')
    for a in (z,z[z[:,5]==1]):
        d=a[:,3]-a[:,4]
        print(mode,len(d),a[:,3:5].mean(0),ci(d),(d>0).sum(),(d<0).sum())
if __name__=='__main__':
    import sys
    from assay import verify
    verify();replay(sys.argv[1])
