from home12 import *
def stable():
    verify()
    net,opt,g=load(dst/'resume601_origin.pt')
    for k in range(1,51):
        w=W.World(128,seed=100603+k,peer='none')
        net.train()
        batch=M.live(net,w,g,sample=0.)
        w.pool.shutdown()
        M.grow_step(net,opt,batch)
        del batch
        if k%10==0:print(k,flush=True)
    save(folder/'stable.pt',650,net,opt,g)
def compare(which):
    net=load(folder/f'{which}.pt')[0].eval()
    rows=[]
    for j in range(2):
        n=512;w=Switch(n,10206100+j)
        h=[]
        M.roll(net,w,beat=lambda b:h.append(torch.stack([b.al,w.meals],1)))
        w.pool.shutdown()
        z=torch.stack(h,1).cpu().numpy();i=np.arange(n);t=w.cut
        before=z[i,t-1,1]
        rows.append(np.column_stack([z[i,t,0],z[i,t+95,1]>before,z[:,-1,1]>before,w.alive.cpu().numpy()]))
    a=np.concatenate(rows)
    print(which,a.sum(0),flush=True)
    np.savez_compressed(dst/f'home12_extra_{which}.npz',a=a)
if __name__=='__main__':
    import sys
    for arg in sys.argv[1:]:
        if arg=='fit':stable()
        else:compare(arg)
