from rung25_near import *
@torch.no_grad()
def check(b):
    v=torch.load(cache/f'rung24base{b}.pt',weights_only=True,map_location='cpu')
    x=v.flatten(0,1)
    x=x[x[:,-6]>0]
    net,_=parent('home12');w=net.far[2].weight[:,:,None]
    out=[]
    for seed in (6,7):
        r=base(seed,'old',net)
        group=[]
        for a in x.split(4096):
            a=a.to(M.DEV);near=a[:,80:89];z=a[:,89:665].view(-1,64,9)
            g=near.std(1)>thresh(seed)
            d=r(a[:,:16],a[:,16:80].view(-1,16,4))
            orig=score(near,z,w).argmax(1)
            alt=score(near,z+d*g[:,None,None],w).argmax(1)
            assert (orig==a[:,-7]).all()
            group.append(torch.stack([a[:,-4]+a[:,-5],g,orig!=alt,a[:,-3],a[:,-1]>0,alt==4,orig==4],1).cpu().numpy())
        y=np.concatenate(group)
        for k in [0,1,2]:
            z=y[y[:,0]==k];e=z[z[:,3]>0]
            row=[b,seed,k,len(z),int(z[:,1].sum()),int(z[:,2].sum()),len(e),int(((e[:,4]==1)&(e[:,5]==0)).sum()),int(((e[:,4]==0)&(e[:,5]==0)).sum())]
            print(row,flush=True);out.append(row)
    return out
if __name__=='__main__':(dst/'rung25_first.json').write_text(json.dumps(check(0)+check(1)))
