from pair10_joint import *
def fit():
    torch.manual_seed(10421)
    net,g=make()
    net.requires_grad_(False);g.requires_grad_(False)
    m=model(net,dst/'vital5_long.pt').requires_grad_(True)
    opt=torch.optim.Adam([dict(params=[m.origin],lr=.00008),dict(params=[m.slope],lr=.003),dict(params=[m.rates],lr=.004)])
    data=[];adv=[]
    for k in range(4):
        logs=torch.tensor(np.load(dst/f'pair10_train_color_{k}.npz')['log'],device=M.DEV)
        q=logs[:,:,:,:,0].mean(-1)
        diff=q[:,0]-q[:,1]
        for j in range(3):
            d=diff[j]-diff[0].clamp_min(0)
            weight=(d+.25*(q[j,0]-q[j,0].mean())).clamp(-.25,.25)*4
            for arm,tag in enumerate(['carry','block']):
                x=torch.load(work/f'joint{k}_{j}_{tag}.pt',weights_only=True,map_location=M.DEV)
                alive=logs[j,arm,:,:,2]>0
                data.append(x[alive])
                adv.append((weight[:,None].expand_as(alive)[alive] if j and not arm else torch.zeros_like(x[:,:,0][alive])))
    data=torch.cat(data);adv=torch.cat(adv)
    for step in range(300):
        i=torch.randint(len(data),(1024,),device=M.DEV)
        u=data[i].float()
        h,near,d,v,age,tr=u.split([128,9,6,2,2,576],1)
        z=F.linear(h,net.far[0].weight[:,:128],net.far[0].bias)[:,:,None]+tr.reshape(-1,64,9)
        def logits(s):
            d0=s.write(d[:,:3],v[:,0],age[:,0])
            d1=s.write(d[:,3:],v[:,1],age[:,1])
            return (near+((z+s.origin+d0+d1).tanh()*net.far[2].weight[:,:,None]).sum(1))/.06
        old=logits(g).detach()
        new=logits(m)
        delta=new.log_softmax(1)-old.log_softmax(1)
        ratio=delta.gather(1,old.argmax(1,keepdim=True)).flatten().clamp(-5,5).exp()
        a=adv[i]
        loss=-torch.minimum(a*ratio,a*ratio.clamp(.85,1.15)).mean()-.3*(old.softmax(1)*delta).sum(1).mean()
        opt.zero_grad();loss.backward();opt.step()
    for name,p in m.named_parameters():
        print(name,(p-g.state_dict()[name]).norm().item())
    torch.save(m.state_dict(),dst/'pair10.pt')
    lock={f:hashlib.sha256((dst/f).read_bytes()).hexdigest() for f in ['pair10.pt','vital5_long.pt','resume601_origin.pt']}
    lock['code']=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    lock['id']=hashlib.sha256(json.dumps(lock,sort_keys=True).encode()).hexdigest()
    print(lock);(dst/'pair10_lock.json').write_text(json.dumps(lock,indent=2))
if __name__=='__main__':fit()
