from rung24_match import *
@torch.no_grad()
def signals(net,h,q,s):
    g=(F.normalize(q)[:,None]@F.normalize(s.flatten(1)).view_as(s)).square().sum((1,2))
    w=net.far[0]
    z=F.linear(h,w.weight[:,:128],w.bias)[:,:,None]+w.weight[:,128:]
    f=((z.tanh()*net.far[2].weight[:,:,None]).sum(1)+net.far[2].bias).abs().amax(1)
    return g,f
def read(b):
    v=torch.load(cache/f'rung24base{b}.pt',map_location='cpu',weights_only=True)
    z=v.transpose(0,1).flatten(0,1)
    x=z[z[:,-6]>0].to(M.DEV)
    g,f=signals(parent('home12')[0],x[:,665:793],x[:,:16],x[:,16:80].view(-1,16,4))
    cut=int(v[:,:256,-6].sum())
    return g,f,x[:,-5],x[:,-1],cut
if __name__=='__main__':
    from sklearn.metrics import roc_auc_score,average_precision_score
    out=[]
    for b in (0,1):
        g,f,y,d,c=read(b)
        # Positive exponent learned from absolute body changes only, no object labels.
        rate=nn.Parameter(g.new_zeros(()));amp=nn.Parameter(g.new_zeros(()))
        opt=torch.optim.Adam([rate,amp],lr=.05)
        for _ in range(300):
            loss=((amp.exp()*g[:c].clamp_min(1e-20).pow(1+rate.exp())-10*d[:c].abs())**2).mean()
            opt.zero_grad();loss.backward();opt.step()
        power=1+rate.exp().item()
        t=y[c:].cpu().numpy().astype(bool)
        print(b,len(t),t.mean(),power)
        for name,s in [('match',g),('sharp',g.double().pow(power)),('far',f),('product',g*f)]:
            a=s[c:].cpu().numpy()
            vals=[b,name,power,len(t),int(t.sum()),float(a[t].mean()),float(a[~t].mean()),float(roc_auc_score(t,a)),float(average_precision_score(t,a))]
            print(vals);out.append(vals)
    (dst/'rung25_sep.json').write_text(json.dumps(out,indent=2))
