"""Diagnostic replay only. Never feed copied action outcomes to the acting policy."""
from core_ladder import *
def main():
    verify();net=next(models())[2];orig=dict(net.named_parameters())
    D=data(net,True)
    P=train(net,D)
    out={}
    with torch.no_grad():
        ref=Batch([orig]*N)
        for kind in ['full','cell','no_cell','tenth']:
            Q=[]
            for row in P:
                q={}
                for k,v in row.items():
                    keep=(kind=='cell' and k.startswith('cell')) or (kind=='no_cell' and not k.startswith('cell'))
                    q[k]=v if keep or kind=='full' else torch.lerp(orig[k],v,.1) if kind=='tenth' else orig[k]
                Q.append(q)
            b=Batch(Q)
            h=torch.zeros(N,128,device=M.DEV);h0=h.clone()
            a=torch.eye(9,device=h.device).expand(N,-1,-1)
            logs=[]
            for x in D['X'].to(h.device):
                h=b.cell(x,h);h0=ref.cell(x,h0)
                p,f=b.pred(h,a);p0,f0=ref.pred(h0,a)
                z=p[:,:,480]+f;z0=p0[:,:,480]+f0
                diff=z-z0
                logs.append(torch.stack([(h-h0).square().mean(1).sqrt(),diff.std(1),(z.argmax(1)!=z0.argmax(1)).float()],1))
            out[kind]=torch.stack(logs).mean(0).cpu().numpy()
            print(kind,out[kind].mean(0),flush=True)
            if kind=='no_cell':
                out['survival']=test(Q)
                print('no_cell',out['survival'].sum(0),flush=True)
    np.savez(dst/'core_mechanism.npz',**out)
if __name__=='__main__':main()
