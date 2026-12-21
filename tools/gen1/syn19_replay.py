from syn19 import *
arm=sys.argv[1]
row=json.loads((dst/f'syn19_{arm}.json').read_text())[-1]
k=row['k']
d=torch.load(folder/f'{arm}_{k-10}.pt',map_location='cpu',weights_only=True)
net,opt,p,po=init()
net.load_state_dict(d['net']);opt.load_state_dict(d['opt']);net.opt_far.load_state_dict(d['far'])
p.load_state_dict(d['p']);po.load_state_dict(d['po'])
for i in range(k-9,k+1):
    net.train()
    grow(net,opt,live(net,p,Triple(128,150600+i)),p,po,arm)
net.eval()
w=W.World(128,seed=191010)
live(net,p,w)
assert int(w.alive.sum())==row['home']
assert torch.quantile(p.alpha.detach().abs().flatten(),torch.tensor([.5,.9,1.],device=M.DEV)).tolist()==row['alpha']
torch.save(dict(net=net.state_dict(),p=p.state_dict(),step=k),dst/'syn19_d.pt')
