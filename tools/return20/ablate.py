"""Exploratory inference-only ablations, same initial lives. No learning."""
from restore import *
@torch.no_grad()
def main():
    net=next(models())[2]
    print(float(net.phb),float(net.fo),flush=True)
    assert net.phb>0 and net.fo==0
    result={}
    for mode in ('full','near','far','no_history'):
        rows=[]
        for seed in range(620100,620104):
            w=World(64,seed)
            n=torch.zeros_like(w.store)
            diff=torch.zeros(3,64,device=M.DEV)
            def act(t,lg,x,h):
                n.add_(w.alive)
                z=torch.cat([h[:,None].expand(-1,9,-1),torch.eye(9,device=M.DEV).expand(64,-1,-1)],2)
                near=net.fore(z,x[:,None].expand(-1,9,-1))[...,M.R.FELT]
                far=net.far(z)[...,0]
                torch.testing.assert_close(lg,near+far)
                actions=torch.stack([lg.argmax(1),near.argmax(1),far.argmax(1),M.logits9(net,net.cell(x,torch.zeros_like(h)),x).argmax(1)])
                diff.add_((actions[1:]!=actions[0])*w.alive)
                return actions[('full','near','far','no_history').index(mode)]
            M.roll(net,w,act=act)
            w.pool.shutdown()
            rows.extend(torch.stack((w.alive.float(),n,w.meals,w.harms,*(diff/n)),1).cpu().tolist())
        result[mode]=rows
        print(mode,np.mean(rows,0),flush=True)
    record('ablate.json',result)
if __name__=='__main__': main()
