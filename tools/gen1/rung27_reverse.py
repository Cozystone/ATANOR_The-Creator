"""Read-only falsification after primary tests. Never select or train on these arms."""
from rung27 import *
@torch.no_grad()
def audit():
    x,drain=torch.load(cache/'rung27_F_B.pt',map_location=M.DEV,weights_only=True)
    src=inspect.getsource(scenes24.scene_log).replace('data,drain,law)\n    q,','data,drain,law,reverse=True)\n    q,')
    assert 'reverse=True' in src
    env=dict(vars(scenes24));exec(src,env)
    out={}
    for law in ('color','mirror'):
        for s in (6,7):
            for w in (6,7):
                class Cross(agent(s,'F',0)):
                    def __init__(self,*args):
                        super().__init__(*args);self.bank.cut=cutoff(w)
                acc=[]
                for test in [scenes24.scene_log,env['scene_log']]:
                    q,S,a,y=test(Cross,x,drain,law)
                    acc.append(float(((a==4)==y.bool()).float().mean()))
                out[law+str(s)+str(w)]=acc
                print(law,s,w,acc,flush=True)
    (dst/'rung27_reverse.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':audit()
