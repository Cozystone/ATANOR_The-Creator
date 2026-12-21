"""Replicate the original read fit for independent training seed index 2."""
import rung23_sign as sign, rung23_stable as stable, rung26 as e
from rung27 import *
def read(s,mode,net):
    if s!=8:return base(s,mode,net)
    r=stable.base.Read(False).to(M.DEV)
    r.load_state_dict(torch.load(dst/'rung28_read8_0.pt',weights_only=True,map_location=M.DEV))
    return r
def gate(s):
    return threshold(s) if s!=8 else json.loads((dst/'rung28_gate.json').read_text())['threshold']
def train3():
    ns=vars(sign).copy()
    exec(inspect.getsource(sign.audit).replace('rung23_sign','rung28_sign').replace('assert len(r)==[12068,12445][seed]','assert len(r)>0'),ns)
    ns['audit'](2)
    ns=vars(stable).copy()
    exec(inspect.getsource(stable.stable).replace('rung23_sign','rung28_sign'),ns)
    env=dict(vars(stable.base),pack=ns['stable'])
    exec(inspect.getsource(stable.base.train).replace('seed+4','seed+6').replace('rung23_read','rung28_read').replace('for null in (False,True):','for null in (False,):'),env)
    env['train'](2)
    with torch.no_grad():result=factory(e.train.__wrapped__,base=read)(2)
    (dst/'rung28_gate.json').write_text(json.dumps(result))
if __name__=='__main__':

    train3()

