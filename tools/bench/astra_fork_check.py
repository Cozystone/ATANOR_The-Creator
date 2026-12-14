"""Small CPU fixture for actor forks. A scripted actor substitutes for the unavailable checkpoints."""
import os,sys,runpy,contextlib,io
os.environ.update(CUDA_VISIBLE_DEVICES='-1',S5_PRESSALL='1',S5_UNTOLD='1',
                  S5_UNTOLD_DARK='1',S5_HARM='.1',S5_FIX4='1',ASTRA_COUNTS='1')
import torch
import tools.og3_room as O
O.DEV='cpu'
from tools import s5_room_core as RC,s5_ceilings as S5
torch.set_num_threads(2)
sys.argv=sys.argv[:1]
run=runpy.run_module('tools.s5_probes.rung7_all')['run']
run.__globals__['n']=256
roll=RC.roll
def fixture(net,R,act,beat):
    st=dict(g=torch.Generator().manual_seed(444))
    old=S5.due_of(R)
    def fake(t,lg,x,h):
        action=S5.seek(R,old,st)
        return act(t,torch.nn.functional.one_hot(action,5).float(),x,h)
    return roll(None,R,act=fake,beat=beat)
RC.roll=fixture
for name in ('self_fork','alt_fork','new_fork'):
    stream=io.StringIO()
    with contextlib.redirect_stdout(stream):
        run(name,object(),name)
    line=next(x for x in stream.getvalue().splitlines() if 'changed assigned' in x)
    print(line)
    assigned,reached,fed=map(int,line.split()[-3:])
    assert reached>0 and (fed==0 if name=='self_fork' else fed>0)
