"""CUDA smoke, no trained weights. Run from repository root with PYTHONPATH=.
Base blob is from the founding commit. All generated files are temporary."""
import io
import os
import sys
import subprocess
import contextlib
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

os.environ.update(S5_PRESSALL="1", S5_UNTOLD="1", S5_UNTOLD_DARK="1", S5_HARM=".1", S5_FIX4="1")
from tools import s5_room_core as RC

base = subprocess.check_output(["git","show","c9ba9b5:tools/s5_room_core.py"]).decode()
current = Path("tools/s5_room_core.py").read_text(encoding="utf8")
assert torch.cuda.is_available()


def run(folder, code, tag, steps, *flags):
    RC.set_cond(RC.HOME)
    old = sys.argv
    namespace=dict(__name__="__main__",__file__=str(folder/"core.py"))
    filename = str(folder/"core.py")
    sys.argv=[filename,"--n","8","--read_n","8","--phase","b","--sample","--asis","1",
              "--boot","--lam","1","--farsteps","1","--vary","--jobs","untold","--untoldturn",".5",
              "--seed","28422","--tag",tag,"--log","1","--updates",str(steps),*flags]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(code,filename,"exec"),namespace)
    finally:
        if 'log' in namespace:
            namespace['log'].close()
        sys.argv=old
    path=folder/"results"/"s5"
    return [torch.load(path/f"{key}_{tag}_128_28422.pt",map_location='cpu',weights_only=True)
            for key in ("core","state")]


def equal(x,y):
    if isinstance(x,torch.Tensor):
        assert torch.equal(x,y)
    elif isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            equal(x[k],y[k])
    elif isinstance(x,(list,tuple)):
        assert len(x)==len(y)
        for a,b in zip(x,y):
            equal(a,b)
    else:
        assert x==y


assert [RC.astra_side(11,u) for u in [0,199,200,400,600,799,800,999]]==[5,5,6,7,8,8,11,11]
g0=torch.cuda.get_rng_state()
m=RC.astra_masks(256,28422,125)
assert torch.equal(g0,torch.cuda.get_rng_state()) and torch.equal(m,RC.astra_masks(256,28422,125))
assert not torch.equal(m,RC.astra_masks(256,28422,126))
r=SimpleNamespace(turn=torch.full((4,),10**6),astra_delay=torch.tensor([64,127,64,10**6]))
b=SimpleNamespace(al=torch.tensor([True,True,False,True]),kind=torch.tensor([0,1,1,0]),
                  r=torch.tensor([.1,0.,.1,.1]),t=20)
RC.astra_schedule(r,b)
assert r.turn.tolist()==[84,10**6,10**6,10**6]
b.t=27
b.r[1]=.1
RC.astra_schedule(r,b)
assert r.turn.tolist()==[84,154,10**6,10**6]
print("ok: distance, local sampling stream, clock starts once on live positive contact",flush=True)

with tempfile.TemporaryDirectory() as temp:
    folder=Path(temp)
    before=run(folder,base,"original",1)
    off=run(folder,current,"off",1)
    equal(before,off)
    print("ok: base vs switches off bit identical including optimizers, generators",flush=True)
    flags=['--astra-mix','--astra-stage-from','0','--astra-delay']
    on=run(folder,current,'on',2,*flags)
    partial=run(folder,current,'partial',1,*flags)
    assert any(not torch.equal(v,partial[0][k]) for k,v in off[0].items())
    resumed=run(folder,current,'restart',2,*flags,'--src','core_partial_128_28422.pt','--resume')
    equal(on,resumed)
    print("ok: enabled changes training; 2 steps vs 1+resume identical",flush=True)
