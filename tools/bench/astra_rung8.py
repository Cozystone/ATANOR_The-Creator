"""World only by default. Supply only home-qualified filenames after reviewing R6/R7."""
import os,sys,subprocess
from pathlib import Path

root=Path(__file__).resolve().parents[2]
env={k:v for k,v in os.environ.items() if not k.startswith(('S5_','R7_','CROSS_'))}
env.update(PYTHONPATH=str(root),ASTRA_COUNTS='1',S5_PRESSALL='1',S5_UNTOLD='1',
           S5_UNTOLD_DARK='1',S5_HARM='.1',S5_FIX4='1',PYTHONUTF8='1')
fork=sys.argv[1:2]==['--fork']
cores=sys.argv[2:] if fork else sys.argv[1:]
env.pop('ASTRA_FORK',None)
if fork:
    if not cores:
        raise SystemExit('Supply a core filename for the home-only fork')
    env['ASTRA_FORK']='1'
for name in cores:
    if Path(name).name!=name or not (root/'tools/results/s5'/name).is_file():
        raise SystemExit(f'Missing local source {name}')
if not cores:
    env['CUDA_VISIBLE_DEVICES']='-1'
for cond in (('home',) if fork else ('home','HELD_between','HELD_beyond')):
    for probe in (('rung6_own','rung7_all','rung7_cross','reunion','rung56') if cores and not fork else ('rung7_all',)):
        cmd=[sys.executable]
        if cores:
            cmd+=['-m','tools.s5_probes.in_cond']
        else:
            cmd+=['-c',"import torch,runpy;torch.set_num_threads(2);import tools.og3_room as O;O.DEV='cpu';runpy.run_module('tools.s5_probes.in_cond',run_name='__main__')"]
        print(cond,probe,flush=True)
        subprocess.run(cmd+[cond,f'tools/s5_probes/{probe}.py',*(cores or ['scripts'])],
                       check=True,cwd=root,env=env)
