"""Dry run by default. Read local training provenance, never overwrite a source.
Example: python tools/bench/astra_room.py 28422 control
Requires trusted local core, state and sidecar JSON under tools/results/s5.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'tools/results/s5'
SOURCES={28422:'t7mb',28423:'t7nd'}
FLAGS={'control':[], 'stage':['stage'], 'stage_mix':['stage','mix'],
       'full':['stage','mix','delay'], 'stage_delay':['stage','delay'],
       'mix':['mix'], 'mix_delay':['mix','delay'], 'delay':['delay']}


for name in ('control','stage','mix_delay','full'):
    FLAGS['blind_'+name]=FLAGS[name]+['blind-start']


def make_plan(seed,arm,label,meta):
    args=list(meta['argv'])
    origin=int(meta['update'])
    for key in ('--src','--tag','--updates','--seed','--log'):
        while key in args:
            i=args.index(key)
            del args[i:i+2]
    args=[v for v in args if v!='--resume']
    if '--phase' not in args or args[args.index('--phase')+1]!='b':
        raise ValueError('Expected a phase-b source')
    if '--untoldturn' not in args or float(args[args.index('--untoldturn')+1])!=.5:
        raise ValueError('Source lacks the registered --untoldturn .5 world')
    if '--sample' not in args or '--asis' not in args or float(args[args.index('--asis')+1])!=1.:
        raise ValueError('Expected source --sample --asis 1; compare actual source arguments before running')
    compatible=('--near' in args and '--levmix' in args and '--levmixonly' in args
                and args[args.index('--levmixonly')+1]=='Untold' and '--lev' in args
                and int(args[args.index('--lev')+1])>=5)
    if 'blind-start' in FLAGS[arm] and not compatible:
        raise ValueError('Blind starts require Untold-only mixed starts')
    if 'stage' in FLAGS[arm] and ('--vary' not in args or ('--near' in args and not compatible) or '--untoldnear' in args):
        raise ValueError('Stage needs original --vary without --untoldnear and compatible --near')
    if any(a.startswith('--astra-') or a=='--fast' for a in args):
        raise ValueError('Use plain source')
    for flag in FLAGS[arm]:
        args+=['--astra-stage-from',str(origin)] if flag=='stage' else ['--astra-'+flag]
    old=f'core_{SOURCES[seed]}_128_{seed}.pt'
    for delta in (500,508,1000,1008):
        tag=f'astra{label}{arm}{delta}'
        cmd=[sys.executable,'-m','tools.s5_room_core',*args,'--resume','--src',old,
             '--seed',str(seed),'--tag',tag,'--log','500','--updates',str(origin+delta)]
        old=f'core_{tag}_128_{seed}.pt'
        yield delta,old,cmd


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('seed',type=int,choices=SOURCES)
    p.add_argument('arm',choices=FLAGS)
    p.add_argument('--label',default='A')
    p.add_argument('--run',action='store_true')
    p.add_argument('--preflight',action='store_true',help='scripts and source reads only')
    opt=p.parse_args()
    if not opt.label.isalnum():
        p.error('label must be alphanumeric')
    base=OUT/f'core_{SOURCES[opt.seed]}_128_{opt.seed}.pt'
    for path in (base,base.with_suffix('.json'),base.with_name(base.name.replace('core_','state_',1))):
        if not path.is_file():
            p.error(f'missing local source {path}')
    meta=json.loads(base.with_suffix('.json').read_text(encoding='utf-8-sig'))
    plan=list(make_plan(opt.seed,opt.arm,opt.label,meta))
    env={k:v for k,v in os.environ.items() if not k.startswith(('S5_','CROSS_','R7_'))}
    env.update(PYTHONPATH=str(ROOT),ASTRA_COUNTS='1',S5_PRESSALL='1',S5_UNTOLD='1',S5_UNTOLD_DARK='1',
               S5_HARM='.1',S5_FIX4='1',PYTHONUTF8='1')
    if opt.preflight:
        if opt.run:
            p.error('Preflight does not launch growth')
        for probe in ('rung7_all','rung6_own','rung7_cross','rung56','reunion'):
            extra=['scripts'] if probe=='rung7_all' else []
            subprocess.run([sys.executable,'-m','tools.s5_probes.'+probe,*extra,base.name],
                           cwd=ROOT,env=env,check=True)
        return
    for delta,name,cmd in plan:
        stem=name[5:-3]
        if any(OUT.glob('*'+stem+'.*')):
            p.error(f'Existing output for {stem}; choose a fresh label')
        print(f'+{delta}',subprocess.list2cmdline(cmd),flush=True)
    if not opt.run:
        return
    import torch
    state=torch.load(base.with_name(base.name.replace('core_','state_',1)),map_location='cpu',weights_only=True)
    if state['update']!=meta['update']:
        p.error('Sidecar and source state disagree')
    for delta,name,cmd in plan:
        subprocess.run(cmd,cwd=ROOT,env=env,check=True)
        with (OUT/(name[:-3]+'.reads.txt')).open('x',encoding='utf8') as f:
            for probe in ('rung6_own','rung7_all','rung7_cross','rung56','reunion'):
                print(probe,file=f,flush=True)
                subprocess.run([sys.executable,'-m','tools.s5_probes.'+probe,name],
                               cwd=ROOT,env=env,stdout=f,check=True)


if __name__=='__main__':
    main()
