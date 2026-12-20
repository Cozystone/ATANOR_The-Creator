from joint4_mix import mix
from joint4_check import *
from joint4_stats import stats
import subprocess
def freeze_mix():
    def row(tag,arm):return json.loads((dst/f'joint4_mix_{tag}_{arm}.json').read_text())
    opts=[]
    for tag in ['0_900','0_1600','1_900','1_1600']:
        a,b,c=[row(tag,x) for x in ['off','loop','on']]
        if a[0]>=.4 and c[0]>max(a[0],b[0]):opts.append((c[2],c[0],tag))
    tag=max(opts)[2] if opts else '1_1600'
    shutil.copyfile(mix/f'joint4_{tag}.pt',dst/'joint4_final.pt')
    cfg=dict(screen_passed=bool(opts),tag=tag,pitch=12,arms=['off','loop','on'],code=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    for name in ['joint4_final.pt','resume601_origin.pt']:
        cfg[name]=hashlib.sha256((dst/name).read_bytes()).hexdigest()
    cfg['id']=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    print(cfg);(dst/'joint4_final.json').write_text(json.dumps(cfg,indent=2))
def evaluate(arm):
    net=birth()
    m=model(net,dst/'joint4_final.pt')
    for seed in range(9990700,9990704):
        if arm in ('manual','gen1','base'):
            import omit_diag as o
            o.dst=cache
            o.diagnostic(net,seed,arm)
            with np.load(cache/f'omit_{seed}_{arm}.npz') as z:l,y=z['log'],z['y'][:,0]
        else:l,y=run(net,m,arm,seed)
        np.savez_compressed(cache/f'joint4_mix{arm}_{seed}.npz',log=l,y=y)
        print(arm,seed,y.mean(),events(l)[3].any(1).mean(),flush=True)
if __name__=='__main__':
    for arm in sys.argv[1:]:
        if arm=='freeze':freeze_mix()
        elif arm=='stats':stats(['mixbase','mixmanual','mixgen1','mixoff','mixloop','mixon'],9990700)
        else:evaluate(arm)

