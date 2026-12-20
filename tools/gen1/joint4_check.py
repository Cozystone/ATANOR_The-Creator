from joint4 import *
from assay import root,Path
from due_order import events
import shutil
def freeze():
    def order(path):
        a,b,c=np.array(json.loads(path.read_text()))
        S=lambda v:v[:2].mean()
        return S(c)-max(S(a),S(b))+.5*c[2]-2*max(0,(82/192+.5289171)/2-S(a)),c[3]
    files=list(dst.glob('joint4_score_*.json'))
    assert len(files)==6
    tag=max(files,key=order).stem[13:]
    print(tag)
    shutil.copyfile(cache/f'joint4_{tag}.pt',dst/'joint4_birth.pt')
    cfg=dict(tag=tag,pitch=12,arms=['off','loop','on'],code=__import__('subprocess').check_output(['git','rev-parse','HEAD'],text=True).strip())
    for name in ['joint4_birth.pt','resume601_origin.pt']:
        cfg[name]=hashlib.sha256((dst/name).read_bytes()).hexdigest()
    cfg['id']=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    print(cfg);(dst/'joint4_identity.json').write_text(json.dumps(cfg,indent=2))
def test(arm):
    net=birth()
    m=Synapses(net) if arm=='base' else model(net,dst/'joint4_birth.pt')
    for seed in range(9990200,9990204):
        l,y=run(net,m,'off' if arm=='base' else arm,seed)
        i,t,v,r=events(l)
        print(arm,seed,y.mean(),r.any(1).mean(),flush=True)
        np.savez_compressed(cache/f'joint4_{arm}_{seed}.npz',log=l,y=y)
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:
        for arg in sys.argv[1:]:test(arg)
