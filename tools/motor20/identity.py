"""Retrospective identifier. Run in the audit checkout, not an assertion of pre-registration."""
import hashlib,subprocess,json,os,sys
from pathlib import Path
import torch,mujoco,numpy
def git(*args):
    return subprocess.check_output(['git',*args]).decode().strip()
rev=git('rev-parse','11d85d8')
cfg={'commit':rev,'tree':git('rev-parse',rev+'^{tree}'),'entry':'tools/motor20/cohort.py',
     'mode':'learned','checkpoint':'avatar_none_rest12_u600.pt','AVATAR_REST_PITCH':'12',
     'AVATAR_SKIN':'0','AVATAR_MISS':'0','AVATAR_AGENCY':'0','AVATAR_AHEAD':'0',
     'settings':'Other parameters are the defaults in this commit. Empty added state per birth.'}
cfg['sha256']=hashlib.sha256((Path(os.environ['CORES'])/cfg['checkpoint']).read_bytes()).hexdigest()
assert cfg['sha256']=='9831cc81c1aaa4a6377966e86e4ca653c2e901975d01a1f078bc5564e98bc199'
id_=hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()).hexdigest()
print(id_)
out=Path(__file__).resolve().parents[2]/'docs/motor20'
dev={}
for f in sorted(out.glob('*_dev.json')):
    x=numpy.array(json.loads(git('show',rev+':docs/motor20/'+f.name)))
    dev[f.stem]=int(x[:,6].sum())
print(dev)
(out/'frozen.json').write_text(json.dumps(dict(candidate_sha256=id_,identity=cfg,
    audit_versions=[sys.version.split()[0],torch.__version__,mujoco.__version__,numpy.__version__],
    dev_survivors_of_512=dev),indent=2))
