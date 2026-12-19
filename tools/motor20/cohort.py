from pathlib import Path
import sys,json
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'tools/reverse20'))
import trial
from trial import run,models
import numpy as np
dst=root/'docs/motor20'
def main():
    net=next(models())[2]
    for spec in sys.argv[1:]:
        mode,group=spec.split('_')
        if mode not in ('base','route'):
            from motor import Learner
            import doubt
            doubt.Adaptive=Learner
        rows=[]
        for j in range(1 if group=='dev' else 4):
            rows.extend(run(net,mode,group=='flip',4611200 if group=='dev' else 4611300+j).tolist())
            a=np.array(rows)
            print(spec,j,a[:,6].mean(),(a[:,1]+a[:,7]).mean(),(a[:,2]+a[:,8]).mean(),(a[:,7]>0).mean(),flush=True)
        (dst/(spec+'.json')).write_text(json.dumps(rows,allow_nan=False))
if __name__=='__main__':main()
