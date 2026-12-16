import os, sys, json
from pathlib import Path
sys.path.insert(0, "D:/ATANOR-experiments/2026-09-19/developmental-research/tools/bench")
import push_mainline_read as P
t, R = P.t, P.R
os.environ.pop('S5_ECHO', None)
for src in sys.argv[1:]:
    net = R.being(Path(os.environ['CORES']) / 'core_t7nd_128_28423.pt')
    if src != "original": net.load_state_dict(t.load(src, map_location=R.DEV))
    net.eval(); rows = []
    for s in tuple(int(x) for x in os.environ.get("RB_SEEDS", "358000,358001").split(",")):
        r, key = P.push_world(s, 512); log = []; rl = []
        with t.no_grad():
            R.roll(net, r, beat=lambda e: (log.append((e.kind.clone(), e.al.clone())), rl.append(r.rnd_act.clone())), beats=R.L - R.SHOW)
        rows.append(P.read_rounds(t.stack([k for k, _ in log], 1).cpu(), t.stack([a for _, a in log], 1).cpu(), t.stack(rl, 1).cpu(), key.cpu(), r.la.cpu()))
    print(json.dumps(dict(src=Path(src).name, **{k: round(sum(r_[k] for r_ in rows) / 2, 4) for k in rows[0]})), flush=True)
