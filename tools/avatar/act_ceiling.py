"""Ceiling before any bar (report 자기 고리 완성의 길, diagnostic 1): in twin worlds (same state, each of the 9 acts forced once at T0,
then its usual life), how much do the REAL pooled pictures differ across acts after 1, 5, 20 beats (variance units, as its loss counts),
against how much its foretelling differs across acts (1 beat)? And the real spread of the 20-beat felt sum across acts.
Run from Astra's branch root with the body's env: CORES=<dir> PYTHONPATH=. python <this file> <saved .pt> [seed] [n]"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import move_in as M, avatar_world as W
src = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 395000; ns = int(sys.argv[3]) if len(sys.argv) > 3 else 32
net = M.load(); M.enter(net); net.load_state_dict(torch.load(src, map_location=M.DEV)); net.eval(); NPIC = M.R.NPIC; v = net.var()[:NPIC]
res = {1: [], 5: [], 20: []}; fore_sp = []; ret_sp = []
for T0 in (60, 120, 180):
    pics = {k: [] for k in res}; rets = []; okm = None
    for a_ in range(M.A9):
        ww = W.World(ns, seed=seed + T0); rec = dict(x={}, fe=[])
        def act(t, lg, x, h, a_=a_, rec=rec, ww=ww):
            if t == T0:
                rec["ok"] = ww.alive.clone()
                if a_ == 0:
                    eye = torch.eye(M.A9, device=M.DEV)
                    P = torch.stack([net.fore(torch.cat([h, eye[k].expand(ns, -1)], 1), x)[:, :NPIC] for k in range(M.A9)])
                    rec["fore"] = ((P - P.mean(0, keepdim=True)) ** 2 / v).mean(-1).mean(0)
                return torch.full((ns,), a_, device=M.DEV)
            if t - T0 in res: rec["x"][t - T0] = x[:, :NPIC].clone()
            return lg.argmax(1)
        M.roll(net, ww, act=act, beat=lambda b, rec=rec: rec["fe"].append(b.felt.clone()))
        for k in res: pics[k].append(rec["x"][k])
        rets.append(sum(rec["fe"][T0 + j] for j in range(20)))
        if a_ == 0: okm = rec["ok"]; fore_sp.append(rec["fore"][okm].cpu())
    for k in res:
        Pk = torch.stack(pics[k]); res[k].append(((Pk - Pk.mean(0, keepdim=True)) ** 2 / v).mean(-1).mean(0)[okm].cpu())
    ret_sp.append(torch.stack(rets).std(0)[okm].cpu())
print(json.dumps(dict(src=Path(src).name, real_picture_spread_across_acts={k: round(float(torch.cat(z).mean()), 4) for k, z in res.items()},
                      foretold_picture_spread_1=round(float(torch.cat(fore_sp).mean()), 4), real_return20_std_across_acts=round(float(torch.cat(ret_sp).mean()), 3))), flush=True)
