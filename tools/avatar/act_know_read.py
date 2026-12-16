"""Does it know acts it does not take? (diagnostic from the imagination study, 2026-12-16; a read, no learning)
1 act-swap sensitivity: at lived states, how much its foretold next picture / felt differs between its 9 acts (spread across acts,
  variance-scaled) - and how concentrated its lived acts are (share of the top act per life).
2 counterfactual truth: from the SAME world state (the batch is copied: every life i has twins that take each of the first 5 acts once
  at beat T0 and then go on as usual), the real next-beat picture change and the real return over the next 20 beats per forced act,
  against what it foretold for that act: within-state rank correlation (Spearman over the 5 acts, per state, averaged).
3 harm vs meal: foretold felt on beats a meal / a harm really came, 1 beat ahead.
Run from Astra's branch root with the body's env: CORES=<dir> PYTHONPATH=. python <this file> <saved .pt> [seed] [n_states]
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch, torch.nn.functional as F
import move_in as M, avatar_world as W
src = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 394000; ns = int(sys.argv[3]) if len(sys.argv) > 3 else 48
net = M.load(); M.enter(net); net.load_state_dict(torch.load(src, map_location=M.DEV)); net.eval(); R = M.R; NPIC = R.NPIC; FADE = R.FADE
NA = 5; H20 = 20; out = dict(src=Path(src).name)

# 2: twins - the same seed gives the same world; life j of group a is forced to take act a at beat T0
rows = []
for T0 in (60, 110, 160):
    n = ns * NA; w = W.World(ns, seed=seed + T0)                     # reference lives to find the state
    worlds = [W.World(ns, seed=seed + T0) for _ in range(NA)]       # identical twins (same seed -> same boxes, body, colours)
    rec = [dict(lg=None, fe=[], al=[]) for _ in range(NA)]
    for a_, ww in enumerate(worlds):
        r = rec[a_]
        def act(t, lg, x, h, a_=a_, r=r):
            if t == T0:
                r["lg"] = lg.clone(); r["al0"] = ww.alive.clone(); return torch.full((ns,), a_, device=M.DEV)
            return lg.argmax(1)
        def beat(b, r=r):
            r["fe"].append(b.felt.clone()); r["al"].append(b.al.clone())
        M.roll(net, ww, act=act, beat=beat)
    ok = rec[0]["al0"]; fore = rec[0]["lg"][:, :NA]                                   # its own worth of each act at the shared state
    real = torch.stack([sum((FADE ** k) * rec[a_]["fe"][T0 + k] for k in range(H20)) for a_ in range(NA)], 1)   # what each act really brought
    for i in ok.nonzero()[:, 0].tolist():
        f, r_ = fore[i].cpu(), real[i].cpu()
        if float(r_.std()) < 1e-4: continue
        rk = lambda v: v.argsort().argsort().float()
        a, b = rk(f), rk(r_); rows.append(float(((a - a.mean()) * (b - b.mean())).sum() / ((a - a.mean()).pow(2).sum() * (b - b.mean()).pow(2).sum()).sqrt().clamp(min=1e-6)))

out["within_state_rank_corr_worth_vs_real"] = dict(mean=round(sum(rows) / max(len(rows), 1), 3), n_states=len(rows), share_positive=round(sum(r > 0 for r in rows) / max(len(rows), 1), 3))

# 1 and 3 on usual lives
w = W.World(128, seed=seed); X, A, Hs, AL, FE = [], [], [], [], []
M.roll(net, w, beat=lambda b: (X.append(b.x), A.append(b.a), Hs.append(b.h), AL.append(b.al), FE.append(b.felt)))
X, A, Hs, AL, FE = [torch.stack(z) for z in (X, A, Hs, AL, FE)]; T, n = A.shape
with torch.no_grad():
    eye = torch.eye(M.A9, device=M.DEV); v = net.var()
    P = torch.stack([net.fore(torch.cat([Hs, eye[k].expand(T, n, -1)], -1), X) for k in range(M.A9)])       # [9, T, n, NX]
    ok = AL & (torch.arange(T, device=M.DEV)[:, None] >= W.DARK)
    sp_pic = ((P[..., :NPIC] - P[..., :NPIC].mean(0, keepdim=True)) ** 2 / v[:NPIC]).mean(-1).mean(0)[ok].mean()
    own = net.fore(torch.cat([Hs, F.one_hot(A, M.A9).float()], -1), X)
    miss_pic = ((own[:-1, :, :NPIC] - X[1:, :, :NPIC]) ** 2 / v[:NPIC]).mean(-1)[ok[:-1] & AL[1:]].mean()
    sp_felt = P[..., R.FELT].std(0)[ok].mean()
    ff = own[:-1, :, R.FELT]; real = X[1:, :, R.FELT]; okk = ok[:-1] & AL[1:]
    meal, harm = okk & (real > .5), okk & (real < -.3)
top = torch.stack([(A[:, i][ok[:, i]] == k).float().mean() for i in range(n) for k in range(M.A9) if ok[:, i].any()]).view(-1, M.A9).max(1).values
out["act_swap"] = dict(picture_spread_across_acts=round(float(sp_pic), 4), own_picture_miss=round(float(miss_pic), 4), felt_spread_across_acts=round(float(sp_felt), 4), top_act_share_per_life=round(float(top.mean()), 3))
out["foretold_felt"] = dict(when_meal_came=round(float(ff[meal].mean()), 3), real_meal=round(float(real[meal].mean()), 3), n_meals=int(meal.sum()),
                            when_harm_came=round(float(ff[harm].mean()), 3) if harm.any() else None, real_harm=round(float(real[harm].mean()), 3) if harm.any() else None, n_harms=int(harm.sum()))
print(json.dumps(out), flush=True)
