"""Why does choosing by imagination starve it? Calibration read (2026-12-16). Its usual lives (its own one-beat choice); at every lit
beat, for the act it actually took: (1) its usual worth (one-beat sum: foretold felt + far head), (2) its imagined worth (K beats of its
own foretelling, as imagine_choose.py), against (3) what really came: the faded sum of felt from that beat on (FADE, 30 beats).
Pearson r of each worth with what came, per act; and the mean worth per act against the mean of what came per act (which acts it
over- or under-values).
Run from Astra's branch root with the body's env: CORES=<dir> PYTHONPATH=. python <this file> <saved .pt> [K] [seed] [n]
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch, torch.nn.functional as F
import move_in as M, avatar_world as W
src = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else 2; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 385000; n = int(sys.argv[4]) if len(sys.argv) > 4 else 128
net = M.load(); M.enter(net); net.load_state_dict(torch.load(src, map_location=M.DEV)); net.eval(); R = M.R; A9 = M.A9; FADE = R.FADE
U, I, AA, FE, AL = [], [], [], [], []


def act(t, lg, x, h):
    a = lg.argmax(1); n_ = h.shape[0]
    with torch.no_grad():
        hh, xx, b = h, x, a; worth = torch.zeros(n_, device=M.DEV)
        for k in range(K):
            p = net.fore(torch.cat([hh, F.one_hot(b, A9).float()], 1), xx); worth += (FADE ** k) * p[:, R.FELT]
            xx = p; hh = net.cell(xx, hh); b = M.logits9(net, hh, xx).argmax(1)
        worth += (FADE ** K) * M.logits9(net, hh, xx).max(1).values
    U.append(lg.gather(1, a[:, None])[:, 0]); I.append(worth); AA.append(a)
    return a


w = W.World(n, seed=seed)
M.roll(net, w, act=act, beat=lambda b: (FE.append(b.felt), AL.append(b.al)))
U, I, AA, FE, AL = [torch.stack(z).cpu() for z in (U, I, AA, FE, AL)]
T = FE.shape[0]; came = torch.zeros_like(FE); run = torch.zeros(n)
for t in reversed(range(T)):
    run = FE[t] + FADE * run * AL[t].float(); came[t] = run
ok = AL & (torch.arange(T)[:, None] >= W.DARK) & (torch.arange(T)[:, None] < T - 30)
r = lambda a, b: round(float(torch.corrcoef(torch.stack([a, b]))[0, 1]), 3)
out = dict(src=Path(src).name, K=K, r_usual_vs_came=r(U[ok], came[ok]), r_imagined_vs_came=r(I[ok], came[ok]), per_act={})
for k in range(A9):
    m = ok & (AA == k)
    if m.sum() >= 30:
        out["per_act"][k] = dict(n=int(m.sum()), usual=round(float(U[m].mean()), 3), imagined=round(float(I[m].mean()), 3), came=round(float(came[m].mean()), 3))
print(json.dumps(out), flush=True)
