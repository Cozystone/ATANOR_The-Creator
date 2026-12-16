"""Imagination read (2026-12-16; founder: "thinking of raising an arm vs raising it - can ATANOR?"). No rule, no learning: a read.
From a beat t of its own life, run its own foretelling forward k beats WITHOUT acting: the foretold senses are fed back into its cell
as if they had been sensed, with the acts it actually took next (so imagination and reality can be compared beat by beat).
Miss on the picture at k = 1..8 (variance-scaled, as its loss counts) against "nothing changes" (the last real picture held), and the
felt it imagines vs the felt that came.
Run from Astra's branch root with the body's env: CORES=<dir> PYTHONPATH=. python <this file> <saved .pt> [seed] [n]
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch, torch.nn.functional as F
import move_in as M, avatar_world as W
src = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 383000; n = int(sys.argv[3]) if len(sys.argv) > 3 else 128
K = 8; STARTS = list(range(W.DARK + 20, W.L - K - 1, 25))
net = M.load(); M.enter(net); net.load_state_dict(torch.load(src, map_location=M.DEV)); net.eval(); R = M.R; NPIC = R.NPIC
w = W.World(n, seed=seed); X, A, H, AL = [], [], [], []
M.roll(net, w, beat=lambda b: (X.append(b.x), A.append(b.a), H.append(b.h), AL.append(b.al)))
X, A, H, AL = torch.stack(X), torch.stack(A), torch.stack(H), torch.stack(AL)
v = net.var()[:NPIC]; imag = torch.zeros(K); copy = torch.zeros(K); cnt = torch.zeros(K); fe = []; meal_k = [[] for _ in range(K)]; none_k = [[] for _ in range(K)]
with torch.no_grad():
    for t0 in STARTS:
        h = H[t0]; x = X[t0]; ok = AL[t0:t0 + K + 1].all(0)
        if ok.sum() < 8: continue
        for k in range(K):
            a = A[t0 + k]; p = net.fore(torch.cat([h, F.one_hot(a, M.A9).float()], 1), x)          # foretold senses of beat t0+k+1
            real = X[t0 + k + 1]
            imag[k] += (((p[:, :NPIC] - real[:, :NPIC]) ** 2) / v).mean(1)[ok].mean().cpu()
            copy[k] += (((X[t0][:, :NPIC] - real[:, :NPIC]) ** 2) / v).mean(1)[ok].mean().cpu(); cnt[k] += 1
            if k == 0: fe.append(torch.stack([p[ok, R.FELT], real[ok, R.FELT]], 1).cpu())
            meal = ok & (real[:, R.FELT] > .5); calm = ok & (real[:, R.FELT].abs() < .1)     # a meal arrives at this imagined beat / nothing happens
            meal_k[k].append(p[meal, R.FELT].cpu()); none_k[k].append(p[calm, R.FELT].cpu())
            x = p; h = net.cell(x, h)                                                              # imagined, not sensed
fe = torch.cat(fe); ratio = (imag / cnt) / (copy / cnt)
mk = [torch.cat(z) for z in meal_k]; nk = [torch.cat(z) for z in none_k]
print(json.dumps(dict(imagined_felt_when_a_meal_came=[round(float(z.mean()), 3) if len(z) else None for z in mk], n_meals=[len(z) for z in mk],
                      imagined_felt_when_nothing_happened=[round(float(z.mean()), 3) for z in nk])), flush=True)
print(json.dumps(dict(src=Path(src).name, imagined_over_nothing_changes=[round(float(r), 3) for r in ratio],
                      horizon_better_than_copy=int((ratio < 1).sum()), felt_corr_k1=round(float(torch.corrcoef(fe.T)[0, 1]), 3))), flush=True)
