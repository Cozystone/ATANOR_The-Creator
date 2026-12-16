"""Is the act's effect on the next picture learnable from its senses at all? (oracle check owed before stage 1's bar; 2026-12-16)
Lives with uniformly random acts. Next pooled picture predicted three ways, miss in the being's variance units on held-out lives:
 copy (nothing changes); the being's own foretelling with the act it took; a per-act linear map picture -> next picture (ridge,
 closed form; 9 maps) - the simplest predictor that can use the act. Also the same linear map ignoring the act (one map).
Run from Astra's branch root with the body's env: CORES=<dir> PYTHONPATH=. python <this file> <saved .pt> [seed] [n]"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch, torch.nn.functional as F
import move_in as M, avatar_world as W
src = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 396000; n = int(sys.argv[3]) if len(sys.argv) > 3 else 96
net = M.load(); M.enter(net); M.add_ahead(net); net.load_state_dict(torch.load(src, map_location=M.DEV), strict=False); net.eval(); NPIC = M.R.NPIC; v = net.var()[:NPIC]
g = torch.Generator(device=M.DEV).manual_seed(seed); w = W.World(n, seed=seed, store0=1.0); X, A, Hs, AL = [], [], [], []
import os
HOLD = int(os.environ.get("HOLD", "1")); cur = [None]                           # spontaneous acts held for HOLD beats (movements last)
def rnd(t, lg, x, h):
    if t % HOLD == 0 or cur[0] is None: cur[0] = torch.randint(0, M.A9, (n,), generator=g, device=M.DEV)
    return cur[0]
M.roll(net, w, act=rnd, beat=lambda b: (X.append(b.x), A.append(b.a), Hs.append(b.h), AL.append(b.al)))
X, A, Hs, AL = [torch.stack(z) for z in (X, A, Hs, AL)]; T = A.shape[0]
ok = AL[:-1] & AL[1:] & (torch.arange(T - 1, device=M.DEV)[:, None] >= W.DARK + 2)
P0, P1, Aa = X[:-1, :, :NPIC][ok], X[1:, :, :NPIC][ok], A[:-1][ok]
with torch.no_grad():
    own = net.fore(torch.cat([Hs[:-1], F.one_hot(A[:-1], M.A9).float()], -1), X[:-1])[..., :NPIC][ok]
life = torch.arange(n, device=M.DEV)[None].expand(T - 1, n)[ok]; tr, te = life % 2 == 0, life % 2 == 1
ms = lambda p, y: float((((p - y) ** 2) / v).mean())
def ridge(Xa, Ya, lam=1.0):
    Xb = torch.cat([Xa, torch.ones(len(Xa), 1, device=M.DEV)], 1); return torch.linalg.solve(Xb.T @ Xb + lam * torch.eye(Xb.shape[1], device=M.DEV), Xb.T @ Ya)
def app(Wm, Xa): return torch.cat([Xa, torch.ones(len(Xa), 1, device=M.DEV)], 1) @ Wm
one = ridge(P0[tr], P1[tr]); pred_one = app(one, P0[te]); pred_act = torch.zeros_like(P1[te])
for k in range(M.A9):
    mk_tr, mk_te = tr & (Aa == k), (Aa[te] == k)
    if mk_tr.sum() > 600: pred_act[mk_te] = app(ridge(P0[mk_tr], P1[mk_tr]), P0[te][mk_te])
    else: pred_act[mk_te] = pred_one[mk_te]
extra = {}
for K in (5,):                                                                    # K beats ahead: copy vs per-act linear (act now) vs its own ahead head
    okK = AL[:-K] & AL[K:] & (torch.arange(T - K, device=M.DEV)[:, None] >= W.DARK + 2)
    Q0, QK, AK = X[:-K, :, :NPIC][okK], X[K:, :, :NPIC][okK], A[:-K][okK]; lf = torch.arange(n, device=M.DEV)[None].expand(T - K, n)[okK]; trK, teK = lf % 2 == 0, lf % 2 == 1
    oneK = ridge(Q0[trK], QK[trK]); pa = app(oneK, Q0[teK]).clone()
    for k in range(M.A9):
        a_tr, a_te = trK & (AK == k), (AK[teK] == k)
        if a_tr.sum() > 600: pa[a_te] = app(ridge(Q0[a_tr], QK[a_tr]), Q0[teK][a_te])
    extra[f"ahead{K}"] = dict(copy=round(ms(Q0[teK], QK[teK]), 4), linear_no_act=round(ms(app(oneK, Q0[teK]), QK[teK]), 4), linear_per_act=round(ms(pa, QK[teK]), 4))
    if hasattr(net, "pre5") and M.K5 == K:
        with torch.no_grad():
            HH = torch.cat([Hs[:-K], F.one_hot(A[:-K], M.A9).float()], -1); own5 = net.pre5(HH)[..., :NPIC]
            eye = torch.eye(M.A9, device=M.DEV); sp = torch.stack([net.pre5(torch.cat([Hs[:-K], eye[k].expand(T - K, n, -1)], -1))[..., :NPIC] for k in range(M.A9)])
            extra[f"ahead{K}"].update(being=round(ms(own5[okK][teK], QK[teK]), 4), being_spread_across_acts=round(float((((sp - sp.mean(0, keepdim=True)) ** 2) / v).mean(-1).mean(0)[okK].mean()), 4))
print(json.dumps(dict(src=Path(src).name, beats=int(ok.sum()), **extra, miss_copy=round(ms(P0[te], P1[te]), 4), miss_being=round(ms(own[te], P1[te]), 4),
                      miss_linear_no_act=round(ms(pred_one, P1[te]), 4), miss_linear_per_act=round(ms(pred_act, P1[te]), 4))), flush=True)
