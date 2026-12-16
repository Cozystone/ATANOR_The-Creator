"""What does its state hold, and for how long? (2026-12-16; the common root of the day's gaps: nothing lasting over beats)
Linear read-outs (half the lives fit, half scored, balanced accuracy) from its state h_t of things that happened k beats before:
  own act family at t-k (turn / forward / hand / gaze / stay: 5 classes),
  was it pushed at t-k (guide peer present; moved >= 3 cm without a forward/turn act) vs moved by itself,
  did it eat at t-k (felt > .5),
for k = 1, 2, 3, 5, 8, 12. Chance: .20 / .50 / .50.
Run from Astra's branch root with the body's env: CORES=<dir> PYTHONPATH=. python <this file> <saved .pt> [seed] [n]
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch, torch.nn.functional as F
import move_in as M, avatar_world as W
src = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 387000; n = int(sys.argv[3]) if len(sys.argv) > 3 else 256
net = M.load(); M.enter(net); net.load_state_dict(torch.load(src, map_location=M.DEV)); net.eval()
FAM = torch.tensor([0, 1, 2, 2, 3, 4, 4, 4, 4])            # stay, forward, turn, turn, hand, gaze x4


def lives(peer):
    w = W.World(n, seed=seed, peer=peer); H, A, AL, MV, FE, PD = [], [], [], [], [], []
    def beat(b):
        H.append(b.h.cpu()); A.append(b.a.cpu()); AL.append(b.al.cpu()); FE.append(b.felt.cpu()); XS.append(b.x.cpu())
    p0 = [w.pos.clone()]
    def act(t, lg, x, h):
        MV.append((w.pos - p0[0]).norm(dim=1).cpu()); p0[0] = w.pos.clone(); PD.append((w.ppos - w.pos).norm(dim=1).cpu()); return lg.argmax(1)
    M.roll(net, w, act=act, beat=beat)
    LIVES.append(torch.stack(PD)); return torch.stack(H), torch.stack(A), torch.stack(AL), torch.stack(MV), torch.stack(FE)


LIVES = []; XS = []


def probe(X, y, life, k_):
    tr = life % 2 == 0; te = ~tr
    if tr.sum() < 50 or te.sum() < 50: return None
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-4; Z = (X - mu) / sd
    Wt = torch.zeros(Z.shape[1], k_, requires_grad=True); b = torch.zeros(k_, requires_grad=True); o = torch.optim.Adam([Wt, b], .05)
    for _ in range(250):
        o.zero_grad(); l = F.cross_entropy(Z[tr] @ Wt + b, y[tr]) + 1e-3 * (Wt ** 2).sum(); l.backward(); o.step()
    with torch.no_grad():
        p = (Z[te] @ Wt + b).argmax(1); yy = y[te]
        return round(float(torch.stack([(p[yy == c] == c).float().mean() for c in range(k_) if (yy == c).any()]).mean()), 3)


out = dict(src=Path(src).name, own_act={}, pushed={}, ate={})
H, A, AL, MV, FE = lives("none"); T = A.shape[0]; lifeid = torch.arange(n)[None].expand(T, n)
for k in (1, 2, 3, 5, 8, 12):
    ok = AL[k:] & AL[:-k] & (torch.arange(k, T)[:, None] >= W.DARK + k)
    out["own_act"][k] = probe(H[k:][ok], FAM[A[:-k][ok]], lifeid[k:][ok], 5)
    ate = (FE[:-k] > .5); sel = ok & (ate | (torch.rand(ate.shape) < ate[ok].float().mean() * 1.0))   # balance eaten / not
    out["ate"][k] = probe(H[k:][sel], ate[sel].long(), lifeid[k:][sel], 2)
H, A, AL, MV, FE = lives("guide"); T = A.shape[0]
mov = torch.cat([MV[1:], torch.zeros(1, n)]); import os
near = torch.ones_like(A, dtype=torch.bool) if not os.environ.get("HOLD_NEAR") else (LIVES[-1] < float(os.environ["HOLD_NEAR"]))   # control: both with the peer near
selfmv = (A == 1) & near; pushed = ~((A == 1) | (A == 2) | (A == 3)) & (mov > .03) & near
for k in (1, 2, 3, 5, 8, 12):
    ok = AL[k:] & AL[:-k] & (torch.arange(k, T)[:, None] >= W.DARK + k); P, S = ok & pushed[:-k], ok & selfmv[:-k]
    m = min(int(P.sum()), int(S.sum()))
    if m < 40: out["pushed"][k] = None; continue
    ip = P.nonzero(); is_ = S.nonzero()[torch.randperm(int(S.sum()))[:m]]; ip = ip[:m]; idx = torch.cat([ip, is_])
    X = H[k:][idx[:, 0], idx[:, 1]]; y = torch.cat([torch.ones(m), torch.zeros(m)]).long(); life = idx[:, 1]
    out["pushed"][k] = probe(X, y, life, 2)
# touch-off control: only read beats where no skin zone and no living touch is on, and compare a read from its SENSES with one from its STATE
if W.SKIN:
    Xs = torch.stack(XS[-T:]); skin = Xs[..., M.BODY][..., 2:12]                     # 8 zones, head, living
    off = skin.max(-1).values < .02
    out["pushed_touch_off"] = {}
    for k in (2, 3, 5, 8):
        ok = AL[k:] & AL[:-k] & (torch.arange(k, T)[:, None] >= W.DARK + k) & off[k:]; P, S = ok & pushed[:-k], ok & selfmv[:-k]
        m = min(int(P.sum()), int(S.sum()))
        if m < 40: out["pushed_touch_off"][k] = None; continue
        ip = P.nonzero()[torch.randperm(int(P.sum()))[:m]]; is_ = S.nonzero()[torch.randperm(int(S.sum()))[:m]]; idx = torch.cat([ip, is_])
        y = torch.cat([torch.ones(m), torch.zeros(m)]).long(); life = idx[:, 1]
        out["pushed_touch_off"][k] = dict(n=m, state=probe(H[k:][idx[:, 0], idx[:, 1]], y, life, 2), senses=probe(Xs[k:][idx[:, 0], idx[:, 1]], y, life, 2))
print(json.dumps(out), flush=True)
