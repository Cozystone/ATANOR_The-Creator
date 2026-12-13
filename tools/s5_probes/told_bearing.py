"""The other side of rung6_bearing.py (12-13, a read): in a TOLD life (Carry: the screen names the kind), does its state hold
which way the told thing lies, and does it turn toward it? Its own acts all life; every beat from the room's first beat to its
first touch. Same five rays, same reads (fitted on half of the lives, read on the other half).
If the way to the TOLD thing is in the state and the way to what FED it (rung6_bearing.py) is not, the gap of rung 6 is that
its state works out "where is the thing I am after" only for a thing named on the screen.
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/told_bearing.py core_x.pt [...]
"""
import sys, torch
import torch.nn as nn, torch.nn.functional as F
import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
from tools import og3_room as O

DEV = RC.DEV; n = 4096; K = O.K
OFF = torch.tensor([-.6, -.3, 0., .3, .6], device=DEV)

for core in sys.argv[1:]:
    net = RC.being(core)
    RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(41201); R = RC.make("carry", n, g); RC.place_free(R, g); RC.soften(R, .1)
    first = torch.full((n,), -1, dtype=torch.long, device=DEV); due0 = torch.zeros(n, dtype=torch.long, device=DEV)
    Hs, Xs, Ts, Ls, As = [], [], [], [], []; ar = torch.arange(n, device=DEV)

    def act(t, lg, x, h):
        mine = lg.argmax(1)
        if t < RC.SHOW: return mine
        dk = S5.due_of(R)
        if t == RC.SHOW: due0.copy_(dk)
        m = R.alive & (first < 0)
        if m.any():
            kc, dc = R.cast(R.head[:, None] + OFF[None], step=.02, far=6.0); kc = kc.long() - O.THING0
            def side(kk):
                hit = kc == kk[:, None]; dd = torch.where(hit, dc, torch.full_like(dc, 99.)); j = dd.argmin(1); return torch.where(hit.any(1), torch.where(j < 2, 1, torch.where(j == 2, 2, 3)), 0)
            w = torch.stack([side(dk), side((dk + 1) % K), side((dk + 2) % K)], 1)
            Hs.append(h[m].clone()); Xs.append(x[m].clone()); Ts.append(w[m]); Ls.append(ar[m]); As.append(mine[m])
        return mine

    def beat(b):
        hit = (b.kind >= 0) & (b.kind < K) & b.al & (b.t >= RC.SHOW)
        m6 = hit & (first < 0); first[m6] = b.kind[m6]

    RC.roll(net, R, act=act, beat=beat); nm = core[5:-3]
    H = torch.cat(Hs); X = torch.cat(Xs); T = torch.cat(Ts); Lf = torch.cat(Ls); A = torch.cat(As)
    tr = Lf < n // 2; te = ~tr

    def fit(Z, y, wide):
        mu, sd = Z[tr].mean(0), Z[tr].std(0).clamp(min=1e-3); Zn = (Z - mu) / sd
        torch.manual_seed(0)
        m = (nn.Sequential(nn.Linear(Z.shape[1], 64), nn.Tanh(), nn.Linear(64, 4)) if wide else nn.Linear(Z.shape[1], 4)).to(DEV)
        op = torch.optim.Adam(m.parameters(), 3e-3, weight_decay=1e-4)
        with torch.enable_grad():
            for _ in range(600):
                op.zero_grad(); F.cross_entropy(m(Zn[tr]), y[tr]).backward(); op.step()
        with torch.no_grad():
            return float((m(Zn[te]).argmax(1) == y[te]).float().mean())

    print(f"{nm} | told life | {len(H)} beats of {int(Lf.unique().numel())} lives before the first touch | first touch is the told kind {float((first == due0).float().mean()):.2f}, another {float(((first >= 0) & (first != due0)).float().mean()):.2f}, none {float((first < 0).float().mean()):.2f}", flush=True)
    for i, who in enumerate(("the TOLD kind", "another kind", "the third kind")):
        y = T[:, i]; sh = lambda m: " ".join(f"{float((A[m] == j).float().mean()):.2f}" for j in range(RC.ACTS)) + f" ({int(m.sum())})"
        print(f"{nm} | told life | its own acts (stay fwd left right do) when {who:14s} is seen to the LEFT {sh(y == 1)} | AHEAD {sh(y == 2)} | to the RIGHT {sh(y == 3)} | not seen {sh(y == 0)}", flush=True)
    for i, who in enumerate(("the TOLD kind", "another kind", "the third kind")):
        y = T[:, i]; floor = float(torch.bincount(y[te], minlength=4).max()) / int(te.sum())
        print(f"{nm} | told life | where {who:14s} is seen (not, left, ahead, right): floor {floor:.2f} | senses alone (64 tanh) {fit(X, y, True):.2f} | state, linear {fit(H, y, False):.2f} | state, 64 tanh {fit(H, y, True):.2f}", flush=True)
