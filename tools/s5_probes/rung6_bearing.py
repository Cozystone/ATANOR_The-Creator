"""Rung 6, the fork (12-13, a read, no growth): from afar, does its STATE hold which way the thing that fed it lies?
As rung6_where.py: led to touch the kind that feeds and the kind that harms (order by argv), stands 8 beats, is let go; its own
acts from then on. At every beat between the letting go and its first own touch: its state h, its senses x, and the act a seeker
of each kind would take there (stay fwd left right do) - the way to what FED it, to what HARMED it, to the THIRD kind.
Reads, fitted on half of the lives and read on the other half (share right; floor = the commonest act):
  from the senses alone (cannot know which kind fed), from the state (linear), from the state (64 tanh, as its far head is built).
  the way to what fed it is in the state  -> the far head does not use what is there (a fault of learning the worth of acts)
  it is not                                -> the state never works it out (nothing it foretells asks for it)
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/rung6_bearing.py fedlast|harmlast core_x.pt [...]
"""
import sys, torch
import torch.nn as nn, torch.nn.functional as F
import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
from tools import og3_room as O

DEV = RC.DEV; n = 4096; K = O.K; gap = 8
OFF = torch.tensor([-.6, -.3, 0., .3, .6], device=DEV)
order = sys.argv[1]; assert order in ("fedlast", "harmlast")

for core in sys.argv[2:]:
    net = RC.being(core)
    RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(41101); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
    st = dict(g=torch.Generator(device=DEV).manual_seed(41102)); sts = [dict(g=torch.Generator(device=DEV).manual_seed(41110 + i)) for i in range(3)]
    fk = (R.val[:, :K] == O.GAIN).float().argmax(1); hk = (R.val[:, :K] < 0).float().argmax(1); ok = 3 - fk - hk
    k1, k2 = (hk, fk) if order == "fedlast" else (fk, hk)
    ph = torch.zeros(n, dtype=torch.long, device=DEV); wait = torch.zeros(n, dtype=torch.long, device=DEV); first = torch.full((n,), -1, dtype=torch.long, device=DEV)
    Hs, Xs, Ts, Ls, As = [], [], [], [], []; ar = torch.arange(n, device=DEV)

    def act(t, lg, x, h):
        if t < RC.SHOW: return torch.zeros(n, dtype=torch.long, device=DEV)
        ph[(ph == 3) & R.alive] = 5
        tgt = torch.where(ph == 0, k1, k2); a = S5.seek(R, tgt, st); a = torch.where(ph == 2, torch.zeros_like(a), a)
        mine = lg.argmax(1)
        m = (ph == 5) & R.alive & (first < 0)
        if m.any():
            kc, dc = R.cast(R.head[:, None] + OFF[None], step=.02, far=6.0); kc = kc.long() - O.THING0          # what lies along five rays: 34, 17 degrees left, ahead, 17, 34 right
            def side(kk):
                hit = kc == kk[:, None]; dd = torch.where(hit, dc, torch.full_like(dc, 99.)); j = dd.argmin(1); return torch.where(hit.any(1), torch.where(j < 2, 1, torch.where(j == 2, 2, 3)), 0)   # 0 not seen, 1 to the left, 2 ahead, 3 to the right
            w = torch.stack([side(fk), side(hk), side(ok)], 1)
            Hs.append(h[m].clone()); Xs.append(x[m].clone()); Ts.append(w[m]); Ls.append(ar[m]); As.append(mine[m])
        return torch.where(ph == 5, mine, a)

    def beat(b):
        hit = (b.kind >= 0) & (b.kind < K) & b.al
        m6 = (ph == 5) & hit & (first < 0); first[m6] = b.kind[m6]
        m0 = (ph == 0) & hit & (b.kind == k1); ph[m0] = 1
        m1 = (ph == 1) & hit & (b.kind == k2) & ~m0; ph[m1] = 2; wait[m1] = gap
        w = (ph == 2) & ~m1; wait[w] -= 1
        ph[(ph == 2) & (wait <= 0)] = 3

    RC.roll(net, R, act=act, beat=beat); nm = core[5:-3]
    H = torch.cat(Hs); X = torch.cat(Xs); T = torch.cat(Ts); Lf = torch.cat(Ls); A = torch.cat(As)
    tr = Lf < n // 2; te = ~tr
    fed1 = float((first == fk).float().mean())

    def fit(Z, y, wide):
        mu, sd = Z[tr].mean(0), Z[tr].std(0).clamp(min=1e-3); Zn = (Z - mu) / sd
        torch.manual_seed(0)
        m = (nn.Sequential(nn.Linear(Z.shape[1], 64), nn.Tanh(), nn.Linear(64, RC.ACTS)) if wide else nn.Linear(Z.shape[1], RC.ACTS)).to(DEV)
        op = torch.optim.Adam(m.parameters(), 3e-3, weight_decay=1e-4)
        with torch.enable_grad():
            for _ in range(600):
                op.zero_grad(); F.cross_entropy(m(Zn[tr]), y[tr]).backward(); op.step()
        with torch.no_grad():
            return float((m(Zn[te]).argmax(1) == y[te]).float().mean())

    print(f"{nm} | {order} | {len(H)} beats of {int((Lf.unique()).numel())} lives between the letting go and the first own touch | first own touch is what fed it {fed1:.2f}"
, flush=True)
    for i, who in enumerate(("what FED it", "what HARMED it", "the THIRD kind")):
        y = T[:, i]; sh = lambda m: " ".join(f"{float((A[m] == j).float().mean()):.2f}" for j in range(RC.ACTS)) + f" ({int(m.sum())})"
        print(f"{nm} | {order} | its own acts (stay fwd left right do) when {who:15s} is seen to the LEFT {sh(y == 1)} | AHEAD {sh(y == 2)} | to the RIGHT {sh(y == 3)} | not seen {sh(y == 0)}", flush=True)
    for i, who in enumerate(("what FED it", "what HARMED it", "the THIRD kind")):
        y = T[:, i]; floor = float(torch.bincount(y[te], minlength=RC.ACTS).max()) / int(te.sum())
        print(f"{nm} | {order} | where {who:15s} is seen (not, left, ahead, right): floor {floor:.2f} | senses alone (64 tanh) {fit(X, y, True):.2f} | state, linear {fit(H, y, False):.2f} | state, 64 tanh {fit(H, y, True):.2f} | state + senses, 64 tanh {fit(torch.cat([H, X], 1), y, True):.2f}", flush=True)
