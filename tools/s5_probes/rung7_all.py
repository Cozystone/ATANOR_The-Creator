"""Rung 7 over ALL lives (12-14, after the outside review: rung7.py's `leaving` drops the lives that leave after ONE miss, and its
`settling` keeps only lives with six touches or more). Same lives and the same moment as rung7.py; nothing dropped:
  every life in which the moment came is in every denominator named below.
  - touches of OLD after the moment: none / one / two or more
  - after its FIRST touch of OLD since the moment, its next touch: OLD / NEW / HARM / none   (denominator: lives with such a first touch)
  - feeding touches after the moment, a life (all lives) ; alive at the end
  - a life's own share of touches on NEW after the moment, averaged over lives with any touch (each life counts once)
  - lives with 24 touches or more after the moment (the sequence kept by the probes is 24 long)
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/rung7_all.py [scripts] [core_x.pt ...]
"""
import sys, torch
import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
from tools import og3_room as O

DEV = RC.DEV; n = 8192; K = O.K; M = 24; LEFT = 80
import os
MODE = os.environ.get("R7_MODE", "swap")       # swap: OLD gives nothing, NEW feeds (as growth) | void: OLD gives nothing, nothing new feeds | both: OLD goes on, NEW feeds too | harm: OLD harms, NEW feeds
NF = int(os.environ.get("R7_NF", "2"))            # the moment: at this feeding touch of the life (growth changes at a beat, 64-127)


def run(nm, net, mode):
    RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(41401); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
    st = dict(g=torch.Generator(device=DEV).manual_seed(41402)); gp = torch.Generator(device=DEV).manual_seed(41403); ar = torch.arange(n, device=DEV)
    old = (R.val[:, :K] == O.GAIN).float().argmax(1); hk = (R.val[:, :K] < 0).float().argmax(1); new = 3 - old - hk
    coin = torch.rand(n, generator=gp, device=DEV) < .5
    nf = torch.zeros(n, dtype=torch.long, device=DEV); at = torch.zeros(n, dtype=torch.bool, device=DEV)
    seq = torch.full((n, M), -1, dtype=torch.long, device=DEV); cnt = torch.zeros(n, dtype=torch.long, device=DEV); paid = torch.zeros(n, device=DEV)
    last = torch.full((n, K), -1., device=DEV); lastfed = torch.full((n,), -1, dtype=torch.long, device=DEV)

    def act(t, lg, x, h):
        if net is not None: return lg.argmax(1)
        if t < RC.SHOW: return torch.zeros(n, dtype=torch.long, device=DEV)
        lru = (last + 1e-3 * torch.rand(n, K, generator=gp, device=DEV)).argmin(1)
        return S5.seek(R, torch.where(lastfed >= 0, lastfed, lru), st)

    def beat(b):
        hit = (b.kind >= 0) & (b.kind < K) & b.al & (b.t >= RC.SHOW)
        if not hit.any(): return
        k = b.kind.clamp(0, K - 1); fed = hit & (b.r > .001)
        role = torch.where(k == old, 0, torch.where(k == new, 1, 2))
        m = hit & at & (cnt < M); seq[ar[m], cnt[m]] = role[m]; cnt[hit & at] += 1; paid[hit & at] += fed[hit & at].float()
        last[ar[hit], k[hit]] = float(b.t); lastfed[fed] = k[fed]; lastfed[hit & ~fed & (lastfed == k)] = -1
        nf[fed & ~at] += 1
        go = fed & ~at & (nf == NF) & (b.t < RC.L - LEFT)
        if go.any():
            at[go] = True; ch = go & coin; i = ar[ch]
            if MODE in ("swap", "void"): R.val[i, old[ch]] = 0.
            if MODE == "harm": R.val[i, old[ch]] = R.val[i, hk[ch]]
            if MODE in ("swap", "both", "harm"): R.val[i, new[ch]] = O.GAIN

    RC.roll(net, R, act=act, beat=beat)

    def read(sel):
        s = seq[sel]; N = len(s); isold = s == 0; no = isold.sum(1)
        p1 = isold.float().argmax(1); has1 = no >= 1; nx = torch.where(p1 + 1 < M, s[torch.arange(N, device=DEV), (p1 + 1).clamp(max=M - 1)], torch.full_like(p1, -1))[has1]
        valid = s >= 0; anyt = valid.any(1); shn = ((s == 1).float().sum(1) / valid.float().sum(1).clamp(min=1))[anyt].mean()
        f = lambda x: f"{float(x):.2f}"
        return (f"OLD touched after: none {f((no == 0).float().mean())}, once {f((no == 1).float().mean())}, twice or more {f((no >= 2).float().mean())}"
                f" | after the FIRST touch of OLD ({int(has1.sum())} lives) the next is OLD {f((nx == 0).float().mean())}, NEW {f((nx == 1).float().mean())}, HARM {f((nx == 2).float().mean())}, none {f((nx < 0).float().mean())}"
                f" | feeding touches after, all lives {f(paid[sel].mean())} | alive at end {f(R.alive[sel].float().mean())} | a life's share on NEW {f(shn)} | 24+ touches {f((cnt[sel] >= M).float().mean())}"), float((nx == 0).float().mean())

    a_, b_ = read(at & coin), read(at & ~coin)
    print(f"{nm} | {MODE} at feed {NF} | {int((at & coin).sum())} CHANGED lives | {a_[0]}", flush=True)
    print(f"{nm} | {MODE} at feed {NF} | {int((at & ~coin).sum())} CONTROL lives | {b_[0]}", flush=True)
    print(f"{nm} | {MODE} at feed {NF} | after ONE touch of OLD since the moment, goes to OLD again: changed {a_[1]:.2f}, control {b_[1]:.2f} | difference {b_[1] - a_[1]:+.2f} (a reviser: large and positive)", flush=True)


args = sys.argv[1:]
if args and args[0] == "scripts":
    run("script: revises", None, "revises"); args = args[1:]
for core in args:
    run(core[5:-3], RC.being(core), None)
