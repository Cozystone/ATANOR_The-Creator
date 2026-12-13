"""Rung 7, the fork (12-14, a read): after what fed it stops feeding, does its FORETELLING change even if its acts do not?
The lives of rung7.py (own untold life; in half, at the second feeding touch, OLD stops feeding and NEW feeds). At every own
touch of OLD after the moment: what it foretold as the felt of that `do` (its near foretelling, from the state before the
act), what it really felt, and its store. By the count of touches of OLD since the moment (1st, 2nd, 3rd, 4th+).
  foretelling falls with the misses, acts do not follow  -> it knows and does not act on it (worth of acts)
  foretelling does not fall                               -> a miss writes nothing into what it holds (state)
Also: what it foretells for a `do` on NEW at its first touch of NEW after the moment and at later ones.
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/rung7_fore.py core_x.pt [...]
"""
import sys, torch
import torch.nn.functional as F
import tools.s5_room_core as RC, tools.s5_conditions as SC
from tools import og3_room as O

DEV = RC.DEV; n = 8192; K = O.K; LEFT = 80

for core in sys.argv[1:]:
    net = RC.being(core)
    RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(41401); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
    gp = torch.Generator(device=DEV).manual_seed(41403); ar = torch.arange(n, device=DEV)
    old = (R.val[:, :K] == O.GAIN).float().argmax(1); hk = (R.val[:, :K] < 0).float().argmax(1); new = 3 - old - hk
    coin = torch.rand(n, generator=gp, device=DEV) < .5
    nf = torch.zeros(n, dtype=torch.long, device=DEV); at = torch.zeros(n, dtype=torch.bool, device=DEV)
    co = torch.zeros(n, dtype=torch.long, device=DEV); cn = torch.zeros(n, dtype=torch.long, device=DEV)
    A = torch.zeros(2, 2, 4, 4, device=DEV)                                                # [changed / control][OLD / NEW][1st 2nd 3rd 4th+][n, foretold, felt, store]

    def beat(b):
        hit = (b.kind >= 0) & (b.kind < K) & b.al & (b.t >= RC.SHOW)
        if not hit.any(): return
        k = b.kind.clamp(0, K - 1); fed = hit & (b.r > .001)
        with torch.no_grad():
            p = net.fore(torch.cat([b.h, F.one_hot(b.a, RC.ACTS).float()], 1), b.x)[:, RC.FELT]
        for role, kk, c in ((0, old, co), (1, new, cn)):
            m = hit & at & (k == kk)
            if m.any():
                i = (~coin[m]).long(); j = c[m].clamp(max=3); r_ = torch.full_like(i, role)
                for q, v in enumerate((torch.ones(int(m.sum()), device=DEV), p[m], b.felt[m], R.store[m])):
                    A.index_put_((i, r_, j, torch.full_like(i, q)), v, accumulate=True)
                c[m] += 1
        nf[fed & ~at] += 1
        go = fed & ~at & (nf == 2) & (b.t < RC.L - LEFT)
        if go.any():
            at[go] = True; ch = go & coin; i = ar[ch]; R.val[i, old[ch]] = 0.; R.val[i, new[ch]] = O.GAIN

    RC.roll(net, R, beat=beat); nm = core[5:-3]
    for i, who in enumerate(("CHANGED", "CONTROL")):
        for r_, role in enumerate(("OLD", "NEW (control: the kind that gives nothing)")):
            a = A[i, r_]; row = " | ".join(f"{['1st', '2nd', '3rd', '4th+'][j]}: foretold {float(a[j, 1] / a[j, 0].clamp(min=1)):+.2f}, felt {float(a[j, 2] / a[j, 0].clamp(min=1)):+.2f}, store after {float(a[j, 3] / a[j, 0].clamp(min=1)):.2f} ({int(a[j, 0])})" for j in range(4))
            print(f"{nm} | {who} | own touches of {role} since the moment | {row}", flush=True)
