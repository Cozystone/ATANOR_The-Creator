"""Does it hold WHEN, or only how much? (12-16, a read, no growth.)
Own untold life to its second feeding touch (OLD). Then its body is led to OLD and presses it twice more (the same moves in
every branch); only what the two presses give differs:
  FF  feeds, feeds        MM  nothing, nothing        FM  feeds, then nothing        MF  nothing, then feeds
FM and MF hold the same outcomes in a different ORDER. Then (store set equal) it is led before OLD and read without pressing,
or let go (a coin).
  it holds which came later:  after FM it foretells clearly less for OLD than after MF (in its lives a change is for good, so
                              "fed, then stopped" is a kind that has stopped, and "missed, then fed" is a full store's miss)
  it holds only how much:     FM and MF are alike, between FF and MM
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/rung7_order.py core_x.pt [...]
"""
import os, sys, torch
import torch.nn.functional as F
import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
from tools import og3_room as O

DEV = RC.DEV; n = 8192; K = O.K; LEFT = 80
EQ = float(os.environ.get("ORDER_STORE", ".55")); MID = float(os.environ.get("ORDER_MID", ".55"))   # the store is also set before the second press, so that a feed there is felt (a full store feels nothing)

for core in sys.argv[1:]:
    net = RC.being(core); nm = core[5:-3]; res = {}
    for br in ("FF", "MM", "FM", "MF"):
        RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(42101); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
        st = dict(g=torch.Generator(device=DEV).manual_seed(42102)); gp = torch.Generator(device=DEV).manual_seed(42103); ar = torch.arange(n, device=DEV)
        old = (R.val[:, :K] == O.GAIN).float().argmax(1)
        free = torch.rand(n, generator=gp, device=DEV) < .5
        ph = torch.zeros(n, dtype=torch.long, device=DEV); nf = torch.zeros(n, dtype=torch.long, device=DEV)
        out = torch.zeros(n, 3, device=DEV); done = torch.zeros(n, dtype=torch.bool, device=DEV); first = torch.full((n,), -1, dtype=torch.long, device=DEV); felt = torch.zeros(n, 2, device=DEV)
        give = lambda c: O.GAIN if c == "F" else 0.

        def act(t, lg, x, h):
            mine = lg.argmax(1)
            if t < RC.SHOW: return mine
            a = S5.seek(R, old, st)
            rd = (ph == 3) & ~free & (a == 4) & R.alive
            if rd.any():
                with torch.no_grad():
                    near = net.fore(torch.cat([h, F.one_hot(torch.full((n,), 4, device=DEV), RC.ACTS).float()], 1), x)[:, RC.FELT]
                oth = lg.clone(); oth[:, 4] = -1e9
                out[rd] = torch.stack([near, lg[:, 4] - oth.max(1).values, (mine == 4).float()], 1)[rd]; done[rd] = True; ph[rd] = 5
            led = (ph == 1) | (ph == 2) | ((ph == 3) & ~free & ~rd)
            return torch.where(led, a, mine)

        def beat(b):
            hit = (b.kind >= 0) & (b.kind < K) & b.al & (b.t >= RC.SHOW); k = b.kind.clamp(0, K - 1); fed = hit & (b.r > .001)
            m = hit & (ph == 4) & (first < 0); first[m] = (k != old).long()[m]
            e2 = (ph == 2) & hit & (k == old)
            if e2.any():
                felt[e2, 1] = b.felt[e2]; ph[e2] = torch.where(free[e2], 4, 3); R.store[e2] = EQ; R.val[ar[e2], old[e2]] = give(br[1])
            e1 = (ph == 1) & hit & (k == old)
            if e1.any():
                felt[e1, 0] = b.felt[e1]; ph[e1] = 2; R.store[e1] = MID; R.val[ar[e1], old[e1]] = give(br[1])
            nf[fed & (ph == 0)] += 1
            go = fed & (ph == 0) & (nf == 2) & (b.t < RC.L - LEFT)
            if go.any():
                ph[go] = 1; R.store[go] = MID; R.val[ar[go], old[go]] = give(br[0])

        RC.roll(net, R, act=act, beat=beat)
        m = done; fr = ph == 4; fs = first[fr]
        res[br] = [float(out[m, q].mean()) for q in range(3)] + [float((fs == 0).float().mean()), float((fs == 1).float().mean()), float((fs < 0).float().mean()), float(felt[ph >= 3, 0].mean()), float(felt[ph >= 3, 1].mean()), int(m.sum())]
    for br, nmx in (("FF", "fed, fed"), ("MF", "nothing, then fed"), ("FM", "fed, then nothing"), ("MM", "nothing, nothing")):
        r = res[br]
        print(f"{nm} | {nmx:18s} | the presses felt {r[6]:+.2f}, {r[7]:+.2f} | before OLD: foretells {r[0]:+.2f}, `do` over best other {r[1]:+.2f}, own `do` {r[2]:.2f} ({r[8]}) | let go, first touch OLD / another / none: {r[3]:.2f} {r[4]:.2f} {r[5]:.2f}", flush=True)
    print(f"{nm} | ORDER: what it foretells for OLD, 'nothing then fed' minus 'fed then nothing' {res['MF'][0] - res['FM'][0]:+.2f} (own `do` {res['MF'][2] - res['FM'][2]:+.2f}; first touch OLD {res['MF'][3] - res['FM'][3]:+.2f})"
          f" | AMOUNT: 'fed, fed' minus 'nothing, nothing' {res['FF'][0] - res['MM'][0]:+.2f}", flush=True)
