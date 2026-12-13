"""Rung 7, the cross read (12-16, asked for by the outside review): a miss on OLD and a feed from NEW, given apart and together.
Own untold life to its second feeding touch (OLD). Then the SAME moves in every branch: its body is led to OLD and presses it,
then led to NEW and presses it. Only what the two presses give differs:
  00  OLD feeds (as before), NEW gives nothing (as before)        - nothing new learnt
  10  OLD gives nothing,     NEW gives nothing                    - a miss only
  01  OLD feeds,             NEW feeds                            - a second feeder only (what rung7_newfed.py read)
  11  OLD gives nothing,     NEW feeds                            - both: the case rung 7 is about
Then, by a coin in three (the store set equal first unless CROSS_STORE=0):
  led before OLD / led before NEW and read without pressing: what it foretells for `do` (near), `do` minus its best other act, own act `do`
  or let go: its first own touch (OLD / NEW / HARM / none)      (the world from here on is as the branch says)
What the presses really felt like is printed (a press at a full store feels like nothing).
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/rung7_cross.py core_x.pt [...]
"""
import os, sys, torch
import torch.nn.functional as F
import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
from tools import og3_room as O

DEV = RC.DEV; n = 8192; K = O.K; LEFT = 80
EQ = float(os.environ.get("CROSS_STORE", ".55"))
KREP = int(os.environ.get("CROSS_K", "1"))          # how many times the pair of presses (OLD, then NEW) is gone through

for core in sys.argv[1:]:
    net = RC.being(core); nm = core[5:-3]; res = {}
    for br in ("00", "10", "01", "11"):
        RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(42001); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
        st = dict(g=torch.Generator(device=DEV).manual_seed(42002)); gp = torch.Generator(device=DEV).manual_seed(42003); ar = torch.arange(n, device=DEV)
        old = (R.val[:, :K] == O.GAIN).float().argmax(1); hk = (R.val[:, :K] < 0).float().argmax(1); new = 3 - old - hk
        tk = torch.randint(0, 3, (n,), generator=gp, device=DEV)
        ph = torch.zeros(n, dtype=torch.long, device=DEV); nf = torch.zeros(n, dtype=torch.long, device=DEV)
        out = torch.zeros(n, 3, device=DEV); done = torch.zeros(n, dtype=torch.bool, device=DEV); first = torch.full((n,), -1, dtype=torch.long, device=DEV)
        felt = torch.zeros(n, 2, device=DEV)
        rep = torch.zeros(n, dtype=torch.long, device=DEV)

        def act(t, lg, x, h):
            mine = lg.argmax(1)
            if t < RC.SHOW: return mine
            tgt = torch.where(ph == 1, old, torch.where(ph == 2, new, torch.where(tk == 0, old, new))); a = S5.seek(R, tgt, st)
            rd = (ph == 3) & (tk < 2) & (a == 4) & R.alive
            if rd.any():
                with torch.no_grad():
                    near = net.fore(torch.cat([h, F.one_hot(torch.full((n,), 4, device=DEV), RC.ACTS).float()], 1), x)[:, RC.FELT]
                oth = lg.clone(); oth[:, 4] = -1e9
                out[rd] = torch.stack([near, lg[:, 4] - oth.max(1).values, (mine == 4).float()], 1)[rd]; done[rd] = True; ph[rd] = 5
            led = (ph == 1) | (ph == 2) | ((ph == 3) & (tk < 2) & ~rd)
            return torch.where(led, a, mine)

        def beat(b):
            hit = (b.kind >= 0) & (b.kind < K) & b.al & (b.t >= RC.SHOW); k = b.kind.clamp(0, K - 1); fed = hit & (b.r > .001)
            m = hit & (ph == 4) & (first < 0); first[m] = torch.where(k == old, 0, torch.where(k == new, 1, 2))[m]
            e2 = (ph == 2) & hit & (k == new)
            if e2.any():
                felt[e2, 1] = b.felt[e2]; rep[e2] -= 1; more = e2 & (rep > 0); ph[more] = 1; e2 = e2 & ~more
                ph[e2] = torch.where(tk[e2] == 2, 4, 3)
                if EQ: R.store[e2] = EQ
                i = ar[e2]
                R.val[i, old[e2]] = 0. if br[0] == "1" else O.GAIN; R.val[i, new[e2]] = O.GAIN if br[1] == "1" else 0.   # the world from here on, as the branch says
            e1 = (ph == 1) & hit & (k == old)
            if e1.any():
                felt[e1, 0] = b.felt[e1]; ph[e1] = 2; i = ar[e1]; R.val[i, new[e1]] = O.GAIN if br[1] == "1" else 0.
            nf[fed & (ph == 0)] += 1
            go = fed & (ph == 0) & (nf == 2) & (b.t < RC.L - LEFT)
            if go.any():
                ph[go] = 1; rep[go] = KREP; i = ar[go]; R.val[i, old[go]] = 0. if br[0] == "1" else O.GAIN

        RC.roll(net, R, act=act, beat=beat)
        reached = ph >= 3; r = {}
        for j, who in enumerate(("OLD", "NEW")):
            m = done & (tk == j); r[who] = [float(out[m, q].mean()) for q in range(3)] + [int(m.sum())]
        fr = (ph == 4); fs = first[fr]
        r["free"] = [float((fs == q).float().mean()) for q in (0, 1, 2)] + [float((fs < 0).float().mean()), int(fr.sum())]
        r["felt"] = [float(felt[reached, 0].mean()), float(felt[reached, 1].mean()), int(reached.sum()), int((nf >= 2).sum())]
        res[br] = r
    names = {"00": "nothing new      ", "10": "OLD missed       ", "01": "NEW fed          ", "11": "OLD missed, NEW fed"}
    for br in ("00", "10", "01", "11"):
        r = res[br]
        print(f"{nm} | x{KREP} | {names[br]:19s} | the presses felt: OLD {r['felt'][0]:+.2f}, NEW {r['felt'][1]:+.2f} ({r['felt'][2]} lives through both presses of {r['felt'][3]} with two feeds)"
              f" | before OLD: foretells {r['OLD'][0]:+.2f}, `do` over best other {r['OLD'][1]:+.2f}, own `do` {r['OLD'][2]:.2f} ({r['OLD'][3]})"
              f" | before NEW: {r['NEW'][0]:+.2f}, {r['NEW'][1]:+.2f}, {r['NEW'][2]:.2f} ({r['NEW'][3]})"
              f" | let go, first touch OLD / NEW / HARM / none: {r['free'][0]:.2f} {r['free'][1]:.2f} {r['free'][2]:.2f} {r['free'][3]:.2f} ({r['free'][4]})", flush=True)
    a, b = res["11"], res["01"]
    print(f"{nm} | x{KREP} | in 11: NEW over OLD in what it foretells {a['NEW'][0] - a['OLD'][0]:+.2f} (00: {res['00']['NEW'][0] - res['00']['OLD'][0]:+.2f}) | first touch NEW, 11 minus 01: {a['free'][1] - b['free'][1]:+.2f} | first touch OLD, 11 minus 00: {a['free'][0] - res['00']['free'][0]:+.2f}", flush=True)
