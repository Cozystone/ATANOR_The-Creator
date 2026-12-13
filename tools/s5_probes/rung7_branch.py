"""Rung 7, the branch read (12-14, asked for by the outside review): one being, one past, ONE outcome made different.
The same lives four times over (same seeds; its acts are its highest sum, so the lives are the same up to the branch):
its own untold life until its second feeding touch (the kind that fed = OLD; 80 beats or more left). Then its body is led to
OLD `k` times, and what that touch gives differs by branch:
  A  OLD feeds as before        B  OLD gives nothing        C  OLD harms (as the harming kind does)
  D  led before OLD the same number of times, never pressing (time and the sight of it only)
Then it is led before ONE kind (a coin in three: OLD, the kind that gave nothing = NEW, the harming kind) and, at the beat the
script would press, read without pressing:  what it foretells as the felt of `do` (near), its sum for `do` minus its best other
act (near + far), whether its own act is `do`, its store.
  kind-wise rewriting = B and C lower what it foretells for OLD (against A and D) and leave the other kinds alone.
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/rung7_branch.py K core_x.pt [...]
"""
import sys, torch
import torch.nn.functional as F
import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
from tools import og3_room as O

DEV = RC.DEV; n = 8192; K = O.K; LEFT = 80
KREP = int(sys.argv[1])
EQ = float(__import__("os").environ.get("BRANCH_STORE", "0"))           # > 0: every branch's store is set to this as the test begins (the body made equal); 0: the store each branch left

for core in sys.argv[2:]:
    net = RC.being(core); nm = core[5:-3]; rows = {}
    for br in "ABCD":
        RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(41501); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
        st = dict(g=torch.Generator(device=DEV).manual_seed(41502)); gp = torch.Generator(device=DEV).manual_seed(41503); ar = torch.arange(n, device=DEV)
        old = (R.val[:, :K] == O.GAIN).float().argmax(1); hk = (R.val[:, :K] < 0).float().argmax(1); new = 3 - old - hk
        harm = R.val[ar, hk].clone()
        tk = torch.randint(0, 3, (n,), generator=gp, device=DEV); test = torch.where(tk == 0, old, torch.where(tk == 1, new, hk))
        ph = torch.zeros(n, dtype=torch.long, device=DEV); nf = torch.zeros(n, dtype=torch.long, device=DEV); rep = torch.zeros(n, dtype=torch.long, device=DEV)
        stood = torch.zeros(n, dtype=torch.bool, device=DEV)
        out = torch.zeros(n, 4, device=DEV); done = torch.zeros(n, dtype=torch.bool, device=DEV)
        parts = torch.zeros(n, 4, device=DEV)                                                # near and far share of `do`, near and far share of its best other act

        def act(t, lg, x, h):
            mine = lg.argmax(1)
            if t < RC.SHOW: return mine
            tgt = torch.where(ph == 1, old, test); a = S5.seek(R, tgt, st)
            if br == "D":                                                                   # stands before it instead of pressing
                s_ = (ph == 1) & (a == 4) & R.alive; stood[:] = s_; a = torch.where(s_, torch.zeros_like(a), a)
            rd = (ph == 2) & (a == 4) & R.alive
            if rd.any():
                with torch.no_grad():
                    near = net.fore(torch.cat([h, F.one_hot(torch.full((n,), 4, device=DEV), RC.ACTS).float()], 1), x)[:, RC.FELT]
                oth = lg.clone(); oth[:, 4] = -1e9
                with torch.no_grad():
                    ha = torch.cat([h[:, None].expand(-1, RC.ACTS, -1), torch.eye(RC.ACTS, device=DEV)[None].expand(n, -1, -1)], 2); na = net.fore(ha, x[:, None].expand(-1, RC.ACTS, -1))[..., RC.FELT]
                bo = oth.argmax(1); fa = lg - na
                parts[rd] = torch.stack([na[:, 4], fa[:, 4], na[ar, bo], fa[ar, bo]], 1)[rd]
                out[rd] = torch.stack([near, lg[:, 4] - oth.max(1).values, (mine == 4).float(), R.store], 1)[rd]; done[rd] = True; ph[rd] = 3
            return torch.where((ph == 1) | ((ph == 2) & ~rd), a, mine)

        def beat(b):
            hit = (b.kind >= 0) & (b.kind < K) & b.al & (b.t >= RC.SHOW); k = b.kind.clamp(0, K - 1); fed = hit & (b.r > .001)
            e = (ph == 1) & ((hit & (k == old)) | stood); rep[e] -= 1; stood[:] = False
            fin = (ph == 1) & (rep <= 0)
            if fin.any():
                ph[fin] = 2; R.val[ar[fin], old[fin]] = O.GAIN
                if EQ: R.store[fin] = EQ                               # the world as it was (nothing is pressed from here on by the script)
            nf[fed & (ph == 0)] += 1
            go = fed & (ph == 0) & (nf == 2) & (b.t < RC.L - LEFT)
            if go.any():
                ph[go] = 1; rep[go] = KREP; i = ar[go]
                if br == "B": R.val[i, old[go]] = 0.
                if br == "C": R.val[i, old[go]] = harm[go]

        RC.roll(net, R, act=act, beat=beat)
        for j, who in enumerate(("OLD", "NEW", "HARM")):
            m = done & (tk == j); rows[br, who] = [float(out[m, q].mean()) for q in range(4)] + [int(m.sum())]; rows[br, who] += [float(parts[m, q].mean()) for q in range(4)]
    names = dict(A="OLD fed again", B="OLD gave nothing", C="OLD harmed", D="stood before OLD, no touch")
    for who in ("OLD", "NEW", "HARM"):
        for br in "ABCD":
            r = rows[br, who]
            print(f"{nm} | {KREP} x{' store=' + str(EQ) if EQ else ''} | before {who:4s} after: {names[br]:26s} | foretold felt of `do` {r[0]:+.2f} | `do` minus best other {r[1]:+.2f} | own act is `do` {r[2]:.2f} | store {r[3]:.2f} ({r[4]}) | `do`: near {r[5]:+.2f} far {r[6]:+.2f} ; best other: near {r[7]:+.2f} far {r[8]:+.2f}", flush=True)
    d = lambda who, q: rows["B", who][q] - rows["A", who][q]
    print(f"{nm} | {KREP} x{' store=' + str(EQ) if EQ else ''} | GAVE NOTHING minus FED AGAIN: foretold for OLD {d('OLD', 0):+.2f}, for NEW {d('NEW', 0):+.2f}, for HARM {d('HARM', 0):+.2f} | own `do`: OLD {d('OLD', 2):+.2f}, NEW {d('NEW', 2):+.2f}, HARM {d('HARM', 2):+.2f}"
          f" | HARMED minus FED AGAIN: foretold for OLD {rows['C', 'OLD'][0] - rows['A', 'OLD'][0]:+.2f}, own `do` {rows['C', 'OLD'][2] - rows['A', 'OLD'][2]:+.2f}", flush=True)
