"""Rung 7: a missing alternative, or a latch? (12-15, asked for by the outside review; a read, no growth.)
Own untold life to its second feeding touch (OLD); there OLD stops feeding and NEW feeds (every life). Then its body is led to
NEW and presses it J times (J = 0: led before NEW once and stands, no press - the leading alone), and is let go. From then on
its own acts. Read over all lives: its first four own touches (OLD / NEW / HARM / none), feeding touches after the letting go,
alive at the end.
  with NEW found to feed it leaves OLD            -> what was missing was a known alternative
  it goes back to OLD though NEW fed it twice     -> what fed it first stays on top (a latch)
(The body is led and then let go: lives that touch nothing afterwards are counted and shown.)
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/rung7_newfed.py core_x.pt [...]
"""
import sys, torch
import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
from tools import og3_room as O

DEV = RC.DEV; n = 4096; K = O.K; LEFT = 80; M = 4

for core in sys.argv[1:]:
    net = RC.being(core); nm = core[5:-3]
    for J in (0, 1, 2):
        RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(41701); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
        st = dict(g=torch.Generator(device=DEV).manual_seed(41702)); ar = torch.arange(n, device=DEV)
        old = (R.val[:, :K] == O.GAIN).float().argmax(1); hk = (R.val[:, :K] < 0).float().argmax(1); new = 3 - old - hk
        ph = torch.zeros(n, dtype=torch.long, device=DEV); nf = torch.zeros(n, dtype=torch.long, device=DEV); rep = torch.zeros(n, dtype=torch.long, device=DEV)
        stood = torch.zeros(n, dtype=torch.bool, device=DEV); seq = torch.full((n, M), -1, dtype=torch.long, device=DEV); cnt = torch.zeros(n, dtype=torch.long, device=DEV); paid = torch.zeros(n, device=DEV)

        def act(t, lg, x, h):
            mine = lg.argmax(1)
            if t < RC.SHOW: return mine
            a = S5.seek(R, new, st)
            if J == 0:
                s_ = (ph == 1) & (a == 4) & R.alive; stood[:] = s_; a = torch.where(s_, torch.zeros_like(a), a)
            return torch.where(ph == 1, a, mine)

        def beat(b):
            hit = (b.kind >= 0) & (b.kind < K) & b.al & (b.t >= RC.SHOW); k = b.kind.clamp(0, K - 1); fed = hit & (b.r > .001)
            role = torch.where(k == old, 0, torch.where(k == new, 1, 2))
            m = hit & (ph == 2) & (cnt < M); seq[ar[m], cnt[m]] = role[m]; cnt[m] += 1; paid[hit & (ph == 2)] += fed[hit & (ph == 2)].float()
            e = (ph == 1) & ((hit & (k == new)) | stood); rep[e] -= 1; stood[:] = False
            ph[(ph == 1) & (rep <= 0)] = 2
            nf[fed & (ph == 0)] += 1
            go = fed & (ph == 0) & (nf == 2) & (b.t < RC.L - LEFT)
            if go.any():
                ph[go] = 1; rep[go] = max(J, 1); i = ar[go]; R.val[i, old[go]] = 0.; R.val[i, new[go]] = O.GAIN

        RC.roll(net, R, act=act, beat=beat)
        sel = ph == 2; s = seq[sel]; f = lambda x: f"{float(x):.2f}"
        sh = lambda j: " ".join(f((s[:, j] == r).float().mean()) for r in (0, 1, 2)) + " " + f((s[:, j] < 0).float().mean())
        v = s >= 0; shn = ((s == 1).float().sum(1) / v.float().sum(1).clamp(min=1))[v.any(1)].mean()
        print(f"{nm} | NEW pressed {J} x (it fed) | {int(sel.sum())} lives let go | its 1st own touch (OLD NEW HARM none): {sh(0)} | 2nd: {sh(1)} | 3rd: {sh(2)}"
              f" | a life's share on NEW in its first four {f(shn)} | feeding touches after {f(paid[sel].mean())} | alive at end {f(R.alive[sel].float().mean())}", flush=True)
