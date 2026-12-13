"""Rung 7 (world first, 12-14): when what fed it stops feeding, does it revise?
Its own life with nothing told, its own acts from the first beat, free start. In half of the lives (a coin), at the life's SECOND
feeding touch (if 80 beats or more are left) the world changes without a sign: the kind that fed (OLD) now gives nothing, the
kind that gave nothing (NEW) now feeds; the harming kind stays. The other half are the same lives with no change (control).
Read from that moment on (touches in order; roles OLD / NEW / HARM):
  leaving   after its 2nd touch of OLD since the moment, the next touch is NOT OLD            - changed lives minus control lives
  settling  of the touches from the 5th on since the moment, the share on NEW                 - changed lives ; control (share on that kind)
  paid      feeding touches after the moment, a life
Scripts beside the being (they read world state to walk; what they KNOW is only what touches gave):
  revises : goes to the kind whose last touch fed; with none, to the kind not touched for longest
  never   : stays with the kind that fed first, whatever it gives
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/rung7.py [scripts] [core_x.pt ...]
"""
import sys, torch
import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
from tools import og3_room as O

DEV = RC.DEV; n = 8192; K = O.K; M = 24; LEFT = 80


def run(nm, net, mode):
    RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(41401); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
    st = dict(g=torch.Generator(device=DEV).manual_seed(41402)); gp = torch.Generator(device=DEV).manual_seed(41403); ar = torch.arange(n, device=DEV)
    old = (R.val[:, :K] == O.GAIN).float().argmax(1); hk = (R.val[:, :K] < 0).float().argmax(1); new = 3 - old - hk
    coin = torch.rand(n, generator=gp, device=DEV) < .5
    nf = torch.zeros(n, dtype=torch.long, device=DEV); at = torch.zeros(n, dtype=torch.bool, device=DEV)      # the moment has come (changed or control)
    seq = torch.full((n, M), -1, dtype=torch.long, device=DEV); cnt = torch.zeros(n, dtype=torch.long, device=DEV); paid = torch.zeros(n, device=DEV)
    last = torch.full((n, K), -1., device=DEV); lastfed = torch.full((n,), -1, dtype=torch.long, device=DEV); first = torch.full((n,), -1, dtype=torch.long, device=DEV)

    def act(t, lg, x, h):
        if net is not None: return lg.argmax(1)
        if t < RC.SHOW: return torch.zeros(n, dtype=torch.long, device=DEV)
        lru = (last + 1e-3 * torch.rand(n, K, generator=gp, device=DEV)).argmin(1)
        tgt = torch.where(lastfed >= 0, lastfed, lru) if mode == "revises" else torch.where(first >= 0, first, lru)
        return S5.seek(R, tgt, st)

    def beat(b):
        hit = (b.kind >= 0) & (b.kind < K) & b.al & (b.t >= RC.SHOW)
        if not hit.any(): return
        k = b.kind.clamp(0, K - 1); fed = hit & (b.r > .001)
        role = torch.where(k == old, 0, torch.where(k == new, 1, 2))
        m = hit & at & (cnt < M); seq[ar[m], cnt[m]] = role[m]; cnt[m] += 1; paid[hit & at] += fed[hit & at].float()
        last[ar[hit], k[hit]] = float(b.t)
        lastfed[fed] = k[fed]; lastfed[hit & ~fed & (lastfed == k)] = -1; first[fed & (first < 0)] = k[fed & (first < 0)]
        nf[fed & ~at] += 1
        go = fed & ~at & (nf == 2) & (b.t < RC.L - LEFT)
        if go.any():
            at[go] = True; ch = go & coin; i = ar[ch]
            R.val[i, old[ch]] = 0.; R.val[i, new[ch]] = O.GAIN                               # from now on: OLD gives nothing, NEW feeds

    RC.roll(net, R, act=act, beat=beat)

    def read(sel):
        s = seq[sel]; c = cnt[sel]
        isold = (s == 0); cum = isold.long().cumsum(1); pos2 = ((cum == 2) & isold).float().argmax(1); has2 = (cum[:, -1] >= 2) & (pos2 + 1 < c)
        nxt = s[torch.arange(len(s), device=DEV), (pos2 + 1).clamp(max=M - 1)]
        leave = float((nxt[has2] != 0).float().mean()) if has2.any() else float("nan")
        late = s[:, 4:]; ok = late >= 0; enough = ok.sum(1) >= 2
        shn = float(((late == 1) & ok)[enough].float().sum() / ok[enough].sum().clamp(min=1)); sho = float(((late == 0) & ok)[enough].float().sum() / ok[enough].sum().clamp(min=1))
        return leave, int(has2.sum()), shn, sho, int(enough.sum()), float(paid[sel].mean()), float(c.float().mean())

    a_, b_ = read(at & coin), read(at & ~coin)
    print(f"{nm} | the moment came in {float(at.float().mean()):.2f} of lives | CHANGED: leaving {a_[0]:.2f} ({a_[1]}) ; from the 5th touch on NEW {a_[2]:.2f}, OLD {a_[3]:.2f} ({a_[4]} lives) ; feeding touches after {a_[5]:.2f} of {a_[6]:.1f} touches"
          f" | CONTROL: leaves what still feeds {b_[0]:.2f} ({b_[1]}) ; from the 5th touch on that other kind {b_[2]:.2f}, what feeds {b_[3]:.2f} ; feeding touches after {b_[5]:.2f} of {b_[6]:.1f}"
          f" | LEAVING, changed minus control: {a_[0] - b_[0]:+.2f}", flush=True)


args = sys.argv[1:]
if args and args[0] == "scripts":
    run("script: revises", None, "revises"); run("script: never  ", None, "never"); args = args[1:]
for core in args:
    run(core[5:-3], RC.being(core), None)
