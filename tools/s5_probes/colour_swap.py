"""Does its HEADING follow the colour from out of reach? (12-15, asked for by the outside review; a read, no growth.)
Own untold life, own acts. An event, then - in half of the lives, by a coin - the two things OLD (the kind that fed it) and NEW
(the kind that gave nothing) swap COLOURS where they stand; everything else is the same. Counted only if both are 2 cells or
more away at that beat (out of reach).
  event `fed`  : its own second feeding touch (the world does not change). Does it then head for the thing that WEARS the fed colour?
  event `miss` : at its second feeding touch OLD stops and NEW feeds; the event is its first touch of OLD after that (a miss).
                 Does it then still head for the wearer of the old colour?
Read: its first touch after the event (wearer of the OLD colour / wearer of the NEW colour / the harming kind / none), and over the
first 8 beats with no touch how much nearer it came to each wearer (cells; + = nearer).
  heading follows the colour: swapped lives go to the wearer of the OLD colour as often as unswapped lives do.
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/colour_swap.py core_x.pt [...]
"""
import sys, torch
import tools.s5_room_core as RC, tools.s5_conditions as SC
from tools import og3_room as O

DEV = RC.DEV; n = 8192; K = O.K; LEFT = 60; FAR = 2.0; W = 8

for core in sys.argv[1:]:
    net = RC.being(core); nm = core[5:-3]
    for ev in ("fed", "miss"):
        RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(41801); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
        gp = torch.Generator(device=DEV).manual_seed(41803); ar = torch.arange(n, device=DEV)
        old = (R.val[:, :K] == O.GAIN).float().argmax(1); hk = (R.val[:, :K] < 0).float().argmax(1); new = 3 - old - hk
        coin = torch.rand(n, generator=gp, device=DEV) < .5
        nf = torch.zeros(n, dtype=torch.long, device=DEV); chg = torch.zeros(n, dtype=torch.bool, device=DEV)
        arm = torch.zeros(n, dtype=torch.bool, device=DEV); on = torch.zeros(n, dtype=torch.bool, device=DEV); done = torch.zeros(n, dtype=torch.bool, device=DEV)
        wo = old.clone(); wn = new.clone()                                                  # which kind WEARS the old / the new colour
        d0 = torch.zeros(n, 2, device=DEV); d1 = torch.zeros(n, 2, device=DEV); bt = torch.zeros(n, dtype=torch.long, device=DEV)
        first = torch.full((n,), -1, dtype=torch.long, device=DEV); nearer_old = torch.zeros(n, dtype=torch.bool, device=DEV); got8 = torch.zeros(n, dtype=torch.bool, device=DEV)

        def dist():
            d = (R.where[:, :K].float() + .5 - R.pos[:, None]).norm(dim=2); return torch.stack([d[ar, wo], d[ar, wn]], 1)

        def act(t, lg, x, h):
            if arm.any():                                                                   # the beat after the event: are both out of reach? then (by the coin) the colours swap
                d = (R.where[:, :K].float() + .5 - R.pos[:, None]).norm(dim=2); ok = arm & (d[ar, old] >= FAR) & (d[ar, new] >= FAR) & R.alive
                sw = ok & coin; i = ar[sw]
                if len(i):
                    co, cn = R.col[i, old[sw]].clone(), R.col[i, new[sw]].clone(); R.col[i, old[sw]] = cn; R.col[i, new[sw]] = co
                    wo[sw] = new[sw]; wn[sw] = old[sw]
                on[ok] = True; done[arm] = True; arm[:] = False
                dd = dist(); d0[ok] = dd[ok]; nearer_old[ok] = (dd[:, 0] < dd[:, 1])[ok]; bt[ok] = 0
            m = on & (first < 0) & ~got8
            if m.any():
                bt[m] += 1; e = m & (bt == W + 1)
                if e.any():
                    dd = dist(); d1[e] = dd[e]; got8[e] = True
            return lg.argmax(1)

        def beat(b):
            hit = (b.kind >= 0) & (b.kind < K) & b.al & (b.t >= RC.SHOW)
            if not hit.any(): return
            k = b.kind.clamp(0, K - 1); fed = hit & (b.r > .001)
            m = hit & on & (first < 0); first[m] = torch.where(k == wo, 0, torch.where(k == wn, 1, 2))[m]
            if ev == "miss":
                e = hit & chg & (k == old) & ~done & ~on & ~arm; arm[e] = True
            nf[fed & ~chg & ~done] += 1
            go = fed & (nf == 2) & (b.t < RC.L - LEFT) & ~chg & ~done & ~on & ~arm
            if go.any():
                if ev == "fed":
                    arm[go] = True
                else:
                    chg[go] = True; i = ar[go]; R.val[i, old[go]] = 0.; R.val[i, new[go]] = O.GAIN

        RC.roll(net, R, act=act, beat=beat)
        for sname, sel in (("colours as they were", on & ~coin), ("colours SWAPPED", on & coin)):
            f = lambda x: f"{float(x):.2f}"; fs = first[sel]; g8 = sel & got8; app = (d0 - d1)[g8]
            far_ = sel & ~nearer_old; ff = first[far_]
            print(f"{nm} | after a {ev:4s} | {sname:20s} | {int(sel.sum())} lives | first touch: wearer of the OLD colour {f((fs == 0).float().mean())}, of the NEW colour {f((fs == 1).float().mean())}, harming {f((fs == 2).float().mean())}, none {f((fs < 0).float().mean())}"
                  f" | when the wearer of the OLD colour is the farther of the two: {f((ff == 0).float().mean())} / {f((ff == 1).float().mean())}"
                  f" | nearer after {W} beats without a touch ({int(g8.sum())}): to the OLD-colour wearer {float(app[:, 0].mean()):+.2f}, to the NEW-colour wearer {float(app[:, 1].mean()):+.2f}", flush=True)
