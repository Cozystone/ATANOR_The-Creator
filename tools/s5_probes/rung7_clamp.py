"""Rung 7, the clamp read (12-15, asked for by the outside review; a diagnosis only - never part of growth or of the being).
If what it foretells for the kind that stopped feeding WERE right, would it leave it and go and feed elsewhere?
The lives of rung7_all.py (own untold life; at the second feeding touch OLD stops feeding and NEW feeds). The same lives five
times (same seeds; they are the same until the first intervention). From a changed life's FIRST touch of OLD after the moment
on, at every beat at which OLD is straight ahead within reach, its sums are altered before its act is taken:
  orig  nothing altered
  A     the near share of `do` is set to what a touch that gives nothing really feels like there (the world's own number)
  B     the near share of `do` is set to what it itself foretells, on average, for `do` before a kind that never fed it
  C     the far share is made the same for every act (the order is then the near share's alone)
  D     A and C together
Read over ALL changed lives: its next touch after that first miss (OLD / NEW / HARM / none), feeding touches after the
moment, alive at the end.
  A alone turns it from OLD and it feeds more -> the size of the near rewriting is the bottleneck (a memory may help)
  A turns it from OLD but it only stops touching -> it can refuse, not go elsewhere (rung 6's question)
  A does little, D much -> the far share's order is the bottleneck          D does nothing -> the trouble is before the thing
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/rung7_clamp.py core_x.pt [...]
"""
import sys, torch
import tools.s5_room_core as RC, tools.s5_conditions as SC
from tools import og3_room as O
from atanor_os.emerge import room3d_gpu as G

DEV = RC.DEV; n = 4096; K = O.K; LEFT = 80

for core in sys.argv[1:]:
    net = RC.being(core); nm = core[5:-3]; base = None
    for mode in ("orig", "A", "B", "C", "D"):
        RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(41601); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
        gp = torch.Generator(device=DEV).manual_seed(41603); ar = torch.arange(n, device=DEV)
        old = (R.val[:, :K] == O.GAIN).float().argmax(1); hk = (R.val[:, :K] < 0).float().argmax(1); new = 3 - old - hk; fed0 = old.clone()
        coin = torch.rand(n, generator=gp, device=DEV) < .5
        nf = torch.zeros(n, dtype=torch.long, device=DEV); at = torch.zeros(n, dtype=torch.bool, device=DEV); missed = torch.zeros(n, dtype=torch.bool, device=DEV)
        nxt = torch.full((n,), -1, dtype=torch.long, device=DEV); paid = torch.zeros(n, device=DEV); used = torch.zeros(n, device=DEV)
        st = dict(s=0., c=0.)                                                               # running mean of its near `do` before a kind that never fed it (for B)

        def act(t, lg, x, h):
            if t < RC.SHOW: return lg.argmax(1)
            kc, dc = R.cast(R.head[:, None], step=.02, far=2.0); kc = kc[:, 0].long() - O.THING0; dc = dc[:, 0]
            inr = (kc >= 0) & (kc < K) & (dc <= G.REACH) & R.alive
            with torch.no_grad():
                ha = torch.cat([h[:, None].expand(-1, RC.ACTS, -1), torch.eye(RC.ACTS, device=DEV)[None].expand(n, -1, -1)], 2); near = net.fore(ha, x[:, None].expand(-1, RC.ACTS, -1))[..., RC.FELT].clone()
            far = lg - near
            nv = inr & (kc != fed0) & ~at                                                   # before a kind that has not fed it, in the part of life before any change
            if nv.any():
                st["s"] += float(near[nv, 4].sum()); st["c"] += float(nv.sum())
            m = inr & (kc == old) & missed & coin
            if mode != "orig" and m.any():
                if mode in ("A", "D"):
                    w0 = O.whole(R.store); w1 = O.whole((R.store - O.DRAIN).clamp(0, 1)); near[m, 4] = ((w1 - w0) * 10)[m]
                if mode == "B":
                    near[m, 4] = st["s"] / max(st["c"], 1.)
                if mode in ("C", "D"):
                    far[m] = far[m].mean(1, keepdim=True)
                used[m] += 1
            return (near + far).argmax(1)

        def beat(b):
            hit = (b.kind >= 0) & (b.kind < K) & b.al & (b.t >= RC.SHOW)
            if not hit.any(): return
            k = b.kind.clamp(0, K - 1); fed = hit & (b.r > .001)
            role = torch.where(k == old, 0, torch.where(k == new, 1, 2))
            m2 = hit & at & missed & (nxt < 0); nxt[m2] = role[m2]
            m1 = hit & at & (k == old) & ~missed; missed[m1] = True
            paid[hit & at] += fed[hit & at].float()
            nf[fed & ~at] += 1
            go = fed & ~at & (nf == 2) & (b.t < RC.L - LEFT)
            if go.any():
                at[go] = True; ch = go & coin; i = ar[ch]; R.val[i, old[ch]] = 0.; R.val[i, new[ch]] = O.GAIN

        RC.roll(net, R, act=act, beat=beat)
        sel = at & coin; ms = sel & missed; f = lambda x: f"{float(x):.2f}"
        row = [float((nxt[ms] == 0).float().mean()), float((nxt[ms] == 1).float().mean()), float((nxt[ms] == 2).float().mean()), float((nxt[ms] < 0).float().mean()), float(paid[sel].mean()), float(R.alive[sel].float().mean())]
        base = base or row
        print(f"{nm} | {mode:4s} | {int(sel.sum())} changed lives, {int(ms.sum())} with a first miss | after it the next touch is OLD {row[0]:.2f}, NEW {row[1]:.2f}, HARM {row[2]:.2f}, none {row[3]:.2f}"
              f" | feeding touches after the moment {row[4]:.2f} | alive at end {row[5]:.2f} | beats altered a life {f(used[ms].mean())}"
              f" | against orig: OLD {row[0] - base[0]:+.2f}, NEW {row[1] - base[1]:+.2f}, feeding {row[4] - base[4]:+.2f}", flush=True)
