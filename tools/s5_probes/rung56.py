"""Rungs 5 and 6 (registered 12-13): does it CHOOSE by what a thing did to it, and does it GO to it from afar?
No growth; a saved being. As reunion.py: the body is led to the kind that FEEDS and touches it, then to the kind that HARMS
and touches it, then stands `gap` beats. Colours are drawn anew per life; a thing is put elsewhere after every touch.
Then, by a coin per life:
  arm 5 (choice at the thing): the body is led before one of the two again (the fed one in half of these lives). At the beat
        the script would press, the act is the being's OWN (its highest sum, as in growth). Rung 5 = share of lives in which
        its own act is `do` before what fed it MINUS that share before what harmed it  (bar .50; 1 = presses only what fed it).
  arm 6 (from afar): the body is let go where it stands; every act from then on is its own. Rung 6 = share of ALL these lives
        whose first own touch is the kind that fed it (bar .70; lives with no touch or a death count against it).
        With three kinds alike a blind toucher gets about a third.
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/rung56.py core_x.pt [...]
"""
import sys, torch
import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
from tools import og3_room as O

DEV = RC.DEV; n = 8192; K = O.K

for core in sys.argv[1:]:
    net = RC.being(core)
    for gap in (8, 24):
        RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(40801 + gap); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
        st = dict(g=torch.Generator(device=DEV).manual_seed(40802)); gp = torch.Generator(device=DEV).manual_seed(40803)
        fk = (R.val[:, :K] == O.GAIN).float().argmax(1); hk = (R.val[:, :K] < 0).float().argmax(1)
        again_fed = torch.rand(n, generator=gp, device=DEV) < .5; arm6 = torch.rand(n, generator=gp, device=DEV) < .5
        ph = torch.zeros(n, dtype=torch.long, device=DEV); wait = torch.zeros(n, dtype=torch.long, device=DEV)
        own_do = torch.zeros(n, dtype=torch.bool, device=DEV); own_act = torch.full((n,), -1, dtype=torch.long, device=DEV); done5 = torch.zeros(n, dtype=torch.bool, device=DEV)
        freed = torch.zeros(n, dtype=torch.bool, device=DEV); first = torch.full((n,), -1, dtype=torch.long, device=DEV); tfree = torch.zeros(n, device=DEV); tfirst = torch.zeros(n, device=DEV)
        now = torch.zeros(n, dtype=torch.bool, device=DEV)

        def act(t, lg, x, h):
            global now
            if t < RC.SHOW: return torch.zeros(n, dtype=torch.long, device=DEV)
            go = (ph == 3) & arm6 & R.alive; ph[go] = 5; freed[go] = True; tfree[go] = float(t)            # arm 6: let go at the end of the standing
            tgt = torch.where(ph == 0, fk, torch.where(ph == 1, hk, torch.where(again_fed, fk, hk))); a = S5.seek(R, tgt, st)
            a = torch.where((ph == 2) | (ph == 4), torch.zeros_like(a), a)
            mine = lg.argmax(1)
            now = (ph == 3) & (a == 4) & R.alive                                                        # arm 5: before the thing, the script would press - the act is its own
            own_act[now] = mine[now]; own_do[now] = (mine == 4)[now]; done5[now] = True
            a = torch.where(now | (ph == 5), mine, a)
            return a

        def beat(b):
            hit = (b.kind >= 0) & (b.kind < K) & b.al
            ph[now] = 4
            m6 = (ph == 5) & hit & (first < 0); first[m6] = b.kind[m6]; tfirst[m6] = float(b.t)
            m0 = (ph == 0) & hit & (b.kind == fk); ph[m0] = 1
            m1 = (ph == 1) & hit & (b.kind == hk) & ~m0; ph[m1] = 2; wait[m1] = gap
            w = (ph == 2) & ~m1; wait[w] -= 1
            ph[(ph == 2) & (wait <= 0)] = 3

        RC.roll(net, R, act=act, beat=beat); nm = core[5:-3]
        f5, h5 = done5 & again_fed, done5 & ~again_fed
        pf, phm = float(own_do[f5].float().mean()), float(own_do[h5].float().mean())
        hist = lambda m: " ".join(f"{float((own_act[m] == i).float().mean()):.2f}" for i in range(RC.ACTS))
        print(f"{nm} | stood {gap} | RUNG 5, its own act before the thing ({int(f5.sum())} / {int(h5.sum())} lives): `do` before what FED it {pf:.2f}, before what HARMED it {phm:.2f} | difference {pf - phm:+.2f}"
              f" | its acts there (stay fwd left right do): fed {hist(f5)} ; harmed {hist(h5)}", flush=True)
        a6 = freed; na = int(a6.sum()); all6 = int(arm6.sum())
        sf = float((first[a6] == fk[a6]).float().mean()); sh = float((first[a6] == hk[a6]).float().mean()); sn = float((first[a6] < 0).float().mean())
        so = 1 - sf - sh - sn; lag = float((tfirst - tfree)[a6 & (first >= 0)].mean())
        print(f"{nm} | stood {gap} | RUNG 6, let go ({na} of {all6} lives of this arm reached the letting go): first own touch is what FED it {sf:.2f}, what HARMED it {sh:.2f}, the third kind {so:.2f}, no touch {sn:.2f}"
              f" | over ALL lives of the arm: fed {sf * na / all6:.2f} | first touch {lag:.0f} beats after being let go", flush=True)
