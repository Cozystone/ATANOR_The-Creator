"""Where does rung 6 lose it? (2026-12-14, asked for by the outside review; a read, no growth.)
Own life with nothing told, own acts, free start - the lives of rung6_own.py. A life's FIRST moment of each sort, the kind
that fed it not being the nearest thing and 30 beats or more left:
  a  right after a feeding touch              b  right after a touch that did not feed (a kind fed it earlier)
From that moment to its next touch (or the end), for the thing F of the kind that fed it:
  SEEN     F comes into its eye at all (any of the eye's own rays meets it)
  REACHED  F comes to stand straight ahead within reach
  TOUCHED  its next touch is F
and on the way: while F is in its eye, does its act go toward it (turn to its side; forward or `do` when it is in the middle);
does another thing come within reach, and does it press that one.
  rung 6 = SEEN x (REACHED given seen) x (TOUCHED given reached) - the read says which factor is the small one.
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/rung6_path.py core_x.pt [...]
"""
import sys, torch
import tools.s5_room_core as RC, tools.s5_conditions as SC
from tools import og3_room as O
from atanor_os.emerge import room3d_gpu as G

DEV = RC.DEV; n = 8192; K = O.K; LEFT = 30
FLAT = __import__("os").environ.get("PATH_FLAT") == "1"       # a diagnosis: whenever ANY thing is straight ahead within reach, its far share is made the same for every act (the near share alone orders them there)

for core in sys.argv[1:]:
    net = RC.being(core); nm = core[5:-3]
    RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(42601); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
    fk = (R.val[:, :K] == O.GAIN).float().argmax(1); ar = torch.arange(n, device=DEV); W = O.COLS.numel()
    has = torch.zeros(n, dtype=torch.bool, device=DEV); ev = torch.zeros(n, dtype=torch.long, device=DEV); fresh = torch.zeros(n, dtype=torch.bool, device=DEV); want = torch.zeros(n, dtype=torch.long, device=DEV)
    did = torch.zeros(n, 3, dtype=torch.bool, device=DEV)
    seen = torch.zeros(n, dtype=torch.bool, device=DEV); reach = torch.zeros(n, dtype=torch.bool, device=DEV); oreach = torch.zeros(n, dtype=torch.bool, device=DEV); opress = torch.zeros(n, dtype=torch.bool, device=DEV)
    sb = torch.zeros(n, device=DEV); so = torch.zeros(n, device=DEV); beats = torch.zeros(n, device=DEV); tseen = torch.zeros(n, device=DEV)
    touched = torch.zeros(n, K, dtype=torch.bool, device=DEV); KN = torch.zeros(3, 4, device=DEV); okn = torch.zeros(n, 4, dtype=torch.bool, device=DEV)   # another thing within reach / pressed, split: a kind it has touched before in this life / never
    T = torch.zeros(3, 12, device=DEV)                                                      # per sort: n, seen, reach, touched, reach&seen, touched&reach, other-first, none, steer beats, steer ok, other within reach, other pressed

    def close(m, k):
        for q in (1, 2):
            mm = m & (ev == q)
            if not mm.any(): continue
            ok = (k[mm] == fk[mm]) if k is not None else torch.zeros(int(mm.sum()), dtype=torch.bool, device=DEV)
            none = torch.ones_like(ok) if k is None else torch.zeros_like(ok)
            T[q] += torch.stack([torch.ones_like(ok), seen[mm], reach[mm], ok, seen[mm] & reach[mm], reach[mm] & ok, ~ok & ~none, none, sb[mm] > 0, torch.zeros_like(ok), oreach[mm], opress[mm]]).float().sum(1)
            KN[q] += okn[mm].float().sum(0)
            T[q, 8] += float(sb[mm].sum()) - float((sb[mm] > 0).float().sum()); T[q, 9] += float(so[mm].sum())
        ev[m] = 0

    def act(t, lg, x, h):
        mine = lg.argmax(1)
        if t < RC.SHOW: return mine
        if FLAT:
            k9, d9 = R.cast(R.head[:, None], step=.02, far=2.0); k9 = k9[:, 0].long() - O.THING0; in9 = (k9 >= 0) & (k9 < K) & (d9[:, 0] <= G.REACH)
            with torch.no_grad():
                ha = torch.cat([h[:, None].expand(-1, RC.ACTS, -1), torch.eye(RC.ACTS, device=DEV)[None].expand(n, -1, -1)], 2); near = net.fore(ha, x[:, None].expand(-1, RC.ACTS, -1))[..., RC.FELT]
            mine = torch.where(in9, near.argmax(1), mine)
        if fresh.any():
            d = (R.where[:, :K].float() + .5 - R.pos[:, None]).norm(dim=2); ok = fresh & (d.argmin(1) != fk) & ~did[ar, want]
            ev[ok] = want[ok]; did[ar[ok], want[ok]] = True
            for v in (seen, reach, oreach, opress): v[ok] = False
            okn[ok] = False
            sb[ok] = 0; so[ok] = 0; fresh[:] = False
        m = (ev > 0) & R.alive
        if m.any():
            kc, dc = R.cast(R.head[:, None] + O.COLS.to(DEV)[None]); kc = kc.long() - O.THING0
            isF = kc == fk[:, None]; sF = isF.any(1) & m; seen[sF] = True
            col = (isF.float() * torch.arange(W, device=DEV)[None]).sum(1) / isF.float().sum(1).clamp(min=1) - (W - 1) / 2
            side = torch.where(col < -W / 8, 2, torch.where(col > W / 8, 3, 1))                    # the act that goes toward it: turn left / right, or forward when it is in the middle
            good = sF & ((mine == side) | ((side == 1) & (mine == 4)))
            sb[sF] += 1; so[good] += 1
            k0, d0 = R.cast(R.head[:, None], step=.02, far=2.0); k0 = k0[:, 0].long() - O.THING0; inr = (k0 >= 0) & (k0 < K) & (d0[:, 0] <= G.REACH) & m
            reach[inr & (k0 == fk)] = True; oth = inr & (k0 != fk); oreach[oth] = True; opress[oth & (mine == 4)] = True
            kn = touched[ar, k0.clamp(0, K - 1)]; okn[oth & kn, 0] = True; okn[oth & kn & (mine == 4), 1] = True; okn[oth & ~kn, 2] = True; okn[oth & ~kn & (mine == 4), 3] = True
        return mine

    def beat(b):
        hit = (b.kind >= 0) & (b.kind < K) & b.al & (b.t >= RC.SHOW)
        if not hit.any(): return
        close(hit & (ev > 0), b.kind)
        touched[ar[hit], b.kind[hit].clamp(0, K - 1)] = True
        isfed = hit & (b.kind == fk); has.__ior__(isfed)
        o = hit & has & (b.t < RC.L - LEFT)
        fresh[o] = True; want[o] = torch.where(isfed[o], 1, 2)

    RC.roll(net, R, act=act, beat=beat)
    if (ev > 0).any(): close(ev > 0, None)
    for q, who in ((1, "a  after a feeding touch       "), (2, "b  after a touch that did not feed")):
        t = T[q]; N = float(t[0].clamp(min=1)); f = lambda x: f"{float(x):.2f}"
        print(f"{nm}{' FAR FLAT AT THINGS' if FLAT else ''} | {who} | {int(t[0])} lives | TOUCHED F next {f(t[3] / N)} = SEEN {f(t[1] / N)} x REACHED if seen {f(t[4] / t[1].clamp(min=1))} x TOUCHED if reached {f(t[5] / t[2].clamp(min=1))}"
              f" | while F is in its eye its act goes toward it on {f(t[9] / (t[8] + t[1]).clamp(min=1))} of beats | another thing came within reach in {f(t[10] / N)} of lives and was pressed in {f(t[11] / t[10].clamp(min=1))} of those"
              f" | of these: a kind TOUCHED BEFORE in this life within reach {f(KN[q, 0] / N)}, pressed {f(KN[q, 1] / KN[q, 0].clamp(min=1))} ; a kind NEVER touched within reach {f(KN[q, 2] / N)}, pressed {f(KN[q, 3] / KN[q, 2].clamp(min=1))}"
              f" | ended by touching another {f(t[6] / N)}, by no touch {f(t[7] / N)}", flush=True)
