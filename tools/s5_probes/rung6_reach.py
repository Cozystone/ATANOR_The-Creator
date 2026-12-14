"""Does it get BACK to what fed it, whatever it presses on the way? (2026-12-14; a read for the founder's and the review's
decision on what rung 6 should count - not a registered verdict.)
Own life with nothing told, free start. A life's FIRST feeding touch after which the kind that fed (F) is not the nearest thing
and 50 beats or more are left. From there: how many beats until it touches F AGAIN - other touches on the way are allowed and
counted. (rung6_own.py asks that the very NEXT touch be F; the world charges almost nothing for a press on the way.)
The same for scripts that read world state to walk and know only what touches gave:
  far   goes to what fed it, refuses the rest          far+  goes to what fed it and presses whatever comes within reach
  near  presses whatever is nearest (no memory)
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/rung6_reach.py [scripts] [core_x.pt ...]
"""
import sys, torch
import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
from tools import og3_room as O
from atanor_os.emerge import room3d_gpu as G

DEV = RC.DEV; n = 8192; K = O.K; LEFT = 50


def run(nm, net, mode):
    RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(42701); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
    st = dict(g=torch.Generator(device=DEV).manual_seed(42702)); ar = torch.arange(n, device=DEV)
    fk = (R.val[:, :K] == O.GAIN).float().argmax(1); know = torch.zeros(n, K, dtype=torch.long, device=DEV)
    ev = torch.zeros(n, dtype=torch.long, device=DEV)                                       # 0 not yet, 1 open, 2 closed
    fresh = torch.zeros(n, dtype=torch.bool, device=DEV); t0 = torch.zeros(n, device=DEV); took = torch.full((n,), -1., device=DEV); oth = torch.zeros(n, device=DEV); nextF = torch.zeros(n, dtype=torch.bool, device=DEV); first = torch.ones(n, dtype=torch.bool, device=DEV)

    def act(t, lg, x, h):
        if fresh.any():
            d = (R.where[:, :K].float() + .5 - R.pos[:, None]).norm(dim=2); ok = fresh & (d.argmin(1) != fk) & (ev == 0)
            ev[ok] = 1; t0[ok] = float(t); first[ok] = True; fresh[:] = False
        if net is not None: return lg.argmax(1)
        if t < RC.SHOW: return torch.zeros(n, dtype=torch.long, device=DEV)
        d = (R.where[:, :K].float() + .5 - R.pos[:, None]).norm(dim=2)
        has = (know == 1).any(1); f = (know == 1).float().argmax(1)
        tgt = d.argmin(1) if mode == "near" else torch.where(has, f, (d + 1e3 * (know != 0).float()).argmin(1))
        a = S5.seek(R, tgt, st)
        if mode == "far+":
            k0, d0 = R.cast(R.head[:, None], step=.02, far=2.0); k0 = k0[:, 0].long() - O.THING0
            a = torch.where((k0 >= 0) & (k0 < K) & (d0[:, 0] <= G.REACH), torch.full_like(a, 4), a)
        return a

    def beat(b):
        hit = (b.kind >= 0) & (b.kind < K) & b.al & (b.t >= RC.SHOW)
        if not hit.any(): return
        k = b.kind.clamp(0, K - 1); fed = hit & (b.r > .001); harmed = hit & (b.r < -.012)
        new = hit & (know[ar, k] == 0); know[ar[new], k[new]] = torch.where(fed, 1, torch.where(harmed, 2, 3))[new]
        o = hit & (ev == 1)
        back = o & (k == fk); took[back] = float(b.t) - t0[back]; nextF[back & first] = True; ev[back] = 2
        oth[o & ~back] += 1; first[o] = False
        isfed = hit & (k == fk) & (ev == 0) & (b.t < RC.L - LEFT); fresh[isfed] = True

    RC.roll(net, R, act=act, beat=beat)
    sel = ev > 0; N = int(sel.sum()); tk = took[sel]; f = lambda x: f"{float(x):.2f}"
    print(f"{nm} | {N} lives with such a moment ({f(sel.float().mean())} of all) | touches F again within 20 beats {f(((tk >= 0) & (tk <= 20)).float().mean())}, within 40 {f(((tk >= 0) & (tk <= 40)).float().mean())}, ever {f((tk >= 0).float().mean())}"
          f" | its very next touch is F {f(nextF[sel].float().mean())} | other touches on the way, a life {f(oth[sel].mean())} | beats it took when it did {f(tk[tk >= 0].mean())}", flush=True)


args = sys.argv[1:]
if args and args[0] == "scripts":
    for m in ("far", "far+", "near"): run(f"script: {m:5s}", None, m)
    args = args[1:]
for core in args:
    run(core[5:-3], RC.being(core), None)
