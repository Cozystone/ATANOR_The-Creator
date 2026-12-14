"""How good is its WALK when nothing has to be remembered from a touch? (2026-12-14, a read; beside rung6_reach.py.)
A told life (Carry: the screen names the kind), free start, its own acts: beats from the room's first beat to its first touch
of the told kind (other touches allowed and counted), against a script that walks there by the map.
If its walk to a NAMED thing is as slow and unsure as its walk back to what FED it, rung 6's shortfall is the walk, not the memory.
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/walk_told.py [script] [core_x.pt ...]
"""
import sys, torch
import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
from tools import og3_room as O

DEV = RC.DEV; n = 8192; K = O.K


def run(nm, net):
    RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(42801); R = RC.make("carry", n, g); RC.place_free(R, g); RC.soften(R, .1)
    st = dict(g=torch.Generator(device=DEV).manual_seed(42802)); due = [None]
    took = torch.full((n,), -1., device=DEV); oth = torch.zeros(n, device=DEV); first = torch.full((n,), -1, dtype=torch.long, device=DEV); d0 = torch.zeros(n, device=DEV)

    def act(t, lg, x, h):
        if t == RC.SHOW:
            due[0] = S5.due_of(R).clone(); d0[:] = (R.where[torch.arange(n, device=DEV), due[0]].float() + .5 - R.pos).norm(dim=1)
        if net is not None: return lg.argmax(1)
        return torch.zeros(n, dtype=torch.long, device=DEV) if t < RC.SHOW else S5.seek(R, due[0], st)

    def beat(b):
        hit = (b.kind >= 0) & (b.kind < K) & b.al & (b.t >= RC.SHOW) & (took < 0)
        if not hit.any(): return
        isd = hit & (b.kind == due[0]); first[hit & (first < 0)] = (b.kind == due[0]).long()[hit & (first < 0)]
        took[isd] = float(b.t - RC.SHOW); oth[hit & ~isd] += 1

    RC.roll(net, R, act=act, beat=beat); f = lambda x: f"{float(x):.2f}"
    print(f"{nm} | told life, {n} lives, the told thing {f(d0.mean())} cells away at the start | touches it within 20 beats {f(((took >= 0) & (took <= 20)).float().mean())}, within 40 {f(((took >= 0) & (took <= 40)).float().mean())}, ever {f((took >= 0).float().mean())}"
          f" | its very first touch is the told kind {f((first == 1).float().mean())} | other touches before, a life {f(oth.mean())} | beats it took when it did {f(took[took >= 0].mean())}", flush=True)


args = sys.argv[1:]
if args and args[0] == "script":
    run("script (by the map)", None); args = args[1:]
for core in args:
    run(core[5:-3], RC.being(core))
