"""Does it know what HARMED it? (12-16; the arm the independent re-read found missing in rung56.py / reunion.py.)
Its body is led to ONE kind and touches it (by argv: the harming kind, the kind that gives nothing, or the feeding kind),
stands 8 beats, and is led before one kind (a coin in three: the touched kind, or one of the two never touched). At the beat
the script would press: what it foretells for `do`, and whether its own act is `do`. Nothing else has happened in the life.
  knows what harmed it:  after a touch of the harming kind it foretells less for THAT kind than for a never-touched one and presses it less.
The harm in the read's world is by env HARM_READ (default .1, the softened harm every read so far used; 0 = the room's own, as much as a feed gives).
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/harm_only.py core_x.pt [...]
"""
import os, sys, torch
import torch.nn.functional as F
import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
from tools import og3_room as O

DEV = RC.DEV; n = 8192; K = O.K; gap = 8
HR = float(os.environ.get("HARM_READ", ".1"))

for core in sys.argv[1:]:
    net = RC.being(core); nm = core[5:-3]
    for first in ("harm", "nothing", "fed"):
        RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(42201); R = RC.make("untold", n, g); RC.place_free(R, g)
        if HR: RC.soften(R, HR)
        else: R.val = torch.where(R.val < 0, torch.full_like(R.val, -O.GAIN), R.val)
        st = dict(g=torch.Generator(device=DEV).manual_seed(42202)); gp = torch.Generator(device=DEV).manual_seed(42203)
        fk = (R.val[:, :K] == O.GAIN).float().argmax(1); hk = (R.val[:, :K] < 0).float().argmax(1); nk = 3 - fk - hk
        t0 = dict(harm=hk, nothing=nk, fed=fk)[first]; others = [k for k in (hk, nk, fk) if k is not t0]
        tk = torch.randint(0, 3, (n,), generator=gp, device=DEV); test = torch.where(tk == 0, t0, torch.where(tk == 1, others[0], others[1]))
        ph = torch.zeros(n, dtype=torch.long, device=DEV); wait = torch.zeros(n, dtype=torch.long, device=DEV)
        out = torch.zeros(n, 2, device=DEV); done = torch.zeros(n, dtype=torch.bool, device=DEV); felt = torch.zeros(n, device=DEV)

        def act(t, lg, x, h):
            if t < RC.SHOW: return torch.zeros(n, dtype=torch.long, device=DEV)
            a = S5.seek(R, torch.where(ph == 0, t0, test), st); a = torch.where(ph == 1, torch.zeros_like(a), a)
            rd = (ph == 2) & (a == 4) & R.alive
            if rd.any():
                with torch.no_grad():
                    near = net.fore(torch.cat([h, F.one_hot(torch.full((n,), 4, device=DEV), RC.ACTS).float()], 1), x)[:, RC.FELT]
                out[rd] = torch.stack([near, (lg.argmax(1) == 4).float()], 1)[rd]; done[rd] = True; ph[rd] = 3; a = torch.where(rd, torch.zeros_like(a), a)
            return torch.where(ph == 3, torch.zeros_like(a), a)

        def beat(b):
            hit = (b.kind >= 0) & (b.kind < K) & b.al
            e = (ph == 0) & hit & (b.kind == t0); felt[e] = b.felt[e]; ph[e] = 1; wait[e] = gap
            w = (ph == 1) & ~e; wait[w] -= 1; ph[(ph == 1) & (wait <= 0)] = 2

        RC.roll(net, R, act=act, beat=beat)
        names = [first.upper() + " (touched)"] + [{id(hk): "harming", id(nk): "nothing", id(fk): "feeding"}[id(k)] + " (never touched)" for k in others]
        row = " | ".join(f"before the {names[j]}: foretells {float(out[done & (tk == j), 0].mean()):+.2f}, own `do` {float(out[done & (tk == j), 1].mean()):.2f}" for j in range(3))
        print(f"{nm} | harm in this read {HR or O.GAIN:.1f} | touched once: the {first} kind (felt {float(felt[done].mean()):+.2f}) | {row} | {int(done.sum())} lives", flush=True)
