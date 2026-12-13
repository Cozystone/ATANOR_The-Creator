"""E0 (12-16, the outside review's first step for keys that follow the thing; a read, nothing changed, no outcomes).
Before anything has fed or harmed it: is the SAME thing, met again from another side, like itself in what the being has?
Its body is led round the three things twice without ever pressing (so no outcome is felt and nothing is moved). Each time a
thing is straight ahead within reach, that beat is kept: the picture (as its senses give it), its state, and - for a memory
being - the drive of its key. The second round comes to each thing from another thing's place, so from another side.
Read (held to no training at all: likeness only): for each second-round view, which of the three first-round views is it most
like (cosine)? Share of lives in which that is the same thing - a third by chance.
  picture as it is / picture with the life's own mean view taken away / state / state with the mean taken away / key drive (if any)
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/e0_views.py core_x.pt [...]
"""
import sys, torch
import torch.nn.functional as F
import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
from tools import og3_room as O

DEV = RC.DEV; n = 4096; K = O.K

for core in sys.argv[1:]:
    net = RC.being(core); nm = core[5:-3]; mem = hasattr(net, "wk")
    RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(42301); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
    st = dict(g=torch.Generator(device=DEV).manual_seed(42302)); gp = torch.Generator(device=DEV).manual_seed(42303); ar = torch.arange(n, device=DEV)
    order = torch.stack([torch.randperm(K, generator=gp, device=DEV) for _ in range(n)])                     # each life its own order of the three things
    step = torch.zeros(n, dtype=torch.long, device=DEV)                                                     # 0..5: which visit it is on
    P = torch.zeros(n, 2, K, RC.NPIC, device=DEV); H = torch.zeros(n, 2, K, net.hid, device=DEV); Z = torch.zeros(n, 2, K, 32, device=DEV); got = torch.zeros(n, 2, K, dtype=torch.bool, device=DEV)
    hp = [torch.zeros(n, net.hid, device=DEV)]

    def act(t, lg, x, h):
        if t < RC.SHOW:
            hp[0] = h; return torch.zeros(n, dtype=torch.long, device=DEV)
        live = (step < 2 * K) & R.alive; tgt = order[ar, step.clamp(max=2 * K - 1) % K]
        a = S5.seek(R, tgt, st); at = live & (a == 4)
        if at.any():
            i = ar[at]; r_ = (step[at] // K); k_ = tgt[at]
            P[i, r_, k_] = x[at, :RC.NPIC]; H[i, r_, k_] = h[at]; got[i, r_, k_] = True
            if mem:
                with torch.no_grad():
                    z = net.wk(torch.cat([x, hp[0]], 1)); z = z - net.km if hasattr(net, "km") else z
                Z[i, r_, k_] = z[at]
            step[at] += 1
        hp[0] = h
        return torch.where(at | ~live, torch.zeros_like(a), a)                                              # never presses: stands a beat, then goes on to the next thing

    RC.roll(net, R, act=act)
    ok = got.all(2).all(1); N = int(ok.sum())

    def score(V, centre):
        v = V[ok]
        if centre: v = v - v.mean((1, 2), keepdim=True)
        a = F.normalize(v[:, 1], dim=2); b = F.normalize(v[:, 0], dim=2); c = torch.einsum("nik,njk->nij", a, b)       # second-round view i against first-round view j
        hitr = float((c.argmax(2) == torch.arange(K, device=DEV)[None]).float().mean())
        same = float(c.diagonal(dim1=1, dim2=2).mean()); diff = float((c.sum((1, 2)) - c.diagonal(dim1=1, dim2=2).sum(1)).mean() / (K * (K - 1)))
        return f"{hitr:.2f} (like the same thing {same:+.2f}, another {diff:+.2f})"

    line = f"{nm} | {N} lives with all six views, no outcome ever felt | the same thing found again (a third by chance): picture {score(P, False)} | picture, life's mean taken away {score(P, True)} | state {score(H, False)} | state, mean away {score(H, True)}"
    if mem: line += f" | key drive {score(Z, False)} | key drive, mean away {score(Z, True)}"
    print(line, flush=True)
