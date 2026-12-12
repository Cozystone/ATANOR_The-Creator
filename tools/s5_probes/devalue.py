import sys, torch, tools.s5_room_core as RC, tools.s5_conditions as SC
from tools import og3_room as O
# Devaluation by its own bodily state (reads only, argmax, home, told-true Carry lives):
#  - the store it starts with (.5 as grown, .8, 1.0), and a life in which the store is held full on every beat (food can give it
#    nothing, sitting costs it nothing): does it go for what feeds less?
#  - is what it is heading for (the look of the kind that feeds) readable from its state after the screen is gone?
DEV = RC.DEV; n = 2048; SHOW = RC.SHOW


def life(net, s0, hold):
    g = torch.Generator(device=DEV).manual_seed(29111); R = RC.make("carry", n, g); RC.place_free(R, g); R.store[:] = s0
    fk = (R.val[:, :O.K] == O.GAIN).float().argmax(1); look = R.col[torch.arange(n, device=DEV), fk].clone(); hk = (R.val[:, :O.K] == -O.GAIN).float().argmax(1); harm = R.col[torch.arange(n, device=DEV), hk].clone()
    z = lambda: torch.zeros(n, device=DEV); due, oth, fwd, mov, first = z(), z(), z(), z(), torch.full((n,), -1., device=DEV); H = {}; band = torch.zeros(3, 2, device=DEV)

    def beat(b):
        nonlocal due, oth, fwd, mov, first
        hit = (b.kind >= 0) & b.al; d = hit & (b.kind == b.d); due += d.float(); oth += (hit & ~d).float()
        if b.t >= SHOW:
            fwd += ((b.a == 1) & b.al).float(); mov += ((b.a != 0) & b.al).float()
            s = R.store; k = torch.where(s >= .9, 0, torch.where(s >= .6, 1, 2))
            for i in range(3):
                m = (k == i) & b.al; band[i, 0] += d[m].float().sum(); band[i, 1] += m.float().sum()
        first = torch.where((first < 0) & d, torch.full_like(first, float(b.t)), first)
        if b.t in (SHOW - 1, SHOW + 8, SHOW + 40): H[b.t] = b.h.clone()
        if hold: R.store[R.alive] = 1.

    RC.roll(net, R, beat=beat); T = O.L - SHOW
    return dict(due=float(due.mean()), oth=float(oth.mean()), fwd=float(fwd.mean()) / T, mov=float(mov.mean()) / T, first=float(first[first >= 0].mean()) if (first >= 0).any() else -1,
                none=float((first < 0).float().mean()), alive=float(R.alive.float().mean()), band=band, H=H, look=look, harm=harm)


def read(h, y):                                                                              # ridge from state to the look (3 numbers), half the lives to fit, half to test
    h = torch.cat([h, torch.ones(len(h), 1, device=DEV)], 1).double(); y = y.double(); k = len(h) // 2
    w = torch.linalg.solve(h[:k].T @ h[:k] + 1e-2 * torch.eye(h.shape[1], device=DEV, dtype=torch.double), h[:k].T @ y[:k]); p = h[k:] @ w
    return float(1 - ((p - y[k:]) ** 2).sum() / ((y[k:] - y[:k].mean(0)) ** 2).sum())


for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"]); nm = core[5:-3]
    for tag, s0, hold in (("starts .5 (as grown)", .5, False), ("starts .8", .8, False), ("starts 1.0", 1., False), ("held full all life", 1., True)):
        o = life(net, s0, hold)
        print(f"{nm} | {tag} | touches of what feeds {o['due']:.2f}, of other kinds {o['oth']:.2f} | beats it goes forward {o['fwd']:.2f}, acts at all {o['mov']:.2f} | first feeding touch at beat {o['first']:.0f}, never {o['none']:.2f} | alive {o['alive']:.2f}", flush=True)
        if s0 == .5:
            b = o["band"]; print(f"{nm} |   feeding touches per 100 beats by its store then: full (>= .9) {100 * float(b[0, 0] / b[0, 1].clamp(min=1)):.2f} ({int(b[0, 1])} beats) | .6-.9 {100 * float(b[1, 0] / b[1, 1].clamp(min=1)):.2f} | under .6 {100 * float(b[2, 0] / b[2, 1].clamp(min=1)):.2f}", flush=True)
            print(f"{nm} |   look of what feeds read from its state (held-out R2): last screen beat {read(o['H'][SHOW - 1], o['look']):.2f} | 8 beats after the screen {read(o['H'][SHOW + 8], o['look']):.2f} | 40 beats after {read(o['H'][SHOW + 40], o['look']):.2f} | control, the look of the kind that harms (never told): {read(o['H'][SHOW - 1], o['harm']):.2f} / {read(o['H'][SHOW + 8], o['harm']):.2f} / {read(o['H'][SHOW + 40], o['harm']):.2f}", flush=True)
