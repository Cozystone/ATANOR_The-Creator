import sys, torch, tools.s5_room_core as RC, tools.s5_conditions as SC
from tools import og3_room as O
# The devaluation read (devalue.py) with its controls and intervals (reads only, argmax, home, 2,048 told-true Carry lives):
#  touches of what feeds per life, mean and 95% interval over lives, in four lives:
#    as grown (store starts .5) | store held full | store held full BUT its sense of the store held at .5 (its body state hidden from it)
#    | as grown but its sense of the store held at 1.0 (it is told it is full while it is not)
#  the look of what feeds read from its state 8 and 40 beats after the screen (held-out R2), beside:
#    the same read from an UNGROWN net of the same shape run over the same lived senses | the same read with the looks shuffled between lives
#    | the look of the harming kind (never told)
DEV = RC.DEV; n = 2048; SHOW = RC.SHOW


def life(net, s0, hold, sense_store=None, raw=None):
    g = torch.Generator(device=DEV).manual_seed(29111); R = RC.make("carry", n, g); RC.place_free(R, g); R.store[:] = s0
    ar = torch.arange(n, device=DEV); fk = (R.val[:, :O.K] == O.GAIN).float().argmax(1); look = R.col[ar, fk].clone(); hk = (R.val[:, :O.K] == -O.GAIN).float().argmax(1); harm = R.col[ar, hk].clone()
    due = torch.zeros(n, device=DEV); H = {}; H0 = {}; h0 = [torch.zeros(n, net.hid, device=DEV)]; sense0 = net.sense
    if sense_store is not None:
        net.sense = lambda img, felt, store, last: sense0(img, felt, torch.full_like(store, sense_store), last)

    def beat(b):
        nonlocal due
        due += ((b.kind >= 0) & b.al & (b.kind == b.d)).float()
        if raw is not None:
            with torch.no_grad(): h0[0] = raw.cell(b.x, h0[0])
        if b.t in (SHOW + 8, SHOW + 40):
            H[b.t] = b.h.clone(); H0[b.t] = h0[0].clone()
        if hold: R.store[R.alive] = 1.

    RC.roll(net, R, beat=beat); net.sense = sense0
    return due, H, H0, look, harm


def read(h, y):
    h = torch.cat([h, torch.ones(len(h), 1, device=DEV)], 1).double(); y = y.double(); k = len(h) // 2
    w = torch.linalg.solve(h[:k].T @ h[:k] + 1e-2 * torch.eye(h.shape[1], device=DEV, dtype=torch.double), h[:k].T @ y[:k]); p = h[k:] @ w
    return float(1 - ((p - y[k:]) ** 2).sum() / ((y[k:] - y[:k].mean(0)) ** 2).sum())


ci = lambda d: f"{float(d.mean()):.2f} [{float(d.mean() - 1.96 * d.std() / n ** .5):.2f}, {float(d.mean() + 1.96 * d.std() / n ** .5):.2f}]"
for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"]); nm = core[5:-3]; torch.manual_seed(7); raw = RC.RoomCore(net.hid).to(DEV).eval()
    d0, H, H0, look, harm = life(net, .5, False, raw=raw); d1 = life(net, 1., True)[0]; d2 = life(net, 1., True, sense_store=.5)[0]; d3 = life(net, .5, False, sense_store=1.)[0]
    print(f"{nm} | feeding touches a life: as grown {ci(d0)} | store held full {ci(d1)} | held full, its sense of the store kept at .5 {ci(d2)} | as grown, its sense of the store kept at 1.0 {ci(d3)}", flush=True)
    pm = torch.randperm(n, generator=torch.Generator().manual_seed(3)).to(DEV)
    print(f"{nm} |   look of what feeds from its state, R2 at 8 / 40 beats after the screen: {read(H[SHOW + 8], look):.2f} / {read(H[SHOW + 40], look):.2f} | ungrown net over the same senses {read(H0[SHOW + 8], look):.2f} / {read(H0[SHOW + 40], look):.2f} | looks shuffled {read(H[SHOW + 8], look[pm]):.2f} / {read(H[SHOW + 40], look[pm]):.2f} | harming kind {read(H[SHOW + 8], harm):.2f} / {read(H[SHOW + 40], harm):.2f}", flush=True)
