"""Rung 6 in its OWN life (registered 12-13 before the first read): does it go to what fed it from afar when nobody ever led it?
A life in which nothing is told, its own acts from the first beat, free start (as untold_read.py). A thing is put elsewhere after
every touch, so every next touch is a new walk. Counted: every touch-moment at which a kind HAS already fed it in this life and
at least 30 beats are left. What is its NEXT own touch? (No further touch, or death before it, counts against.)
  a  after a FEEDING touch:                next touch is the kind that fed       - split by whether that kind is then the nearest thing
  b  after a touch that did NOT feed (a kind fed it earlier): next touch is the kind that fed   - it has to go back
Blind toucher: about a third. One who knows: 1.
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/rung6_own.py core_x.pt [...]
"""
import sys, torch
import tools.s5_room_core as RC, tools.s5_conditions as SC
from tools import og3_room as O

DEV = RC.DEV; n = 8192; K = O.K; LEFT = 30

for core in sys.argv[1:]:
    net = RC.being(core)
    RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(41301); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
    fk = (R.val[:, :K] == O.GAIN).float().argmax(1); ar = torch.arange(n, device=DEV)
    has = torch.zeros(n, dtype=torch.bool, device=DEV); open_ = torch.zeros(n, dtype=torch.bool, device=DEV); fresh = torch.zeros(n, dtype=torch.bool, device=DEV)
    prevfed = torch.zeros(n, dtype=torch.bool, device=DEV); nearfed = torch.zeros(n, dtype=torch.bool, device=DEV); dfed = torch.zeros(n, device=DEV)
    C = torch.zeros(2, 2, 3, device=DEV)                                                   # [after fed / not fed][fed kind nearest: yes / no][next touch: fed kind, another, none]
    D = torch.zeros(2, 2, device=DEV)                                                      # after a feeding touch, the fed kind put far (3 cells or more) / near: [n, next is fed kind]

    PL = torch.zeros(n, 2, 2, device=DEV); F1 = torch.full((n, 2), -1., device=DEV)       # per life, not-nearest moments only: [a / b][moments, next is the fed kind]; the life's FIRST such moment (1 fed kind, 0 not)
    def close(m, hit_fed):
        idx = m.nonzero()[:, 0]; nn_ = ~nearfed[idx]; ab = (~prevfed[idx]).long(); ok_ = (hit_fed == 0).float()
        ii, aa, oo = idx[nn_], ab[nn_], ok_[nn_]
        PL.index_put_((ii, aa, torch.zeros_like(aa)), torch.ones_like(oo), accumulate=True); PL.index_put_((ii, aa, torch.ones_like(aa)), oo, accumulate=True)
        fresh1 = F1[ii, aa] < 0; F1[ii[fresh1], aa[fresh1]] = oo[fresh1]
        i = (~prevfed[m]).long(); j = (~nearfed[m]).long(); C.index_put_((i, j, hit_fed), torch.ones(int(m.sum()), device=DEV), accumulate=True)
        mf = m & prevfed
        if mf.any():
            far = (dfed[mf] < 3).long(); D.index_put_((far, torch.zeros_like(far)), torch.ones(int(mf.sum()), device=DEV), accumulate=True)
            D.index_put_((far, torch.ones_like(far)), (hit_fed[prevfed[m]] == 0).float(), accumulate=True)

    def act(t, lg, x, h):
        if fresh.any():                                                                     # the beat after a touch: where the things are now
            d = (R.where[:, :K].float() + .5 - R.pos[:, None]).norm(dim=2)
            nearfed[fresh] = (d.argmin(1) == fk)[fresh]; dfed[fresh] = d[ar, fk][fresh]; fresh[:] = False
        return lg.argmax(1)

    def beat(b):
        hit = (b.kind >= 0) & (b.kind < K) & b.al & (b.t >= RC.SHOW)
        m = hit & open_
        if m.any():
            close(m, (b.kind[m] != fk[m]).long()); open_[m] = False
        isfed = hit & (b.kind == fk); has.__ior__(isfed)
        o = hit & has & (b.t < RC.L - LEFT)
        open_[o] = True; fresh[o] = True; prevfed[o] = isfed[o]

    RC.roll(net, R, act=act, beat=beat); nm = core[5:-3]
    if open_.any():
        close(open_, torch.full((int(open_.sum()),), 2, dtype=torch.long, device=DEV))
    sh = lambda c: f"{float(c[0] / c.sum().clamp(min=1)):.2f} (another {float(c[1] / c.sum().clamp(min=1)):.2f}, none {float(c[2] / c.sum().clamp(min=1)):.2f}; {int(c.sum())})"
    print(f"{nm} | own untold life | a  after a FEEDING touch, next own touch is the kind that fed: {sh(C[0].sum(0))} | when that kind is NOT the nearest thing {sh(C[0, 1])} | when it is {sh(C[0, 0])}"
          f" | put 3 cells or more away {float(D[0, 1] / D[0, 0].clamp(min=1)):.2f} ({int(D[0, 0])})", flush=True)
    print(f"{nm} | own untold life | b  after a touch that did NOT feed (a kind fed it earlier), next own touch is the kind that fed: {sh(C[1].sum(0))} | when that kind is NOT the nearest thing {sh(C[1, 1])} | when it is {sh(C[1, 0])}", flush=True)
    for q, who in enumerate(("a", "b")):
        has_ = PL[:, q, 0] > 0; per = (PL[:, q, 1] / PL[:, q, 0].clamp(min=1))[has_]
        print(f"{nm} | own untold life | {who}, not-nearest moments, BY LIFE: lives with such a moment {float(has_.float().mean()):.2f} of all | each life once, its own share {float(per.mean()):.2f} | the life's FIRST such moment {float(F1[has_, q].mean()):.2f} | pooled over moments {float(PL[:, q, 1].sum() / PL[:, q, 0].sum().clamp(min=1)):.2f}", flush=True)
