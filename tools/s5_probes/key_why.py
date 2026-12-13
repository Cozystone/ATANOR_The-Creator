"""Why do the room's keys not part the kinds? (12-15, a read on a memory being; S5_AM=3.)
The body is led from thing to thing and presses. At every press: the drive of the key z = Wk [senses, state before] (before it
is made unit length), the kind pressed, and how far the thing was. Then, within a life:
  likeness of two keys as they are            same kind / different kinds        (key_read.py's number)
  the same after the mean drive over all presses is taken away                   (is the kind in there, under one common direction?)
  how much of the drive IS that common direction (its length against the mean length of a drive)
  a linear read of the kind from the key drive against one from the senses alone (held-out lives; 3 kinds drawn anew every life,
  so "kind" is read as the ROLE: fed / harmed / nothing - what a touch gave is in the state by then - chance .33)
  S5_AM=3 S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/key_why.py core_x.pt [...]
"""
import sys, torch
import torch.nn.functional as F
import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
from tools import og3_room as O

DEV = RC.DEV; n = 2048; K = O.K; M = 6

for core in sys.argv[1:]:
    net = RC.being(core); nm = core[5:-3]
    RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(41901); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
    og = torch.Generator(device=DEV).manual_seed(41902); st = dict(g=og); ar = torch.arange(n, device=DEV)
    need = torch.ones(n, dtype=torch.bool, device=DEV); tgt = torch.zeros(n, dtype=torch.long, device=DEV); hp = [torch.zeros(n, net.hid, device=DEV)]
    Z = torch.zeros(n, M, 32, device=DEV); KD = torch.full((n, M), -1, dtype=torch.long, device=DEV); cnt = torch.zeros(n, dtype=torch.long, device=DEV)
    fk = (R.val[:, :K] == O.GAIN).float().argmax(1); hk = (R.val[:, :K] < 0).float().argmax(1)
    pend = [None]

    def act(t, lg, x, h):
        global tgt, need
        tgt = torch.where(need, torch.randint(0, K, (n,), generator=og, device=DEV), tgt); need = torch.zeros_like(need)
        a = S5.seek(R, tgt, st); a = torch.zeros_like(a) if t < RC.SHOW else a
        with torch.no_grad():
            pend[0] = net.wk(torch.cat([x, hp[0]], 1))
            if hasattr(net, "km"): pend[0] = pend[0] - net.km                          # a being grown with S5_AMC: the key is formed from the drive minus its slow mean                                      # the drive of the key at this beat (the thing is before it when it presses)
        hp[0] = h
        return a

    def beat(b):
        global need
        hit = (b.kind >= 0) & (b.kind < K) & b.al; need |= (b.kind >= 0)
        m = hit & (cnt < M); i = ar[m]
        Z[i, cnt[i]] = pend[0][i]; KD[i, cnt[i]] = b.kind[i].clamp(0, K - 1); cnt[i] += 1

    RC.roll(net, R, act=act, beat=beat)
    ok = KD >= 0; zs = Z[ok]; mu = zs.mean(0)

    def like(zz):
        u = F.normalize(zz, dim=2); c = torch.einsum("nik,njk->nij", u, u)
        pair = ok[:, :, None] & ok[:, None, :] & ~torch.eye(M, dtype=torch.bool, device=DEV)[None]
        same = pair & (KD[:, :, None] == KD[:, None, :]); diff = pair & (KD[:, :, None] != KD[:, None, :])
        return float(c[same].mean()), float(c[diff].mean())

    a_, b_ = like(Z), like(Z - mu)
    role = torch.where(KD == fk[:, None], 0, torch.where(KD == hk[:, None], 1, 2))
    tr = (ar < n // 2)[:, None].expand(-1, M) & ok; te = (ar >= n // 2)[:, None].expand(-1, M) & ok

    def fit(X):
        torch.manual_seed(0); lin = torch.nn.Linear(X.shape[-1], 3).to(DEV); op = torch.optim.Adam(lin.parameters(), 1e-2, weight_decay=1e-4)
        mu_, sd_ = X[tr].mean(0), X[tr].std(0).clamp(min=1e-4)
        with torch.enable_grad():
            for _ in range(500):
                op.zero_grad(); F.cross_entropy(lin((X[tr] - mu_) / sd_), role[tr]).backward(); op.step()
        with torch.no_grad():
            return float((lin((X[te] - mu_) / sd_).argmax(1) == role[te]).float().mean())

    print(f"{nm} | {int(ok.sum())} presses | likeness of two keys in a life, as they are: same kind {a_[0]:+.2f}, different kinds {a_[1]:+.2f}"
          f" | with the common drive taken away: same kind {b_[0]:+.2f}, different kinds {b_[1]:+.2f}"
          f" | the common drive is {float(mu.norm() / zs.norm(dim=1).mean()):.2f} of a drive's length"
          f" | what the touched thing gives (fed / harmed / nothing) read from the key drive (linear, held-out lives; a third by chance) {fit(Z):.2f}", flush=True)
