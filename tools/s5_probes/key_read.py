import sys, torch, torch.nn.functional as F, tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
from tools import og3_room as O
# Where does the memory stop? (T0-4C's registered read.) The body is led from thing to thing; at every beat it presses `do`
# before a thing: the key it forms there. Likeness of keys within a life: two touches of the SAME kind against two of DIFFERENT kinds.
# Also: how strongly it writes (s(eta)), the size of the recall's way into the state or the cell, and the recall itself at a reunion.
DEV = RC.DEV; n = 2048; K = O.K
for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(31101); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
    og = torch.Generator(device=DEV).manual_seed(31102); st = dict(g=og); need = torch.ones(n, dtype=torch.bool, device=DEV); tgt = torch.zeros(n, dtype=torch.long, device=DEV)
    hp = [torch.zeros(n, net.hid, device=DEV)]; keys = [[] for _ in range(K)]; kk = torch.zeros(n, K, 4, 32, device=DEV); cnt = torch.zeros(n, K, dtype=torch.long, device=DEV)

    kw = torch.zeros(n, K, 32, device=DEV); has = torch.zeros(n, K, dtype=torch.bool, device=DEV); was = [torch.zeros(n, dtype=torch.bool, device=DEV)]; wk_ = [torch.zeros(n, dtype=torch.long, device=DEV)]; S_ = [0., 0., 0., 0.]

    def act(t, lg, x, h):
        global tgt, need
        tgt = torch.where(need, torch.randint(0, K, (n,), generator=og, device=DEV), tgt); need = torch.zeros_like(need); a = S5.seek(R, tgt, st); return torch.zeros_like(a) if t < RC.SHOW else a

    def beat(b):
        global need
        need |= (b.kind >= 0); hit = (b.kind >= 0) & (b.kind < K) & b.al; ar = torch.arange(n, device=DEV); k_ = b.kind.clamp(0, K - 1)
        with torch.no_grad(): key = F.normalize(net.wk(torch.cat([b.x, hp[0]], 1)), dim=1)
        m = hit & (cnt[ar, k_] < 4); i = m.nonzero()[:, 0]; kk[i, k_[i], cnt[i, k_[i]]] = key[i]; cnt[i, k_[i]] += 1
        w = was[0] & b.al; j = w.nonzero()[:, 0]; kw[j, wk_[0][j]] = key[j]; has[j, wk_[0][j]] = True              # the key of the beat AFTER a touch (what an S5_AM=3 being writes under), kept per kind (the latest)
        if has.any():
            for a_ in range(K):
                m2 = hit & has[:, a_] & ~(w & (wk_[0] == a_)); sim = (key * kw[:, a_]).sum(-1)
                S_[0] += float(sim[m2 & (k_ == a_)].sum()); S_[1] += float((m2 & (k_ == a_)).sum()); S_[2] += float(sim[m2 & (k_ != a_)].sum()); S_[3] += float((m2 & (k_ != a_)).sum())
        was[0] = hit.clone(); wk_[0] = k_.clone()
        hp[0] = b.h.detach().clone()

    RC.roll(net, R, act=act, beat=beat); same = []; diff = []
    for a_ in range(K):
        m = cnt[:, a_] >= 2; same.append((kk[m, a_, 0] * kk[m, a_, 1]).sum(-1))
        for b_ in range(a_ + 1, K):
            m = (cnt[:, a_] >= 1) & (cnt[:, b_] >= 1); diff.append((kk[m, a_, 0] * kk[m, b_, 0]).sum(-1))
    wr = float(net.wr.weight.norm()) if net.cell.weight_ih.shape[1] == RC.NX else float(net.cell.weight_ih[:, RC.NX:].norm())
    print(f"{core[5:-3]} | likeness of two keys in a life: the same kind touched twice {float(torch.cat(same).mean()):+.2f}, two different kinds {float(torch.cat(diff).mean()):+.2f} | it writes with strength {float(torch.sigmoid(net.aeta)):.2f} | size of the recall's way in {wr:.2f} | the key on meeting a thing against the key written after an earlier touch: of the SAME kind {S_[0] / max(S_[1], 1):+.2f}, of ANOTHER kind {S_[2] / max(S_[3], 1):+.2f}", flush=True)
