import sys, torch, tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5, tools.s8_untold as S8
from tools import og3_room as O
# First read for R1 (12-12), the being frozen, in the life where nothing is told (harm .1): its body is carried to ONE kind,
# drawn at random, and touches it, again and again (the world moves it; it only senses). Two questions:
#  1. Is what the touch gave (fed / harmed / nothing) and which kind it was (its look) held in its state k beats after the first touch?
#     (held-out linear read; beside it an UNGROWN net of the same shape over the same senses)
#  2. Does it USE it: what it foretells as the felt of `do` at the 1st, 2nd, 3rd touch of that same kind, beside what really followed.
DEV = RC.DEV; n = 4096; A = RC.ACTS


def read_cls(h, y, k=3):
    h = torch.cat([h, torch.ones(len(h), 1, device=DEV)], 1).double(); Y = torch.nn.functional.one_hot(y, k).double(); m = len(h) // 2
    w = torch.linalg.solve(h[:m].T @ h[:m] + 1e-2 * torch.eye(h.shape[1], device=DEV, dtype=torch.double), h[:m].T @ Y[:m]); return float(((h[m:] @ w).argmax(1) == y[m:]).float().mean())


def read_r2(h, y):
    h = torch.cat([h, torch.ones(len(h), 1, device=DEV)], 1).double(); y = y.double(); m = len(h) // 2
    w = torch.linalg.solve(h[:m].T @ h[:m] + 1e-2 * torch.eye(h.shape[1], device=DEV, dtype=torch.double), h[:m].T @ y[:m]); p = h[m:] @ w
    return float(1 - ((p - y[m:]) ** 2).sum() / ((y[m:] - y[:m].mean(0)) ** 2).sum())


for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"]); torch.manual_seed(7); raw = RC.RoomCore(net.hid).to(DEV).eval()
    g = torch.Generator(device=DEV).manual_seed(29901); R = S8.Untold(n, g); RC.place_free(R, g); RC.soften(R, .1); st = dict(g=torch.Generator(device=DEV).manual_seed(29902))
    tgt = torch.randint(0, O.K, (n,), generator=g, device=DEV); ar = torch.arange(n, device=DEV); look = R.col[ar, tgt].clone()
    role = torch.where(R.val[ar, tgt] > 0, 0, torch.where(R.val[ar, tgt] < 0, 1, 2))          # 0 feeds, 1 harms, 2 nothing
    cnt = torch.zeros(n, dtype=torch.long, device=DEV); since = torch.full((n,), -1, dtype=torch.long, device=DEV); h0 = [torch.zeros(n, net.hid, device=DEV)]
    HS = {k: torch.zeros(n, net.hid, device=DEV) for k in (1, 4, 16)}; H0 = {k: torch.zeros(n, net.hid, device=DEV) for k in (1, 4, 16)}; got = {k: torch.zeros(n, dtype=torch.bool, device=DEV) for k in (1, 4, 16)}
    pend = [None]; F_ = torch.zeros(3, 3, 3, device=DEV)                                       # touch number (1,2,3) x role x (foretold sum, real sum, count)

    def act(t, lg, x, h):
        if t < RC.SHOW: return torch.zeros(n, dtype=torch.long, device=DEV)
        with torch.no_grad():
            pend[0] = net.fore(torch.cat([h, RC.EYE5.to(DEV)[4][None].expand(n, -1)], 1), x)[:, RC.FELT]
        return S5.seek(R, tgt, st)

    def beat(b):
        global cnt, since
        with torch.no_grad(): h0[0] = raw.cell(b.x, h0[0])
        if b.t < RC.SHOW: return
        hit = (b.kind == tgt) & b.al; j = cnt.clamp(max=2)
        for q in range(3):
            for r_ in range(3):
                m = hit & (j == q) & (role == r_) & (cnt < 3); F_[q, r_, 0] += pend[0][m].sum(); F_[q, r_, 1] += b.felt[m].sum(); F_[q, r_, 2] += m.float().sum()
        since = torch.where(hit & (cnt == 0), torch.zeros_like(since), torch.where(since >= 0, since + 1, since)); cnt = cnt + hit.long()
        for k in HS:
            m = (since == k) & b.al & ~got[k]; HS[k][m] = b.h[m]; H0[k][m] = h0[0][m]; got[k] |= m

    RC.roll(net, R, act=act, beat=beat); nm = core[5:-3]
    print(f"{nm} | lives touched at least once {float((cnt > 0).float().mean()):.2f}, three times {float((cnt >= 3).float().mean()):.2f}", flush=True)
    for k in HS:
        m = got[k]
        print(f"{nm} | {k} beats after its first touch ({int(m.sum())} lives): what the touch gave, read from its state {read_cls(HS[k][m], role[m]):.2f} (ungrown net {read_cls(H0[k][m], role[m]):.2f}; chance .33) | the look of the kind, R2 {read_r2(HS[k][m], look[m]):.2f} (ungrown {read_r2(H0[k][m], look[m]):.2f})", flush=True)
    for r_, rn in ((0, "a kind that feeds"), (1, "a kind that harms"), (2, "a kind that gives nothing")):
        print(f"{nm} | carried to {rn}: felt it foretells for `do` / felt that followed, at its 1st, 2nd, 3rd touch: " + " | ".join(f"{float(F_[q, r_, 0] / F_[q, r_, 2].clamp(min=1)):+.2f} / {float(F_[q, r_, 1] / F_[q, r_, 2].clamp(min=1)):+.2f}" for q in range(3)), flush=True)
