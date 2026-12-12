import sys, torch, tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s8_untold as S8
from tools import og3_room as O
# "The same present, a different past" (Astra, 12-12 night), cheapest form on saved beings: in untold lives, k beats after the
# FIRST touch that fed, is the colour of that kind still in the state? Read held-out, beside the same read from the present
# senses alone (what is in view now) and from an ungrown net run over the same senses - what the state holds beyond those is memory.
DEV = RC.DEV; n = 8192; K = O.K; LAGS = (1, 4, 8, 16, 32, 64)


def r2(A, Y, nl=False):
    m = len(A) // 2
    if nl:
        torch.manual_seed(1); f = torch.nn.Sequential(torch.nn.Linear(A.shape[1], 256), torch.nn.Tanh(), torch.nn.Linear(256, 3)).to(DEV); o = torch.optim.Adam(f.parameters(), 2e-3)
        for i in range(1500):
            j = torch.randint(0, m, (512,), device=DEV); l = ((f(A[j]) - Y[j]) ** 2).mean(); o.zero_grad(); l.backward(); o.step()
        with torch.no_grad(): p = f(A[m:])
        return float(1 - ((p - Y[m:]) ** 2).sum() / ((Y[m:] - Y[:m].mean(0)) ** 2).sum())
    A = torch.cat([A, torch.ones(len(A), 1, device=DEV)], 1).double(); Y = Y.double()
    w = torch.linalg.solve(A[:m].T @ A[:m] + 1e-2 * torch.eye(A.shape[1], device=DEV, dtype=torch.double), A[:m].T @ Y[:m]); p = A[m:] @ w
    return float(1 - ((p - Y[m:]) ** 2).sum() / ((Y[m:] - Y[:m].mean(0)) ** 2).sum())


for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"]); torch.manual_seed(7); raw = RC.RoomCore(net.hid).to(DEV).eval()
    g = torch.Generator(device=DEV).manual_seed(30601); R = S8.Untold(n, g); RC.place_free(R, g); RC.soften(R, .1)
    t0 = torch.full((n,), -1, dtype=torch.long, device=DEV); col = torch.zeros(n, 3, device=DEV); h0 = [torch.zeros(n, net.hid, device=DEV)]; again = torch.zeros(n, dtype=torch.bool, device=DEV); st0 = torch.zeros(n, device=DEV); ST = {k: torch.zeros(n, 2, device=DEV) for k in LAGS}
    H = {k: torch.zeros(n, net.hid, device=DEV) for k in LAGS}; H0 = {k: torch.zeros(n, net.hid, device=DEV) for k in LAGS}; X = {k: torch.zeros(n, 480, device=DEV) for k in LAGS}; got = {k: torch.zeros(n, dtype=torch.bool, device=DEV) for k in LAGS}

    def beat(b):
        with torch.no_grad(): h0[0] = raw.cell(b.x, h0[0])
        ar = torch.arange(n, device=DEV); hit = (b.kind >= 0) & (b.kind < K) & b.al & (b.r > .001) & (t0 < 0)
        t0[hit] = b.t; col[hit] = R.col[ar, b.kind.clamp(0, K - 1)][hit]
        again[(b.kind >= 0) & b.al & (t0 >= 0) & ~hit] = True                                # Astra's review (finding 5): a later touch of anything renews the trace - such lives are left out from then on
        st0[hit] = R.store[hit]
        for k in LAGS:
            m = (t0 >= 0) & (b.t - t0 == k) & b.al & ~again; ST[k][m] = torch.stack([R.store, b.felt], 1)[m]; H[k][m] = b.h[m]; H0[k][m] = h0[0][m]; X[k][m] = b.x[m, :480]; got[k] |= m

    RC.roll(net, R, beat=beat); nm = core[5:-3]
    for k in LAGS:
        m = got[k]
        print(f"{nm} | {k:>2} beats after its first feeding touch, nothing touched since ({int(m.sum())} lives): colour of what fed it, from its state R2 {r2(H[k][m], col[m]):.2f} (small nonlinear read {r2(H[k][m], col[m], True):.2f}) | from the present picture alone {r2(X[k][m], col[m], True):.2f} | ungrown net over the same senses {r2(H0[k][m], col[m]):.2f} | from its store and felt alone {r2(ST[k][m], col[m], True):.2f}", flush=True)
