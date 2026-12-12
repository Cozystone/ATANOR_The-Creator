import sys, math, torch, tools.s5_room_core as RC, tools.s5_conditions as SC, tools.t1_shown as T1
from tools import og3_room as O
# T1 readability (reads only; the being frozen): its body is turned for it so that the other stays in front of it (it does not
# walk); half the others know what feeds, half touch a kind at random. After the other's FIRST touch: is "was it fed" and the
# look of the kind it touched readable from the being's state (held-out linear read; beside it an ungrown net over the same senses)?
DEV = RC.DEV; n = 4096; K = O.K


def read_bin(h, y):
    h = torch.cat([h, torch.ones(len(h), 1, device=DEV)], 1).double(); m = len(h) // 2
    w = torch.linalg.solve(h[:m].T @ h[:m] + 1e-2 * torch.eye(h.shape[1], device=DEV, dtype=torch.double), h[:m].T @ y[:m].double()[:, None]); return float((((h[m:] @ w)[:, 0] > .5) == (y[m:] > .5)).float().mean())


def read_r2(h, y):
    h = torch.cat([h, torch.ones(len(h), 1, device=DEV)], 1).double(); y = y.double(); m = len(h) // 2
    w = torch.linalg.solve(h[:m].T @ h[:m] + 1e-2 * torch.eye(h.shape[1], device=DEV, dtype=torch.double), h[:m].T @ y[:m]); p = h[m:] @ w
    return float(1 - ((p - y[m:]) ** 2).sum() / ((y[m:] - y[:m].mean(0)) ** 2).sum())


for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"]); torch.manual_seed(7); raw = RC.RoomCore(net.hid).to(DEV).eval()
    g = torch.Generator(device=DEV).manual_seed(30201); kn = torch.rand(n, generator=g, device=DEV) < .5; R = T1.Shown(n, g, kn); RC.place_free(R, g); RC.soften(R, .1)
    H = {k: torch.zeros(n, net.hid, device=DEV) for k in (2, 8, 24)}; H0 = {k: torch.zeros(n, net.hid, device=DEV) for k in H}; got = {k: torch.zeros(n, dtype=torch.bool, device=DEV) for k in H}; h0 = [torch.zeros(n, net.hid, device=DEV)]; inview = [0., 0.]

    def act(t, lg, x, h):
        if t < RC.SHOW: return torch.zeros(n, dtype=torch.long, device=DEV)
        c = R.where[:, K].float() + .5; d = c - R.pos; want = torch.atan2(d[:, 1], d[:, 0]); diff = (want - R.head + math.pi) % (2 * math.pi) - math.pi
        inview[0] += float((diff.abs() < math.radians(40)).float().mean()); inview[1] += 1
        return torch.where(diff > math.radians(15), 3, torch.where(diff < -math.radians(15), 2, 0))

    def beat(b):
        with torch.no_grad(): h0[0] = raw.cell(b.x, h0[0])
        for k in H:
            m = (R.obeat >= 0) & (b.t - R.obeat == k) & b.al & ~got[k]; H[k][m] = b.h[m]; H0[k][m] = h0[0][m]; got[k] |= m

    RC.roll(net, R, act=act, beat=beat); ar = torch.arange(n, device=DEV); look = R.col[ar, R.otouch.clamp(min=0)]; nm = core[5:-3]
    print(f"{nm} | the other kept in front of it on {inview[0] / max(inview[1], 1):.2f} of beats | the other was fed in {float(R.ofed[R.otouch >= 0].float().mean()):.2f} of lives", flush=True)
    for k in H:
        m = got[k]
        print(f"{nm} | {k} beats after the other's first touch ({int(m.sum())} lives): was it fed, read from its state {read_bin(H[k][m], R.ofed[m].float()):.2f} (ungrown net {read_bin(H0[k][m], R.ofed[m].float()):.2f}; base rate {max(float(R.ofed[m].float().mean()), 1 - float(R.ofed[m].float().mean())):.2f}) | look of the kind it touched, R2 {read_r2(H[k][m], look[m]):.2f} (ungrown {read_r2(H0[k][m], look[m]):.2f}) | read apart where it was fed {read_r2(H[k][m & R.ofed], look[m & R.ofed]):.2f} / where not {read_r2(H[k][m & ~R.ofed], look[m & ~R.ofed]):.2f} (ungrown {read_r2(H0[k][m & R.ofed], look[m & R.ofed]):.2f} / {read_r2(H0[k][m & ~R.ofed], look[m & ~R.ofed]):.2f})", flush=True)
