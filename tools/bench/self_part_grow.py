"""Strange loop step 2 (dev, 2026-12-16): a small SELF part beside the core; the loop closes through the senses, not shared weights.

Self part: a GRU cell of K=8 units. Each beat it reads the core's previous state (no gradient back into the core) and the miss
the core just made foretelling this beat (its own felt miss, per-channel-variance scaled, log), and foretells the next miss
(a one-layer head). It learns only that (its own optimizer). Its state, detached, is K more input channels of the core's cell:
the cell is widened, the new input weights start at zero (so at update 0 the being is exactly the original) and grow by the
core's own rule. No reward, no act term, nothing chosen by kind or world.
Arm "self" (this) against "plain" (tools/bench/self_miss_grow.py plain, same seed). Reads in-process: home alive, and the
strange-loop probe (tools/bench/self_loop_probe.py logic) on the core state h.
Run from Astra's branch root: CORES=<dir> PYTHONPATH=. python <this file> <seed> <updates> [--n 256] [--k 8]
"""
import argparse, json, os, sys
from pathlib import Path
os.environ.update(S5_PRESSALL="1", S5_UNTOLD="1", S5_UNTOLD_DARK="1", S5_HARM=".1", S5_FIX4="1")
os.environ.pop('S5_ECHO', None)
sys.path.insert(0, os.getcwd())
import torch as t
import torch.nn.functional as F
from tools import s5_room_core as R
R.set_cond(R.HOME)
R.STREAMS = True; R.SAMPLE = True; R.ASIS = 1.; R.BOOT = True; R.LAM = 1; R.FARSTEPS = 8   # core 28422's own learning switches

ap = argparse.ArgumentParser(); ap.add_argument("seed", type=int); ap.add_argument("updates", type=int)
ap.add_argument("--n", type=int, default=256); ap.add_argument("--k", type=int, default=8); ap.add_argument("--turn", type=float, default=.5)
a = ap.parse_args()
OUT = Path("D:/ATANOR-experiments/2026-09-19/developmental-research/tools/bench/results")
net = R.being(Path(os.environ['CORES']) / 'core_t7mb_128_28422.pt')
t.manual_seed(a.seed)


class Self:
    """Not an nn.Module of the being: its weights are not in the core's optimizer and no core loss reaches them."""
    def __init__(s, hid, K):
        s.cell = t.nn.GRUCell(hid + 1, K).to(R.DEV); s.head = t.nn.Linear(K, 1).to(R.DEV); s.K = K
        s.opt = t.optim.Adam(list(s.cell.parameters()) + list(s.head.parameters()), 1e-3)
        s.reset(); s.losses = []

    def reset(s):
        s.s = None; s.xp = None; s.hp = None; s.pred = None


SELF = Self(net.hid, a.k)


class Wide(t.nn.Module):
    """The core's cell with K more inputs (the self part's state). New input weights start at zero."""
    def __init__(s, old, K):
        super().__init__()
        s.g = t.nn.GRUCell(old.weight_ih.shape[1] + K, old.hidden_size).to(R.DEV); s.nx = old.weight_ih.shape[1]
        with t.no_grad():
            s.g.weight_ih.zero_(); s.g.weight_ih[:, :s.nx] = old.weight_ih; s.g.weight_hh.copy_(old.weight_hh)
            s.g.bias_ih.copy_(old.bias_ih); s.g.bias_hh.copy_(old.bias_hh)
        s.weight_ih = old.weight_ih     # roll's memory check reads this shape (no memory in this core)
        s.hidden_size = old.hidden_size

    def forward(s, x, h):
        S = SELF; n = x.shape[0]
        if h is None or (S.hp is not None and S.hp.shape[0] != n) or float(h.detach().abs().sum()) == 0.:
            S.reset(); S.s = t.zeros(n, S.K, device=R.DEV)
        if S.hp is not None:
            with t.no_grad():
                oh = S.xp[:, R.STORE + 1:R.STORE + 1 + R.ACTS] * 0 + x[:, R.STORE + 1:R.STORE + 1 + R.ACTS]   # the act taken last beat = this beat's last-act senses
                was = net.fore(t.cat([S.hp, oh], 1), S.xp)
                lm = t.log((((was - x) ** 2) / net.var()).mean(-1) + 1e-3)                                     # its own miss on this beat
            if S.pred is not None and t.is_grad_enabled():
                S.losses.append(((S.pred - lm) ** 2).mean())
            S.s = S.cell(t.cat([S.hp, lm[:, None]], 1), S.s)
            S.pred = S.head(S.s).squeeze(-1)
        h2 = s.g(t.cat([x, S.s.detach()], 1), h)
        S.xp = x.detach(); S.hp = h2.detach()
        return h2


net.cell = Wide(net.cell, a.k)
g = t.Generator(device=R.DEV).manual_seed(a.seed); og = t.Generator(device=R.DEV).manual_seed(a.seed + 100000)
opt = t.optim.Adam(net.parameters(), 1e-3); net.opt_far = t.optim.Adam(net.far.parameters(), 1e-3)


def home_read(seed, n=1024):
    gg = t.Generator(device=R.DEV).manual_seed(seed); w = R.make('untold', n, gg); R.place_free(w, gg)
    with t.no_grad():
        R.roll(net, w)
    return round(float(w.alive.float().mean()), 4)


def probe(seed=354000, n=512):
    gg = t.Generator(device=R.DEV).manual_seed(seed); w = R.make('untold', n, gg); R.place_free(w, gg)
    H, X, A, AL, SS = [], [], [], [], []
    with t.no_grad():
        R.roll(net, w, beat=lambda e: (H.append(e.h.cpu()), X.append(e.x.cpu()), A.append(e.a.cpu()), AL.append(e.al.cpu()), SS.append(SELF.s.cpu())))
        H, X, A, AL, SS = t.stack(H), t.stack(X), t.stack(A), t.stack(AL), t.stack(SS)
        oh = F.one_hot(A, R.ACTS).float() * AL[..., None].float()
        P = net.fore(t.cat([H, oh], -1).to(R.DEV), X.to(R.DEV)).cpu()
        miss = (((P[:-1] - X[1:]) ** 2) / net.var().cpu()).mean(-1)
    T = H.shape[0]; ok = AL[1:-1] & AL[2:]
    h_t, x_t, s_t = H[1:-1][ok], X[1:-1][ok], SS[1:-1][ok]; a_next = A[2:][ok]; m_next = miss[1:][ok]
    life = t.arange(n)[None].expand(T, n)[1:-1][ok]; y_m = (m_next > m_next.median()).long(); tr = (life % 2) == 0; te = ~tr

    def fit(Z, y, k):
        mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-4; Z = (Z - mu) / sd
        W = t.zeros(Z.shape[1], k, requires_grad=True); b = t.zeros(k, requires_grad=True); o = t.optim.Adam([W, b], .05)
        for _ in range(300):
            o.zero_grad(); l = F.cross_entropy(Z[tr] @ W + b, y[tr]) + 1e-3 * (W ** 2).sum(); l.backward(); o.step()
        with t.no_grad():
            p = (Z[te] @ W + b).argmax(1); yy = y[te]
            return round(float(t.stack([(p[yy == c] == c).float().mean() for c in range(k) if (yy == c).any()]).mean()), 4)
    return dict(next_act=dict(state=fit(h_t, a_next, R.ACTS), senses=fit(x_t, a_next, R.ACTS), both=fit(t.cat([h_t, x_t], 1), a_next, R.ACTS)),
                next_miss_high=dict(state=fit(h_t, y_m, 2), senses=fit(x_t, y_m, 2), both=fit(t.cat([h_t, x_t], 1), y_m, 2), self_part=fit(s_t, y_m, 2)),
                self_weight_norm=round(float(net.cell.g.weight_ih[:, -a.k:].norm()), 4))


net.eval(); print(json.dumps(dict(update=0, home_alive=home_read(353000))), flush=True)
for u in range(1, a.updates + 1):
    net.train()
    w = R.make('untold', a.n, g); R.place_free(w, g)
    w.turn = t.where(t.rand(a.n, generator=g, device=R.DEV) < a.turn, t.randint(64, 128, (a.n,), generator=g, device=R.DEV), t.full((a.n,), 10 ** 6, device=R.DEV))
    SELF.losses = []
    o = R.live(net, w, g, learn=True, opt=opt, og=og)
    sl = None
    if SELF.losses:
        loss = t.stack(SELF.losses).mean(); SELF.opt.zero_grad(); loss.backward(); SELF.opt.step(); sl = round(float(loss.detach()), 4)
    SELF.losses = []; SELF.reset()
    if u % 100 == 0 or u == a.updates:
        net.eval(); row = dict(update=u, foretell=round(o.get("foretell", float("nan")), 4), self_loss=sl, home_alive=home_read(353000))
        if u == a.updates:
            row.update(probe())
        print(json.dumps(row), flush=True)
