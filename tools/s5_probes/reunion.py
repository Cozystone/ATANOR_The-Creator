"""T0-4A (registered 12-12 night): the same present, a different past - does it expect differently on meeting a thing again?
No growth; a saved being, its body led by a script (carried), its own state running through its own cell.
Every life: the body is led to the kind that FEEDS and touches it, then to the kind that HARMS and touches it (the same
order of felt in every life), then stands for `gap` beats, then is led to one of the two again - the fed one in half the lives,
the harmful one in the other half. Colours are drawn anew per life, so the picture at the reunion cannot say which it is.
At the beat it stands before it again (the script would press `do`): what the being foretells for `do`, and its sum for `do`
against its best other act. Then `do` is done and what it really feels is taken.
  D4 = (foretold | fed before - foretold | harmed before) / (really felt | fed - really felt | harmed);  1 = right, 0 = blind.
Beside it, fresh held-out reads of "was this the one that fed me" from the picture alone, the state alone, state + picture
(linear, small nonlinear, and a product read (W_h h)'(W_x x) - a comparison of what is kept with what is seen).
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 [S5_FAST=1] PYTHONPATH=. python tools/s5_probes/reunion.py core_x.pt [...]
"""
import sys, torch, torch.nn.functional as F
import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
from tools import og3_room as O

DEV = RC.DEV; n = 8192; K = O.K


def fit(A, B, Y, kind, m):
    torch.manual_seed(1); d = 32
    if kind == "lin": f = torch.nn.Linear(A.shape[1], 1).to(DEV); out = lambda a, b: f(a)[:, 0]; ps = list(f.parameters())
    elif kind == "mlp": f = torch.nn.Sequential(torch.nn.Linear(A.shape[1], 256), torch.nn.Tanh(), torch.nn.Linear(256, 1)).to(DEV); out = lambda a, b: f(a)[:, 0]; ps = list(f.parameters())
    else:
        fa, fb = torch.nn.Linear(A.shape[1], d).to(DEV), torch.nn.Linear(B.shape[1], d).to(DEV); out = lambda a, b: (fa(a) * fb(b)).sum(1); ps = list(fa.parameters()) + list(fb.parameters())
    o = torch.optim.Adam(ps, 2e-3, weight_decay=1e-4)
    for i in range(4000):
        j = torch.randint(0, m, (512,), device=DEV); l = F.binary_cross_entropy_with_logits(out(A[j], B[j]), Y[j]); o.zero_grad(); l.backward(); o.step()
    with torch.no_grad(): return float(((out(A[m:], B[m:]) > 0).float() == Y[m:]).float().mean())


for core in sys.argv[1:]:
    net = RC.being(core)
    for gap in (0, 8, 24):
        RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(30801 + gap); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
        ar = torch.arange(n, device=DEV); st = dict(g=torch.Generator(device=DEV).manual_seed(30802)); gp = torch.Generator(device=DEV).manual_seed(30803)
        fk = (R.val[:, :K] == O.GAIN).float().argmax(1); hk = (R.val[:, :K] < 0).float().argmax(1); again_fed = torch.rand(n, generator=gp, device=DEV) < .5
        ph = torch.zeros(n, dtype=torch.long, device=DEV); wait = torch.zeros(n, dtype=torch.long, device=DEV); t2 = torch.full((n,), -1, dtype=torch.long, device=DEV)
        rec = dict(fo=torch.zeros(n, device=DEV), mar=torch.zeros(n, device=DEV), real=torch.zeros(n, device=DEV), h=torch.zeros(n, net.hid, device=DEV), x=torch.zeros(n, RC.NX if hasattr(RC, "NX") else 487, device=DEV), lag=torch.zeros(n, device=DEV))
        done = torch.zeros(n, dtype=torch.bool, device=DEV); now = torch.zeros(n, dtype=torch.bool, device=DEV)

        def act(t, lg, x, h):
            global now
            if t < RC.SHOW: return torch.zeros(n, dtype=torch.long, device=DEV)
            tgt = torch.where(ph == 0, fk, torch.where(ph == 1, hk, torch.where(again_fed, fk, hk))); a = S5.seek(R, tgt, st)
            a = torch.where((ph == 2) | (ph == 4), torch.zeros_like(a), a)                    # standing: the gap, and after the reunion
            now = (ph == 3) & (a == 4) & R.alive
            if now.any():
                with torch.no_grad(): fo = net.fore(torch.cat([h, F.one_hot(torch.full((n,), 4, device=DEV), RC.ACTS).float()], 1), x)[:, RC.FELT]
                oth = lg.clone(); oth[:, 4] = -1e9
                rec["fo"][now] = fo[now]; rec["mar"][now] = (lg[:, 4] - oth.amax(1))[now]; rec["h"][now] = h[now]; rec["x"][now] = x[now]; rec["lag"][now] = (t - t2)[now].float()
            return a

        def beat(b):
            hit = (b.kind >= 0) & (b.kind < K) & b.al
            m3 = now & hit; rec["real"][m3] = b.felt[m3]; done[m3] = True; ph[now] = 4                                  # (a press that met nothing ends the life's part too; it is not counted)
            m0 = (ph == 0) & hit & (b.kind == fk); ph[m0] = 1
            m1 = (ph == 1) & hit & (b.kind == hk) & ~m0; ph[m1] = 2; wait[m1] = gap; t2[m1] = b.t
            w = (ph == 2) & ~m1; wait[w] -= 1; ph[w & (wait <= 0)] = 3
            ph[(ph == 2) & (wait <= 0)] = 3

        RC.roll(net, R, act=act, beat=beat); nm = core[5:-3]; m = done; fd = again_fed
        pf, ph_ = float(rec["fo"][m & fd].mean()), float(rec["fo"][m & ~fd].mean()); rf, rh = float(rec["real"][m & fd].mean()), float(rec["real"][m & ~fd].mean())
        print(f"{nm} | stood {gap} beats (reunion {float(rec['lag'][m].mean()):.0f} beats after the second touch; {int(m.sum())} of {n} lives reached it) | met again what FED it: foretold {pf:+.2f}, really {rf:+.2f}, `do` minus best other {float(rec['mar'][m & fd].mean()):+.2f}"
              f" | what HARMED it: foretold {ph_:+.2f}, really {rh:+.2f}, `do` minus best other {float(rec['mar'][m & ~fd].mean()):+.2f} | D4 = {(pf - ph_) / (rf - rh):+.2f}", flush=True)
        idx = m.nonzero()[:, 0]; idx = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(1)).to(DEV)]; H, X, Y = rec["h"][idx], rec["x"][idx], fd[idx].float(); HX = torch.cat([H, X], 1); k = len(idx) // 2
        print(f"{nm} | stood {gap} | fresh held-out reads of 'this is the one that fed me' (chance .50): picture alone, nonlinear {fit(X, X, Y, 'mlp', k):.2f} | state alone, linear {fit(H, H, Y, 'lin', k):.2f}, nonlinear {fit(H, H, Y, 'mlp', k):.2f}"
              f" | state + picture, linear {fit(HX, HX, Y, 'lin', k):.2f}, nonlinear {fit(HX, HX, Y, 'mlp', k):.2f} | product of state and picture {fit(H, X, Y, 'prod', k):.2f}", flush=True)
