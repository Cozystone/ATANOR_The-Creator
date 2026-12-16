"""Is "which one feeds" in the state at the start of a round, before any contact? (diagnostic, 2026-12-15)

Rounds push world (PUSH_ROUNDS=1). On the first beat a life sees a new arrangement (round 2+), take its state h and the truth
"the key is the thing AHEAD". A linear read-out (logistic, fit on half the lives, scored on the other half) of h -> key-ahead.
Different-colour lives: above .5 = the state holds which colour feeds (and sees which colour is ahead). Lookalike lives: must
stay .5 (nothing to hold). Its own choice on that beat (press = goes for the one ahead) is read beside it: held but not used?
Run from Astra's branch root: CORES=<dir> PYTHONPATH=. PUSH_ROUNDS=1 python <this file> <saved .pt | original> [seed] [n]
"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import push_mainline_read as P
t, R = P.t, P.R

src = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 359000; n = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
os.environ.pop('S5_ECHO', None)
net = R.being(Path(os.environ['CORES']) / 'core_t7mb_128_28422.pt')
if src != "original":
    net.load_state_dict(t.load(src, map_location=R.DEV))
net.eval()
H, Y, LA, LIFE, ACT, FF, SC = [], [], [], [], [], [], []
for s in (seed, seed + 1):
    r, key = P.push_world(s, n); prev = [t.zeros(n, dtype=t.long, device=R.DEV)]
    ar = t.arange(n, device=R.DEV)
    def beat(e):
        new = (r.rnd_act != prev[0]) & e.al & (r.rnd_act >= 1)       # this beat's act was the first in a new arrangement
        prev[0] = r.rnd_act.clone()
        if new.any():
            i = new.nonzero()[:, 0]
            H.append(e.h[i].cpu()); LA.append(r.la[i].cpu()); LIFE.append((i + s * n).cpu()); ACT.append(e.a[i].cpu())
            FF.append(net.fore(t.cat([e.h[i], t.nn.functional.one_hot(t.full((len(i),), 4, device=R.DEV), R.ACTS).float()], 1), e.x[i])[:, R.FELT].cpu()); SC.append(e.lg[i, 4].cpu())
            Y.append((P_ahead_before[0][i]).cpu())
    P_ahead_before = [None]
    def act(tt, lg, x, h):
        P_ahead_before[0] = r.where[ar, key][:, 0] == 5              # the arrangement this act sees
        return lg.argmax(1)
    with t.no_grad():
        R.roll(net, r, act=act, beat=beat, beats=R.L - R.SHOW)
H, Y, LA, LIFE, ACT, FF, SC = [t.cat(z) for z in (H, Y, LA, LIFE, ACT, FF, SC)]
Y = Y.float(); out = dict(src=Path(src).name)
for nm, m in (("diff", ~LA), ("alike", LA)):
    h, y, life, a, ff, sc = H[m], Y[m], LIFE[m], ACT[m], FF[m], SC[m]
    tr = (life % 2) == 0; te = ~tr
    mu, sd = h[tr].mean(0), h[tr].std(0) + 1e-4; X = (h - mu) / sd
    w = t.zeros(X.shape[1], requires_grad=True); b = t.zeros(1, requires_grad=True); opt = t.optim.Adam([w, b], .05)
    for _ in range(300):
        opt.zero_grad(); l = t.nn.functional.binary_cross_entropy_with_logits(X[tr] @ w + b, y[tr]) + 1e-3 * (w ** 2).sum(); l.backward(); opt.step()
    with t.no_grad():
        acc = float((((X[te] @ w + b) > 0).float() == y[te]).float().mean())
    press = a == 4
    out[nm] = dict(n=int(m.sum()), probe_key_ahead=round(acc, 4), press_first_if_key_ahead=round(float(press[y == 1].float().mean()), 4),
                   press_first_if_key_behind=round(float(press[y == 0].float().mean()), 4),
                   foretold_felt_press_key_ahead=round(float(ff[y == 1].mean()), 4), foretold_felt_press_key_behind=round(float(ff[y == 0].mean()), 4),
                   press_score_key_ahead=round(float(sc[y == 1].mean()), 4), press_score_key_behind=round(float(sc[y == 0].mean()), 4))
print(json.dumps(out), flush=True)
