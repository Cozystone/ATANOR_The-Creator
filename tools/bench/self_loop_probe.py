"""Strange-loop first look (diagnostic, 2026-12-16): does the being's state carry its OWN next act and its OWN coming miss?

Home world (untold), its own lives, no learning. At each living beat t take the state h_t (after seeing x_t) and ask, by a linear
read-out fit on half the lives and scored on the other half:
  (a) own act at t+1 (5 kinds)            - does it know what it is about to do one beat later?
  (b) own foretelling miss at t+1 above its median - does it know where its own foretelling will fail?
Control for each: the same read-out from the picture/senses x_t alone (what the world shows), and from h_t with x_t (state + senses).
"Carried by the state" = h beats x by >= .05 (balanced accuracy). Never a gate, reward or consciousness claim.
Run from Astra's branch root: CORES=<dir> PYTHONPATH=. python <this file> <saved .pt | original> [core file] [seed] [n]
"""
import json, os, sys
from pathlib import Path
os.environ.update(S5_PRESSALL="1", S5_UNTOLD="1", S5_UNTOLD_DARK="1", S5_HARM=".1", S5_FIX4="1")
os.environ.pop('S5_ECHO', None)
sys.path.insert(0, os.getcwd())
import torch as t
from tools import s5_room_core as R
R.set_cond(R.HOME)

src = sys.argv[1]; core = sys.argv[2] if len(sys.argv) > 2 else 'core_t7mb_128_28422.pt'
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 354000; n = int(sys.argv[4]) if len(sys.argv) > 4 else 512
net = R.being(Path(os.environ['CORES']) / core)
if src != "original":
    net.load_state_dict(t.load(src, map_location=R.DEV))
net.eval()
g = t.Generator(device=R.DEV).manual_seed(seed); w = R.make('untold', n, g); R.place_free(w, g)
H, X, A, AL, FL = [], [], [], [], []
with t.no_grad():
    R.roll(net, w, beat=lambda e: (H.append(e.h.cpu()), X.append(e.x.cpu()), A.append(e.a.cpu()), AL.append(e.al.cpu()), FL.append(e.felt.cpu())))
    H, X, A, AL, FL = t.stack(H), t.stack(X), t.stack(A), t.stack(AL), t.stack(FL)                # [T, n, ...]
    oh = t.nn.functional.one_hot(A, R.ACTS).float() * AL[..., None].float()
    P = net.fore(t.cat([H, oh], -1).to(R.DEV), X.to(R.DEV)).cpu()                 # foretold x_{t+1} from beat t
    var = net.var().cpu()
    miss = (((P[:-1] - X[1:]) ** 2) / var).mean(-1)                               # its own miss on x_{t+1}, as its loss counts it
# pairs: state at t-1..t -> act at t+1 and miss of the foretelling made at t (about t+1)
T = H.shape[0]
ok = AL[1:-1] & AL[2:]                                                             # alive at t and t+1
h_t, x_t = H[1:-1][ok], X[1:-1][ok]
a_next = A[2:][ok]; m_next = miss[1:][ok]
life = t.arange(n)[None].expand(T, n)[1:-1][ok]
y_m = (m_next > m_next.median()).long()
tr = (life % 2) == 0; te = ~tr


def fit(Z, y, k):
    mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-4; Z = (Z - mu) / sd
    W = t.zeros(Z.shape[1], k, requires_grad=True); b = t.zeros(k, requires_grad=True); opt = t.optim.Adam([W, b], .05)
    for _ in range(300):
        opt.zero_grad(); l = t.nn.functional.cross_entropy(Z[tr] @ W + b, y[tr]) + 1e-3 * (W ** 2).sum(); l.backward(); opt.step()
    with t.no_grad():
        p = (Z[te] @ W + b).argmax(1); yy = y[te]
        return round(float(t.stack([(p[yy == c] == c).float().mean() for c in range(k) if (yy == c).any()]).mean()), 4)   # balanced accuracy


out = dict(src=Path(src).name, pairs=int(ok.sum()))
for nm, y, k in (("next_act", a_next, R.ACTS), ("next_miss_high", y_m, 2)):
    out[nm] = dict(state=fit(h_t, y, k), senses=fit(x_t, y, k), both=fit(t.cat([h_t, x_t], 1), y, k), chance=round(1 / k, 3))
# used? after its own miss on beat t+1 (the foretelling made at t), does it change its act at t+2 more than after a small miss?
ok2 = AL[1:-2] & AL[2:-1] & AL[3:]
m1 = miss[1:-1][ok2]; a1 = A[2:-1][ok2]; a2 = A[3:][ok2]; fe = FL[1:-2][ok2]   # felt brought by the act whose outcome was foretold
q = t.quantile(m1, t.tensor([.25, .5, .75]))
sw = (a1 != a2).float(); calm = (fe - fe.median()).abs() < 1e-4                                          # beats where only the usual drain was felt (no meal, no sting)
out["switch_after_miss"] = {nm: round(float(sw[mk].mean()), 4) for nm, mk in (("low_q1", m1 <= q[0]), ("q2", (m1 > q[0]) & (m1 <= q[1])), ("q3", (m1 > q[1]) & (m1 <= q[2])), ("high_q4", m1 > q[2]))}
q2 = t.quantile(m1[calm], t.tensor([.25, .75]))
out["switch_after_miss_unfelt"] = dict(low=round(float(sw[calm & (m1 <= q2[0])].mean()), 4), high=round(float(sw[calm & (m1 > q2[1])].mean()), 4))
# control: is it its MISS, or just how much the scene changed? Act before seeing (a0, beat k) vs after (a1, beat k+1); within
# quartiles of the scene change |x_{k+1} - x_k| (variance-scaled, as its loss counts), compare top vs bottom quarter of its miss.
a0 = A[1:-2][ok2]; sw0 = (a0 != a1).float()
dx = (((X[2:-1] - X[1:-2]) ** 2) / var).mean(-1)[ok2]
qd = t.quantile(dx, t.tensor([.25, .5, .75])); bins = t.bucketize(dx, qd)
rows = []
for b in range(4):
    mb = bins == b; qm = t.quantile(m1[mb], t.tensor([.25, .75]))
    lo, hi = mb & (m1 <= qm[0]), mb & (m1 > qm[1])
    rows.append(dict(low=round(float(sw0[lo].mean()), 4), high=round(float(sw0[hi].mean()), 4)))
out["switch_now_by_miss_within_scene_change"] = rows
out["switch_now_miss_effect_same_scene_change"] = round(sum(r_["high"] - r_["low"] for r_ in rows) / 4, 4)
print(json.dumps(out), flush=True)
