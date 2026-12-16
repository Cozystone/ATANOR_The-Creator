"""Founder's questions from the viewer (2026-12-16): does the being keep its eye on the dark peer? is life too urgent for that?
does it shy away from the thing the peer stands by?  Untold home lives, knower peer (PEER_LOOK as set), its own choices.
1 attention: when the peer is in view, after its act, does the peer come nearer the centre of view (|angle| falls)?  Compared with
  the same measure for the food thing when it is in view, and with a "ghost": the angle to the peer's place in lives where the peer is
  NOT drawn (same positions, invisible) - the chance level of its own turning.
  Also: a linear read-out of the peer's side (left/right of centre) from its state, peer drawn vs ghost.
2 urgency: attention split by store (>= .3 vs < .3).
3 shying: when the food is in view and the peer stands within 1.2 cells of it vs when no peer is near it (ghost lives, same rule):
  share of beats it moves forward with the food near the centre (|angle| < 20 deg) - going for it.
Run from Astra's branch root: CORES=<dir> PYTHONPATH=. PEER_LOOK=dark python <this file> <saved .pt | original> [seed] [n]
"""
import json, math, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import peer_room as PR
t, R, O, C = PR.t, PR.R, PR.O, PR.C
src = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 374000; n = int(sys.argv[3]) if len(sys.argv) > 3 else 512
net = R.being(Path(os.environ['CORES']) / 'core_t7mb_128_28422.pt')
if src != "original":
    net.load_state_dict(t.load(src, map_location=PR.DEV))
net.eval()
HALF_FOV = float(O.COLS.abs().max())


def angle_to(w, p):
    rel = p - w.pos; return (t.atan2(rel[:, 1], rel[:, 0]) - w.head + math.pi) % (2 * math.pi) - math.pi


def run(drawn):
    g = t.Generator(device=PR.DEV).manual_seed(seed); w = R.make('untold', n, g); R.place_free(w, g)
    PR.attach(w, "knower", t.Generator(device=PR.DEV).manual_seed(seed + 9), mask=t.full((n,), drawn, dtype=t.bool, device=PR.DEV))
    rec = dict(att=[], att_food=[], store=[], H=[], side=[], go=[], peer_near_food=[])
    prev = {}
    def beat(e):
        if not (C.SHOW <= w.t < w.peer_leave): prev.clear(); return
        al = e.al
        pa = angle_to(w, w.peer_pos); food = (w.val[:, :O.K] == O.GAIN).float().argmax(1)
        fpos = w.where[t.arange(n, device=PR.DEV), food].float() + .5; fa = angle_to(w, fpos)
        ang = w.head[:, None] + O.COLS.to(PR.DEV)[None]; kind, _ = w.cast(ang)
        fvis = (kind.long() == O.THING0 + food[:, None]).any(1)
        pvis = (pa.abs() < HALF_FOV)                                                     # in the view's angle (drawn or ghost)
        if prev:
            m = prev["pvis"] & al
            rec["att"].append((pa.abs() - prev["pa"].abs())[m].cpu()); rec["store"].append(prev["store"][m].cpu())
            mf = prev["fvis"] & al; rec["att_food"].append((fa.abs() - prev["fa"].abs())[mf].cpu())
        near = (w.peer_pos - fpos).norm(dim=1) < 1.2
        centred = fvis & (fa.abs() < math.radians(20)) & al
        rec["go"].append((e.a == 1)[centred].cpu()); rec["peer_near_food"].append(near[centred].cpu())
        rec["H"].append(e.h[pvis & al].cpu()); rec["side"].append((pa > 0)[pvis & al].cpu())
        prev.update(pa=pa, fa=fa, pvis=pvis, fvis=fvis, store=w.store.clone())
    with t.no_grad():
        R.roll(net, w, beat=beat)
    return {k: t.cat(v) for k, v in rec.items()}


def probe(H, y):
    n_ = len(y); tr = t.arange(n_) % 2 == 0; te = ~tr
    mu, sd = H[tr].mean(0), H[tr].std(0) + 1e-4; X = (H - mu) / sd; y = y.float()
    w_ = t.zeros(X.shape[1], requires_grad=True); b = t.zeros(1, requires_grad=True); o = t.optim.Adam([w_, b], .05)
    for _ in range(300):
        o.zero_grad(); l = t.nn.functional.binary_cross_entropy_with_logits(X[tr] @ w_ + b, y[tr]) + 1e-3 * (w_ ** 2).sum(); l.backward(); o.step()
    with t.no_grad():
        return round(float((((X[te] @ w_ + b) > 0).float() == y[te]).float().mean()), 4)


out = dict(src=Path(src).name, look=PR.LOOK)
for nm, drawn in (("peer", True), ("ghost", False)):
    r = run(drawn); hi, lo = r["store"] >= .3, r["store"] < .3
    out[nm] = dict(peer_angle_change=round(float(r["att"].mean()), 4), when_fed_enough=round(float(r["att"][hi].mean()), 4) if hi.any() else None,
                   when_hungry=round(float(r["att"][lo].mean()), 4) if lo.any() else None, food_angle_change=round(float(r["att_food"].mean()), 4),
                   side_probe=probe(r["H"], r["side"]),
                   go_for_centred_food_peer_near=round(float(r["go"][r["peer_near_food"]].float().mean()), 4) if r["peer_near_food"].any() else None,
                   go_for_centred_food_no_peer_near=round(float(r["go"][~r["peer_near_food"]].float().mean()), 4))
print(json.dumps(out), flush=True)
