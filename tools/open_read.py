"""OL2 reading (atanor_os/WORLD_A_PROTOCOL.md): the share of beats with the legs still, start by start, for the being that lived there and the
newcomer, with orbs and in the empty space; before the first contact; and what the neck and hand do while the legs are still.
  python -m tools.open_read DIR OUT.json"""
import itertools, json, sys
import numpy as np

C = np.array(list(itertools.product(range(6), range(5), range(3))))        # gesture index -> (legs, neck, hand), as the body's contract lists them


def one(path):
    z = np.load(path); act = z["act"]; legs, neck, hand = C[act, 0], C[act, 1], C[act, 2]; still = legs == 0; reach = (z["nearest"] < 1.2) | z["could_push"]; j = np.nonzero(reach)[0]; first = int(j[0]) if len(j) else len(act)
    return dict(legs_still=float(still.mean()), legs_still_before_first_contact=(float(still[:first].mean()) if first >= 20 else None), beats_before_first_contact=first,
                neck_turning_while_still=(float(((neck == 1) | (neck == 2))[still].mean()) if still.any() else None), neck_tilting_while_still=(float(((neck == 3) | (neck == 4))[still].mean()) if still.any() else None), hand_reaching_while_still=(float((hand == 2)[still].mean()) if still.any() else None))


d = sys.argv[1]; r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md OL2", starts=[])
for e in range(8):
    r["starts"].append({k: one(f"{d}/{k}_ep{e}.npz") for k in ("lived", "newcomer", "lived_empty", "newcomer_empty")})
g = lambda k, f: np.array([s[k][f] for s in r["starts"]], float)
for f in ("legs_still",):
    a, b, c, e_ = g("lived", f), g("newcomer", f), g("lived_empty", f), g("newcomer_empty", f)
    r["legs_still_mean"] = dict(lived_with_orbs=round(float(a.mean()), 3), newcomer_with_orbs=round(float(b.mean()), 3), lived_empty=round(float(c.mean()), 3), newcomer_empty=round(float(e_.mean()), 3))
    r["lived_minus_newcomer"] = dict(with_orbs=round(float((a - b).mean()), 3), empty=round(float((c - e_).mean()), 3), starts_lived_stiller_with_orbs=int((a > b).sum()), starts_lived_stiller_empty=int((c > e_).sum()), per_start_with_orbs=[round(float(v), 3) for v in a - b], per_start_empty=[round(float(v), 3) for v in c - e_])
pre = [(s["lived"]["legs_still_before_first_contact"], s["newcomer"]["legs_still_before_first_contact"]) for s in r["starts"]]; ok = [(x, y) for x, y in pre if x is not None and y is not None]
r["before_first_contact_with_orbs"] = dict(starts_read=len(ok), lived=round(float(np.mean([x for x, _ in ok])), 3) if ok else None, newcomer=round(float(np.mean([y for _, y in ok])), 3) if ok else None)
for k in ("lived", "newcomer", "lived_empty", "newcomer_empty"):
    r[f"while_still_{k}"] = {f: round(float(np.nanmean(g(k, f))), 3) for f in ("neck_turning_while_still", "neck_tilting_while_still", "hand_reaching_while_still")}
print(json.dumps({k: v for k, v in r.items() if k != "starts"}, indent=1)); json.dump(r, open(sys.argv[2], "w"), indent=1)
