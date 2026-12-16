"""How often does the knower peer hide the food from the being? (diagnostic for the R2b miss, 2026-12-16)
While the peer is in the room: share of beats in which the food is in the being's view columns, and share of those in which the
peer covers every food column (food hidden) or some of them. Its own choices, original 28422 and the knower-grown core.
Run from Astra's branch root: CORES=<dir> PYTHONPATH=. python <this file> <saved .pt | original> [seed] [n]
"""
import json, math, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import peer_room as PR
t, R, O, C = PR.t, PR.R, PR.O, PR.C
src = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 372000; n = int(sys.argv[3]) if len(sys.argv) > 3 else 512
net = R.being(Path(os.environ['CORES']) / 'core_t7mb_128_28422.pt')
if src != "original":
    net.load_state_dict(t.load(src, map_location=PR.DEV))
net.eval()
g = t.Generator(device=PR.DEV).manual_seed(seed); w = R.make('untold', n, g); R.place_free(w, g); PR.attach(w, "knower", t.Generator(device=PR.DEV).manual_seed(seed + 9))
seen, hid_all, hid_some, pres = [], [], [], []
def beat(e):
    if not (C.SHOW <= w.t < w.peer_leave): return
    cols = O.COLS.to(PR.DEV); ang = w.head[:, None] + cols[None]; kind, dist = w.cast(ang)
    food = (w.val[:, :O.K] == O.GAIN).float().argmax(1)
    fcol = (kind.long() == O.THING0 + food[:, None]) & e.al[:, None]
    rel = w.peer_pos - w.pos; pd = rel.norm(dim=1).clamp(min=.2)
    pa = (t.atan2(rel[:, 1], rel[:, 0]) - w.head + math.pi) % (2 * math.pi) - math.pi
    cover = ((cols[None] - pa[:, None]).abs() < t.atan(.3 / pd)[:, None]) & (pd[:, None] < dist)
    has = fcol.any(1); covered = (fcol & cover).sum(1)
    seen.append(has.cpu()); hid_all.append((has & (covered == fcol.sum(1))).cpu()); hid_some.append((has & (covered > 0)).cpu()); pres.append(e.al.cpu())
with t.no_grad():
    R.roll(net, w, beat=beat)
S, HA, HS, P = [t.cat(z) for z in (seen, hid_all, hid_some, pres)]
print(json.dumps(dict(src=Path(src).name, food_in_view_share=round(float(S[P].float().mean()), 4),
                      of_those_fully_hidden=round(float(HA[S].float().mean()), 4), of_those_partly_hidden=round(float(HS[S].float().mean()), 4))), flush=True)
