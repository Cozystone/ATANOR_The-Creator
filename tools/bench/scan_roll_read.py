"""What the founder saw in the viewer (2026-12-16): left-right dithering ("도리도리") and spinning when the store runs low ("death roll").
Home untold lives (no peer), its own choices. Reads:
  1 dithering: share of beats where a turn follows the opposite turn (L->R or R->L), when a thing is in view vs nothing in view;
    and whether after a dither run (>= 3 alternating turns) something comes into view sooner than after a straight-on beat.
  2 death roll: share of turns by store level; and in low store (< .15), a feed within the next 20 beats after a turn run (>= 3 turns in
    a row) vs after a forward run (>= 3 forwards in a row).
Run from Astra's branch root: CORES=<dir> PYTHONPATH=. python <this file> <saved .pt | original> [core] [seed] [n]
"""
import json, os, sys
from pathlib import Path
os.environ.update(S5_PRESSALL="1", S5_UNTOLD="1", S5_UNTOLD_DARK="1", S5_HARM=".1", S5_FIX4="1"); os.environ.pop('S5_ECHO', None)
sys.path.insert(0, os.getcwd())
import torch as t
from tools import s5_room_core as R
from tools import og3_room as O
from tools import og_carry as C
R.set_cond(R.HOME)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fine_time as FT, body_inertia as BI
FT.apply(R, O, C); BI.apply(R, O, C)                               # read in the world the being grew in (env FINE / INERTIA)
src = sys.argv[1]; core = sys.argv[2] if len(sys.argv) > 2 else 'core_t7mb_128_28422.pt'
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 371000; n = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
net = R.being(Path(os.environ['CORES']) / core)
if src != "original":
    net.load_state_dict(t.load(src, map_location=R.DEV))
net.eval()
g = t.Generator(device=R.DEV).manual_seed(seed); w = R.make('untold', n, g); R.place_free(w, g)
A, AL, ST, VIS, FED = [], [], [], [], []
def beat(e):
    ang = w.head[:, None] + O.COLS.to(R.DEV)[None]; kind, _ = w.cast(ang)
    VIS.append(((kind >= O.THING0).any(1) & (e.t >= C.SHOW)).cpu()); A.append(e.a.cpu()); AL.append(e.al.cpu()); ST.append(w.store.cpu()); FED.append((e.felt > 0).cpu())
with t.no_grad():
    R.roll(net, w, beat=beat)
A, AL, ST, VIS, FED = [t.stack(z) for z in (A, AL, ST, VIS, FED)]
T = A.shape[0]; turn = (A == 2) | (A == 3)
alt = ((A[1:] == 2) & (A[:-1] == 3)) | ((A[1:] == 3) & (A[:-1] == 2)); ok = AL[1:] & AL[:-1] & (t.arange(1, T)[:, None] >= C.SHOW)
out = dict(src=Path(src).name, turn_share=round(float(turn[AL].float().mean()), 4),
           dither_when_thing_in_view=round(float(alt[ok & VIS[:-1]].float().mean()), 4), dither_when_nothing_in_view=round(float(alt[ok & ~VIS[:-1]].float().mean()), 4))
# after a dither run of 3 vs a forward run of 3, from nothing in view: something in view within the next 5 beats
def runs(mask, k=3):
    r = mask.clone()
    for j in range(1, k): r[j:] &= mask[:-j]; r[:j] = False
    return r
ditherrun = runs(t.cat([t.zeros(1, n, dtype=t.bool), alt])); fwdrun = runs(A == 1); turnrun = runs(turn)
def soon(ev, start, horizon):
    hit = t.zeros_like(start)
    for j in range(1, horizon + 1): hit[:-j] |= ev[j:]
    return hit
seen5 = soon(VIS, VIS, 5); fed20 = soon(FED, FED, 20)
base = AL & (t.arange(T)[:, None] >= C.SHOW) & ~VIS
out["sees_within_5_after_dither_run"] = round(float(seen5[ditherrun & base].float().mean()), 4)
out["sees_within_5_after_forward_run"] = round(float(seen5[fwdrun & base].float().mean()), 4)
for lo, hi in ((0, .15), (.15, .3), (.3, .5), (.5, 1.01)):
    m = AL & (ST >= lo) & (ST < hi) & (t.arange(T)[:, None] >= C.SHOW)
    out[f"turn_share_store_{lo}-{hi}"] = round(float(turn[m].float().mean()), 4) if m.any() else None
low = AL & (ST < .15) & (t.arange(T)[:, None] >= C.SHOW)
out["low_store_fed_within_20_after_turn_run"] = round(float(fed20[turnrun & low].float().mean()), 4)
out["low_store_fed_within_20_after_forward_run"] = round(float(fed20[fwdrun & low].float().mean()), 4)
out["n_low_turn_runs"] = int((turnrun & low).sum()); out["n_low_forward_runs"] = int((fwdrun & low).sum())
print(json.dumps(out), flush=True)
