"""Re-finding after the feeder changes (home, change in every life at 64-128): being vs random acts; optional saved core (argv[1]). 2026-12-16."""
import os, sys, json
from pathlib import Path
os.environ.update(S5_PRESSALL="1", S5_UNTOLD="1", S5_UNTOLD_DARK="1", S5_HARM=".1", S5_FIX4="1"); os.environ.pop('S5_ECHO', None)
sys.path.insert(0, os.getcwd())
import torch as t
from tools import s5_room_core as R
R.set_cond(R.HOME)
n = 1024; out = {}
net = R.being(Path(os.environ['CORES']) / os.environ.get('GROW_CORE', 'core_t7mb_128_28422.pt'))
if len(sys.argv) > 1 and sys.argv[1] != 'original':
    net.load_state_dict(t.load(sys.argv[1], map_location=R.DEV))
net.eval(); SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 365000
for pol in ("being", "random"):
    gg = t.Generator(device=R.DEV).manual_seed(SEED); w = R.make('untold', n, gg); R.place_free(w, gg)
    w.turn = t.randint(64, 128, (n,), generator=gg, device=R.DEV)
    g2 = t.Generator(device=R.DEV).manual_seed(5); FL = []; AL = []
    act = None if pol == "being" else (lambda tt, lg, x, h: t.randint(0, R.ACTS, (n,), generator=g2, device=R.DEV))
    with t.no_grad():
        R.roll(net, w, act=act, beat=lambda e: (FL.append(e.felt.cpu()), AL.append(e.al.cpu())))
    FL = t.stack(FL, 1); AL = t.stack(AL, 1); T = FL.shape[1]; turn = w.turn.cpu()
    after = t.arange(T)[None] >= turn[:, None]; hit = (FL > 0) & after
    alive_at_turn = AL[t.arange(n), turn.clamp(max=T - 1)]
    out[pol] = dict(found_new=round(float(hit.any(1).float().mean()), 3), alive_at_change=round(float(alive_at_turn.float().mean()), 3),
                    found_if_alive_at_change=round(float(hit.any(1)[alive_at_turn].float().mean()), 3), meals_before=round(float(((FL > 0) & ~after).float().sum(1).mean()), 2), life=T)
print(json.dumps(out))
