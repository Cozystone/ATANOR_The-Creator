"""Another body in the room (roadmap 12-12 R2b world work, 2026-12-16): learning from others, first look.

The main-line room world is not changed: a peer is attached to a world instance (untold home lives).
  peer "knower": walks to the kind that feeds in this life, stays by it a few beats, and goes to it again (it never eats it,
                 so nothing in the room changes because of the peer - what it gives is only information).
  peer "random": walks to a kind drawn at random each visit (the control: a body that knows nothing).
  The peer is drawn into the being's picture as a tall grey body (occluded by nearer walls and things) and leaves the room at
  beat SHOW + `stay` (after that, only what the being itself holds can carry it).
Read: the kind of the being's FIRST own touch (food / not) and its touches after the peer left, for no peer / knower / random.
R2b pass line (ROADMAP_1212): first touch food above chance (1/3) with a knower, held after it leaves; a random peer does not raise it.
Run from Astra's branch root: CORES=<dir> PYTHONPATH=. python <this file> <saved .pt | original> [core] [seed] [n] [stay]
"""
import json, math, os, sys
from pathlib import Path
os.environ.update(S5_PRESSALL="1", S5_UNTOLD="1", S5_UNTOLD_DARK="1", S5_HARM=".1", S5_FIX4="1"); os.environ.pop('S5_ECHO', None)
sys.path.insert(0, os.getcwd())
import torch as t
from tools import s5_room_core as R
from tools import og3_room as O
from tools import og_carry as C
R.set_cond(R.HOME)
sys.path.insert(0, str(Path(__file__).resolve().parent)); import fine_time as FT
FT.apply(R, O, C)
import body_inertia as BI; BI.apply(R, O, C)
DEV = R.DEV
LOOK = os.environ.get("PEER_LOOK", "grey")                         # grey (first build) | dark: salient - a colour found nowhere else in the room, wider body
PEER_COL = t.tensor([.55, .55, .55]) if LOOK == "grey" else t.tensor([.08, .06, .10])
PEER_R = .3 if LOOK == "grey" else .45                             # half-width of the body (cells)
PEER_H = 1.7                                                       # taller than a thing (a body, not a block)


def attach(w, mode, g, stay=40, mask=None):
    stay = stay * FT.FINE
    n = w.n
    w.peer_on = mode != "none"
    w.peer_mask = t.ones(n, dtype=t.bool, device=DEV) if mask is None else mask   # lives in which the peer is present
    w.peer_pos = w.pos.clone() + 0.0
    p = 1.5 + (O.S - 3) * t.rand(n, 2, generator=g, device=DEV); w.peer_pos = p
    w.peer_tgt = t.full((n,), -1, dtype=t.long, device=DEV); w.peer_wait = t.zeros(n, device=DEV); w.peer_mode = mode
    w.peer_leave = C.SHOW + stay; w.peer_g = g
    pic0, step0 = w.picture, w.step

    def target():
        food = (w.val[:, :O.K] == O.GAIN).float().argmax(1)
        if mode == "knower":
            return food
        return t.randint(0, O.K, (n,), generator=g, device=DEV)

    def step(a):
        if w.peer_on and C.SHOW <= w.t < w.peer_leave:
            need = (w.peer_tgt < 0) | (w.peer_wait > 6 * FT.FINE)
            if need.any():
                nt = target(); w.peer_tgt = t.where(need, nt, w.peer_tgt); w.peer_wait = t.where(need, t.zeros_like(w.peer_wait), w.peer_wait)
            ar = t.arange(n, device=DEV); cell = w.where[ar, w.peer_tgt.clamp(min=0)].float() + .5
            d = cell - w.peer_pos; dist = d.norm(dim=1)
            near = dist < .9
            w.peer_pos = t.where(near[:, None], w.peer_pos, w.peer_pos + (.35 / FT.FINE) * d / dist.clamp(min=1e-3)[:, None])
            w.peer_wait = t.where(near, w.peer_wait + 1, w.peer_wait)
        return step0(a)

    def picture():
        img = pic0()
        if not w.peer_on or w.t < C.SHOW or w.t >= w.peer_leave:
            return img
        cols = O.COLS.to(DEV); ang = w.head[:, None] + cols[None]
        _, dist = w.cast(ang)                                                           # nearest wall or thing per column
        rel = w.peer_pos - w.pos; pd = rel.norm(dim=1).clamp(min=.2)
        pa = t.atan2(rel[:, 1], rel[:, 0]) - w.head; pa = (pa + math.pi) % (2 * math.pi) - math.pi
        half = t.atan(PEER_R / pd)
        inband = ((cols[None] - pa[:, None]).abs() < half[:, None]) & (pd[:, None] < dist) & w.peer_mask[:, None]
        z = (pd * t.cos(pa)).clamp(min=.05)[:, None]                                   # a thin body: one depth for all its columns (fix 12-16: per-column depth notched its top)
        r = (t.arange(O.H_, device=DEV).float()[:, None] + .5 - O.HOR)[None]
        top = -O.FY * (PEER_H - O.EYE) / z; bot = O.FY * O.EYE / z
        m = inband[:, None] & (r >= top[:, None]) & (r <= bot[:, None])                 # [n, H, W]
        shade = (PEER_COL.to(DEV)[None] * (1 - pd / 14).clamp(.3, 1)[:, None])           # [n, 3]
        return t.where(m[:, None], shade[:, :, None, None].expand(-1, -1, O.H_, O.W_), img)

    w.step, w.picture = step, picture
    return w


def read(net, seed, n, mode, stay):
    g = t.Generator(device=DEV).manual_seed(seed); w = R.make('untold', n, g); R.place_free(w, g)
    attach(w, mode, t.Generator(device=DEV).manual_seed(seed + 9), stay)
    first = t.full((n,), -1, dtype=t.long); after_food = t.zeros(n); after_all = t.zeros(n)
    def beat(e):
        k = e.kind.cpu(); food = (w.val[:, :O.K] == O.GAIN).float().argmax(1).cpu(); touched = k >= 0
        isfood = touched & (k == food)
        new = touched & (first < 0); first[new] = t.where(isfood[new], 1, 0)
        if e.t >= w.peer_leave:
            after_all.add_(touched.float()); after_food.add_(isfood.float())
    with t.no_grad():
        R.roll(net, w, beat=beat)
    has = first >= 0
    return dict(first_food=round(float(first[has].float().mean()), 4), touched_share=round(float(has.float().mean()), 4),
                after_food_share=round(float(after_food.sum() / after_all.sum().clamp(min=1)), 4), alive_end=round(float(w.alive.float().mean()), 4))


if __name__ == "__main__":
    src = sys.argv[1]; core = sys.argv[2] if len(sys.argv) > 2 else 'core_t7mb_128_28422.pt'
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 369000; n = int(sys.argv[4]) if len(sys.argv) > 4 else 512; stay = int(sys.argv[5]) if len(sys.argv) > 5 else 40
    net = R.being(Path(os.environ['CORES']) / core)
    if src != "original":
        net.load_state_dict(t.load(src, map_location=DEV))
    net.eval()
    out = dict(src=Path(src).name, seed=seed, stay=stay)
    for mode in ("none", "knower", "random"):
        out[mode] = read(net, seed, n, mode, stay)
    print(json.dumps(out), flush=True)
