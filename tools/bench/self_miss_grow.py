"""Strange loop, step 1 (dev, 2026-12-16): the being foretells its OWN coming miss, as one more thing it foretells.

Core 28422 grows on in its home (untold, feeder changes in half the lives as it was grown), by the room core's own rule.
Arm "miss": after each batch of lives, one more step on those same lives: a small head on the state h_t foretells its own
foretelling miss about t+1 (log of the per-channel-variance-scaled miss its own loss counts). The gradient reaches the cell,
so the state may come to carry where it will be wrong. No reward, no act term, nothing chosen by kind or world.
Arm "plain": the same growth without that step (control).
Run from Astra's branch root: CORES=<dir> PYTHONPATH=. python <this file> <arm miss|plain> <seed> <updates> [--n 256]
"""
import argparse, json, os, sys
from pathlib import Path
os.environ.update(S5_PRESSALL="1", S5_UNTOLD="1", S5_UNTOLD_DARK="1", S5_HARM=".1", S5_FIX4="1")
os.environ.pop('S5_ECHO', None)
sys.path.insert(0, os.getcwd())
import torch as t
from tools import s5_room_core as R
R.set_cond(R.HOME)
sys.path.insert(0, str(Path(__file__).resolve().parent)); import fine_time as FT
from tools import og_carry as C_; FT.apply(R, __import__("tools.og3_room", fromlist=["x"]), C_)
import body_inertia as BI; BI.apply(R, __import__("tools.og3_room", fromlist=["x"]), C_)
R.STREAMS = True; R.SAMPLE = True; R.ASIS = 1.; R.BOOT = True; R.LAM = 1; R.FARSTEPS = 8   # core 28422's own learning switches

ap = argparse.ArgumentParser(); ap.add_argument("arm"); ap.add_argument("seed", type=int); ap.add_argument("updates", type=int)
ap.add_argument("--n", type=int, default=256); ap.add_argument("--turn", type=float, default=.5)
ap.add_argument("--peer", default="", help="knower | random: another body in the room (tools/bench/peer_room.py) in --peer_share of the lives")
ap.add_argument("--peer_share", type=float, default=.5)
ap.add_argument("--yoke", type=float, default=0., help="share of lives in which, from a beat in 64-128 on, what it sees is another life's picture (same batch, same moment): its acts stop moving what it sees")
a = ap.parse_args()
OUT = Path("D:/ATANOR-experiments/2026-09-19/developmental-research/tools/bench/results")
CORE = os.environ.get('GROW_CORE', 'core_t7mb_128_28422.pt')
net = R.being(Path(os.environ['CORES']) / CORE)
t.manual_seed(a.seed); g = t.Generator(device=R.DEV).manual_seed(a.seed); og = t.Generator(device=R.DEV).manual_seed(a.seed + 100000)
head = t.nn.Linear(net.hid, 1).to(R.DEV)
opt = t.optim.Adam(net.parameters(), 1e-3); net.opt_far = t.optim.Adam(net.far.parameters(), 1e-3)
SAMEOPT = os.environ.get("MISS_SAMEOPT", "0") == "1"   # retry: the miss step uses the being's own optimizer (one Adam on its weights), the head its own
hopt = t.optim.Adam(list(net.parameters()) + list(head.parameters()), 1e-3) if not SAMEOPT else None; head_opt = t.optim.Adam(head.parameters(), 1e-3)


def home_read(seed, n=1024):
    gg = t.Generator(device=R.DEV).manual_seed(seed); w = R.make('untold', n, gg); R.place_free(w, gg)
    with t.no_grad():
        R.roll(net, w)
    return round(float(w.alive.float().mean()), 4)


def miss_step(buf):
    X = t.stack([b[0] for b in buf]).float(); A = t.stack([b[1] for b in buf]); AL = t.stack([b[2] for b in buf]).float()
    h = t.zeros(X.shape[1], net.hid, device=R.DEV); hs = []
    for k in range(X.shape[0]):
        h = net.cell(X[k], h); hs.append(h)
    H = t.stack(hs)
    with t.no_grad():
        oh = t.nn.functional.one_hot(A, R.ACTS).float() * AL[..., None]
        P = net.fore(t.cat([H, oh], -1), X)
        miss = (((P[:-1] - X[1:]) ** 2) / net.var()).mean(-1)                 # its own miss about t+1, as its loss counts it
        mk = AL[:-1] * AL[1:]
    pred = head(H[:-1]).squeeze(-1)
    loss = (((pred - t.log(miss + 1e-3)) ** 2) * mk).sum() / mk.sum().clamp(min=1)
    if SAMEOPT:
        opt.zero_grad(); head_opt.zero_grad(); loss.backward(); t.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); head_opt.step()
    else:
        hopt.zero_grad(); loss.backward(); t.nn.utils.clip_grad_norm_(net.parameters(), 1.); hopt.step()
    return float(loss.detach())


print(json.dumps(dict(update=0, home_alive=home_read(353000))), flush=True)
ml = None
for u in range(1, a.updates + 1):
    net.train()
    w = R.make('untold', a.n, g); R.place_free(w, g)
    w.turn = t.where(t.rand(a.n, generator=g, device=R.DEV) < a.turn, t.randint(64 * FT.FINE, 128 * FT.FINE, (a.n,), generator=g, device=R.DEV), t.full((a.n,), 10 ** 6, device=R.DEV))
    if a.peer:
        sys.path.insert(0, str(Path(__file__).resolve().parent)); import peer_room as PR
        PR.attach(w, a.peer, g, mask=t.rand(a.n, generator=g, device=R.DEV) < a.peer_share)
    if a.yoke:
        ys = t.where(t.rand(a.n, generator=g, device=R.DEV) < a.yoke, t.randint(64, 128, (a.n,), generator=g, device=R.DEV), t.full((a.n,), 10 ** 6, device=R.DEV))
        perm = t.roll(t.arange(a.n, device=R.DEV), 1); pic0 = w.picture; kk = [0]
        def yoked(pic0=pic0, ys=ys, perm=perm, kk=kk):
            real = pic0(); on = (kk[0] >= ys); kk[0] += 1
            return t.where(on.view(-1, *([1] * (real.dim() - 1))), real[perm], real)
        w.picture = yoked
    buf = []; orig = R.roll
    if a.arm == "miss":
        def roll(net_, W, grad=False, act=None, beat=None, beats=None):
            def b2(e):
                buf.append((e.x.detach().half(), e.a, e.al))
                if beat is not None: beat(e)
            return orig(net_, W, grad=grad, act=act, beat=b2, beats=beats)
        R.roll = roll
    o = R.live(net, w, g, learn=True, opt=opt, og=og)
    R.roll = orig
    if buf:
        ml = miss_step(buf)
    if u % 100 == 0 or u == a.updates:
        net.eval(); print(json.dumps(dict(update=u, foretell=round(o.get("foretell", float("nan")), 4), miss_loss=ml, home_alive=home_read(353000))), flush=True)
        t.save(net.state_dict(), OUT / f"{'l28423_' if '28423' in CORE else ''}self_miss_{a.arm}{'_sameopt' if SAMEOPT else ''}{'' if a.turn == .5 else '_turn' + str(a.turn)}{'_yoke' + str(a.yoke) if a.yoke else ''}{'_peer' + a.peer + ('' if os.environ.get('PEER_LOOK', 'grey') == 'grey' else '_' + os.environ['PEER_LOOK']) if a.peer else ''}{'_actcost' + os.environ['S5_ACTCOST'] if os.environ.get('S5_ACTCOST') else ''}{'_fine' + str(FT.FINE) if FT.FINE > 1 else ''}{'_inertia' + str(BI.DECAY) if BI.DECAY else ''}_{a.seed}.pt")
