"""Main-line body (core 28422 + D286 echo) grown ON in Astra's push world mixed with its home (2026-12-15). Dev growth.

The echo (D286) computes under no_grad and checks the original file's hash, so it can neither grow nor attach to a grown core:
the body grown here is the main-line CORE 28422 alone (read at update 0 as it is, without the echo).
One change from how it lives: it keeps growing by the room core's own rule (foretell its next senses, each channel over its own
variance; far head on lived felt) - nothing added - in a round of lives: push world, home (untold), push, home ...
No act bonus, no target from the key.
Reads every --log updates: push use (tools/bench/push_mainline_read.py) on fresh lives 352000+, home untold alive/meals on 353000.
Run from Astra's branch root:  CORES=<dir> PYTHONPATH=. python <this file> <growth seed> <updates> [--n 256] [--log 250]
"""
import argparse, json, os, sys
from pathlib import Path

os.environ.update(S5_PRESSALL="1", S5_UNTOLD="1", S5_UNTOLD_DARK="1", S5_HARM=".1", S5_FIX4="1")
sys.path.insert(0, os.getcwd()); sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch as t
from tools import og3_room as O
from tools import s5_room_core as R
R.set_cond(R.HOME)
OWN = os.environ.get("PUSH_OWNRULE", "1") == "1"; HOMETURN = float(os.environ.get("PUSH_HOMETURN", "0"))
if OWN:   # the learning switches core 28422 (t7mb) was grown with (its saved argv): two sense streams, far head passes; acts argmax in all lives
    R.STREAMS = True; R.SAMPLE = True; R.ASIS = 1.; R.BOOT = True; R.LAM = 1; R.FARSTEPS = 8
import push_mainline_read as P

ap = argparse.ArgumentParser(); ap.add_argument("seed", type=int); ap.add_argument("updates", type=int)
ap.add_argument("--n", type=int, default=256); ap.add_argument("--log", type=int, default=250); ap.add_argument("--read_n", type=int, default=1024)
ap.add_argument("--home_every", type=int, default=2, help="1 in this many lives is home (0 = push only)")
ap.add_argument("--src", default="", help="saved state_dict to grow on from (default: the original core)")
ap.add_argument("--diary", type=int, default=0, help="bounded diary: this many lived lives kept by reservoir sampling (both worlds); 0 = none")
ap.add_argument("--diary_b", type=int, default=64, help="lives relearnt from the diary each update")
ap.add_argument("--anchor", type=float, default=0., help="moving anchor (OG-anchor-move design, 12-06): at each night the weights are pulled this share back to the anchor")
ap.add_argument("--follow", type=float, default=.25, help="... and the anchor then moves this share toward the pulled weights")
ap.add_argument("--night", type=int, default=250, help="updates between nights")
a = ap.parse_args()
OUT = Path(os.environ.get("PUSH_OUT", "D:/ATANOR-experiments/2026-09-19/developmental-research/tools/bench/results")); tag = ("l28423_" if "28423" in os.environ.get("PUSH_CORE", "") else "") + f"push_mainline_grow{'_rounds' if P.ROUNDS else ''}{'_spoil' if P.SPOIL else ''}{'_sting' if P.STING else ''}{'_own' if OWN else ''}{'_hturn' if HOMETURN else ''}{'_diary' + str(a.diary) if a.diary else ''}{'_anchor' if a.anchor else ''}_h{a.home_every}_{a.seed}"


def body():
    os.environ.pop('S5_ECHO', None)                 # the D286 echo is a fixed, gradient-free supplement bound to the exact original file: it cannot grow
    return R.being(Path(os.environ['CORES']) / os.environ.get('PUSH_CORE', 'core_t7mb_128_28422.pt'))


def home_read(net, seed, n):
    g = t.Generator(device=R.DEV).manual_seed(seed); w = R.make('untold', n, g); R.place_free(w, g)
    fl, al = [], []
    with t.no_grad():
        R.roll(net, w, beat=lambda e: (fl.append(e.felt), al.append(e.al)))
    return dict(home_alive=round(float(w.alive.float().mean()), 4), home_meals=round(float((t.stack(fl, 1) > 0).float().sum(1).mean()), 3))


def push_read(net, seed, n):
    net.eval(); out = []
    for s in (seed, seed + 1):
        r, key = P.push_world(s, n); log = []; rl = []
        with t.no_grad():
            R.roll(net, r, beat=lambda e: (log.append((e.kind.clone(), e.felt.clone(), e.al.clone())), rl.append(r.rnd_act.clone())), beats=R.L - R.SHOW)
        kd, fl, al_ = t.stack([k for k, _, _ in log], 1).cpu(), t.stack([f for _, f, _ in log], 1).cpu(), t.stack([x for _, _, x in log], 1).cpu()
        row = P.read(kd, fl, al_, key.cpu())
        if P.ROUNDS:
            row.update(P.read_rounds(kd, al_, t.stack(rl, 1).cpu(), key.cpu(), r.la.cpu()))
        out.append(row)
    return {k: (round(sum(o[k] for o in out) / 2, 4) if isinstance(out[0][k], float) else sum(o[k] for o in out)) for k in out[0]}


class Diary:
    """A bounded store of lived lives (both worlds), kept by reservoir sampling: inputs, acts, felt, alive per beat. Each update one
    batch of them is relearnt by the same loss the being learns its lives by (foretelling in two streams + far head on the lived
    sum). Nothing in it is chosen by kind, world or outcome; it is a fixed-size notebook of what was lived (complementary systems)."""
    def __init__(s, K):
        s.K, s.seen, s.X, s.A, s.F, s.AL = K, 0, [], [], [], []
        s.g = t.Generator().manual_seed(a.seed + 7)

    def record(s):
        buf = []
        orig = R.roll
        def roll(net_, W, grad=False, act=None, beat=None, beats=None):
            def b2(e):
                buf.append((e.x.detach().half().cpu(), e.a.cpu(), e.felt.detach().cpu(), e.al.cpu()))
                if beat is not None: beat(e)
            return orig(net_, W, grad=grad, act=act, beat=b2, beats=beats)
        return buf, roll, orig

    def add(s, buf):
        X = t.stack([b[0] for b in buf], 1); A = t.stack([b[1] for b in buf], 1); F_ = t.stack([b[2] for b in buf], 1); AL = t.stack([b[3] for b in buf], 1)
        for i in range(X.shape[0]):
            s.seen += 1
            if len(s.X) < s.K:
                s.X.append(X[i]); s.A.append(A[i]); s.F.append(F_[i]); s.AL.append(AL[i])
            else:
                j = int(t.randint(0, s.seen, (1,), generator=s.g))
                if j < s.K:
                    s.X[j], s.A[j], s.F[j], s.AL[j] = X[i], A[i], F_[i], AL[i]

    def relearn(s, net, opt, B):
        if len(s.X) < B: return None
        idx = t.randperm(len(s.X), generator=s.g)[:B].tolist()
        X = t.stack([s.X[i] for i in idx], 1).float().to(R.DEV); A = t.stack([s.A[i] for i in idx], 1).to(R.DEV)        # [T, B, ...]
        rs = t.stack([s.F[i] for i in idx], 1).to(R.DEV); al = t.stack([s.AL[i] for i in idx], 1).float().to(R.DEV)
        h = t.zeros(B, net.hid, device=R.DEV); hs = []
        for k in range(X.shape[0]):
            h = net.cell(X[k], h); hs.append(t.cat([h, t.nn.functional.one_hot(A[k], R.ACTS).float() * al[k][:, None]], 1))
        H = t.stack(hs); P_ = net.fore(H[:-1], X[:-1]); tg = X[1:]; mk = al[:-1]
        e_ = ((P_ - tg) ** 2) / net.var()
        per = (e_[..., :R.NPIC].sum(-1) + e_[..., R.STORE + 1:R.STORE + 1 + R.ACTS].sum(-1)) / (R.NPIC + R.ACTS) + e_[..., R.FELT:R.STORE + 1].mean(-1)
        loss = (per * mk).sum() / mk.sum().clamp(min=1)
        fr = net.judge(H.detach(), X, learn=True)
        with t.no_grad():
            ahead = R.lam_target(t.zeros_like(rs), rs, al)
        loss = loss + (((fr - ahead) ** 2) * al).sum() / al.sum().clamp(min=1)
        opt.zero_grad(); loss.backward(); t.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        return float(loss.detach())


diary = Diary(a.diary) if a.diary else None; rl_loss = None
net = body()
if a.src:
    net.load_state_dict(t.load(a.src, map_location=R.DEV))
t.manual_seed(a.seed); g = t.Generator(device=R.DEV).manual_seed(a.seed); og = t.Generator(device=R.DEV).manual_seed(a.seed + 100000)
anc = {k: v.detach().clone() for k, v in net.named_parameters()} if a.anchor else None   # weights only (running sense statistics are not pulled)
opt = t.optim.Adam(net.parameters(), 1e-3); net.opt_far = t.optim.Adam(net.far.parameters(), 1e-3)
r0 = dict(update=0, **push_read(net, 352000, a.read_n // 2), **home_read(net, 353000, a.read_n)); print(json.dumps(r0), flush=True)
for u in range(1, a.updates + 1):
    net.train()
    home = a.home_every and u % a.home_every == 0
    if home:
        w = R.make('untold', a.n, g); R.place_free(w, g)
        if HOMETURN:   # home as the core was grown in it (--untoldturn .5): in half the lives what feeds changes once, at a beat in 64-128
            w.turn = t.where(t.rand(a.n, generator=g, device=R.DEV) < HOMETURN, t.randint(64, 128, (a.n,), generator=g, device=R.DEV), t.full((a.n,), 10 ** 6, device=R.DEV))
    else:
        w, _ = P.push_world(int(t.randint(0, 10 ** 8, (1,), generator=t.Generator().manual_seed(a.seed * 1000003 + u))), a.n)
    if diary is not None:
        buf, wrapped, orig = diary.record(); R.roll = wrapped
        o = R.live(net, w, g, learn=True, opt=opt, og=og)
        R.roll = orig; diary.add(buf); rl_loss = diary.relearn(net, opt, a.diary_b)
    else:
        o = R.live(net, w, g, learn=True, opt=opt, og=og)
    if anc is not None and u % a.night == 0:   # night: pull back toward the anchor, then the anchor follows (slow weights = the anchor)
        with t.no_grad():
            sd = dict(net.named_parameters())
            for k, v in anc.items():
                sd[k].add_(a.anchor * (v - sd[k])); v.add_(a.follow * (sd[k] - v))
    if u % a.log == 0 or u == a.updates:
        row = dict(update=u, foretell=round(o.get("foretell", float("nan")), 4), diary=(None if diary is None else dict(kept=len(diary.X), seen=diary.seen, relearn=rl_loss)), **push_read(net, 352000, a.read_n // 2), **home_read(net, 353000, a.read_n))
        print(json.dumps(row), flush=True)
        t.save(net.state_dict(), OUT / f"{tag}.pt")
