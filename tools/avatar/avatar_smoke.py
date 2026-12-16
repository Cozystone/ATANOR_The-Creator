"""Avatar v0 checks (numbers only; no long runs). From the being's checkout:
  CORES=<dir> PYTHONPATH=. python <this file> [a b c d e f]      (default: all)"""
import math, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
import move_in as M
import avatar_world as W
from tools import og3_room as O
from atanor_os.emerge import room3d_gpu as G

R, DEV = M.R, M.DEV
PNG = Path("experiments/avatar_views.png")
which = sys.argv[1:] or list("abcdef"); deg = math.degrees
acts = lambda w, k: torch.full((w.n,), k, dtype=torch.long, device=DEV)


def empty(box_h=1.0, **kw):
    """One life, no dark beats, boxes out of the way in three corners, body in the middle facing +x."""
    w = W.World(1, dark=0, box_h=box_h, **kw)
    for j, p in enumerate(((.5, .5), (.5, 6.5), (6.5, 6.5))):
        w.set_box(0, j, *p)
    w.set_pose(0, 1.5, 3.5, 0.); return w


def a_physics():
    print("(a) physics")
    w = empty(); xs = [w.q[0, 0]]
    for t in range(50):
        w.step(acts(w, 1 if t < 20 else 0)); xs.append(w.q[0, 0])
    xs = np.array(xs); v = np.diff(xs) / .1
    print(f"  forward 2 s then stay: speed after 0.1 / 0.5 / 2 s = {v[0]:.2f} / {v[4]:.2f} / {v[19]:.2f} m/s; went {xs[20] - xs[0]:.2f} m; after letting go it slid {xs[-1] - xs[20]:.3f} m, speed 0.5 s later {v[25]:.3f}, 3 s later {v[-1]:.4f} m/s")
    w = empty(); w.step(acts(w, 1)); one = w.q[0, 0] - 1.5
    for _ in range(20):
        w.step(acts(w, 0))
    print(f"  one forward beat: {one:.3f} m in the beat, {w.q[0, 0] - 1.5:.3f} m in all")
    w = empty(); ys = [0.]
    for t in range(30):
        w.step(acts(w, 2 if t < 10 else 0)); ys.append(w.q[0, 2])
    print(f"  trunk left 1 s then stay: turned {deg(ys[10]):.1f} deg (rate at the end {deg(ys[10] - ys[9]) / .1:.0f} deg/s), coasted {deg(ys[-1] - ys[10]):.1f} deg more")
    w = empty()
    for t in range(20):
        w.step(acts(w, 2 if t < 1 else 0))
    print(f"  one trunk-left beat: {deg(w.q[0, 2]):.1f} deg in all")
    for name, k, j in (("gaze left", 5, 3), ("gaze right", 6, 3), ("gaze down", 7, 4), ("gaze up", 8, 4)):
        w = empty(); tr = []
        for t in range(60):
            w.step(acts(w, k if t < 20 else 0)); tr.append(w.q[0, j])
        w2 = empty(); w2.step(acts(w2, k)); p1 = w2.q[0, j]
        for _ in range(4):
            w2.step(acts(w2, 0))
        print(f"  {name}: held 2 s -> {deg(tr[19]):.1f} deg (trunk yaw moved {deg(w.q[0, 2]):.2f}); 1 s / 4 s after letting go {deg(tr[29]):.1f} / {deg(tr[59]):.1f} deg; one beat: {deg(p1):.1f} deg in the beat, {deg(w2.q[0, j]):.1f} deg 0.4 s later")
    w = empty(); gnd = G.GROUND.to(DEV)
    for p in (-15, 0, 15, 30):
        w.set_pose(0, 1.5, 3.5, 0., pitch=math.radians(p)); img = w.picture()[0]
        fl = (img[:, :, 32] - gnd[:, None]).abs().sum(0) < 1e-4; row = int(fl.float().argmax()) if fl.any() else "none"
        print(f"  pitch {p:+d} deg: the floor begins at row {row} of 40 in the middle column (level horizon {O.HOR})")
    w = empty(); w.set_pose(0, 6.0, 3.5, 0.)
    for _ in range(10):
        w.step(acts(w, 1))
    print(f"  pushing into the east wall 1 s: x = {w.q[0, 0]:.3f} (wall at 7, trunk radius {W.R_BODY}); body senses [neck yaw, pitch, touch front right back left] = {[round(float(v), 2) for v in w.body()[0]]}")
    for name, y, yaw in (("south wall on its right", .6, -30), ("north wall on its left", 6.4, 30)):
        w.set_pose(0, 3.0, y, math.radians(yaw)); seq = []
        for _ in range(8):
            w.step(acts(w, 1)); seq.append([round(float(v), 1) for v in w.body()[0, 2:]])
        print(f"  driving slantwise (30 deg) into the {name}, touch [front right back left] beat by beat from first contact: {[q for q in seq if any(q)][:4]} (wall friction then turns the trunk to face the wall: yaw {deg(w.q[0, 2]):.0f} deg)")
    from PIL import Image
    rows = []
    for bh in (1.0, .4):
        for p in (0, 30):
            tiles = []; line = []
            for dist in (1.5, 1.2, .8, .3):
                w = empty(box_h=bh); w.set_pose(0, 1.0, 3.5, 0., pitch=math.radians(p)); base = w.picture()
                w.set_box(0, 0, 1.0 + dist + W.BOX, 3.5); img = w.picture(); px = int(((img - base).abs().sum(1) > 1e-4).sum())
                r, kind, _ = w.step(acts(w, 4)); line.append(f"{dist} m: {px} px, hand {'touches' if int(kind[0]) == 0 else 'misses'}")
                tiles.append((img[0].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype("uint8"))
            print(f"  box {bh} m high, pitch {p:+d} deg, near face at " + "; ".join(line)); rows.append(np.concatenate(tiles, 1))
    a = np.concatenate(rows, 0); PNG.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).resize((a.shape[1] * 4, a.shape[0] * 4), Image.NEAREST).save(PNG)
    print(f"  saved {PNG}  (rows: box 1.0 m level / 30 down, box 0.4 m level / 30 down; columns: 1.5, 1.2, 0.8, 0.3 m)")


def b_identity():
    print("(b) entry identity")
    net0 = M.load(); net = M.enter(M.load()); g = torch.Generator(device=DEV).manual_seed(1); n = 512
    h = torch.tanh(torch.randn(n, net.hid, generator=g, device=DEV))
    x0 = torch.cat([torch.rand(n, R.NPIC, generator=g, device=DEV), torch.randn(n, 1, generator=g, device=DEV), torch.rand(n, 1, generator=g, device=DEV),
                    torch.eye(M.A0, device=DEV)[torch.randint(0, M.A0, (n,), generator=g, device=DEV)]], 1)
    x9 = torch.cat([x0, torch.randn(n, M.NX9 - M.NX0, generator=g, device=DEV)], 1)       # any values on the new channels
    with torch.no_grad():
        l0 = net0.logits(h, x0); l9 = M.logits9(net, h, x9); h0 = net0.cell(x0, h); h9 = net.cell(x9, h)
        ha0 = torch.cat([h, torch.eye(M.A0, device=DEV)[:1].expand(n, -1)], 1); ha9 = torch.cat([h, torch.eye(M.A9, device=DEV)[:1].expand(n, -1)], 1)
        f0 = net0.fore(ha0, x0); f9 = net.fore(ha9, x9)
    print(f"  shapes: cell in {net.cell.weight_ih.shape[1]}, pre in {net.pre[0].in_features} out {net.pre[2].out_features}, far in {net.far[0].in_features}, m1 {tuple(net.m1.shape)}, logits {tuple(l9.shape)}")
    print(f"  max |diff| on {n} random states: logits of acts 0-4 {float((l9[:, :5] - l0).abs().max()):.2e} | next state {float((h9 - h0).abs().max()):.2e} | foretold old senses {float((f9[:, :M.NX0] - f0).abs().max()):.2e} | foretold new senses max |.| {float(f9[:, M.NX0:].abs().max()):.1e}")
    print(f"  size of the logits there: mean |.| {float(l0.abs().mean()):.3f}; new acts 5-8 all equal each other: {float((l9[:, 5:] - l9[:, 5:6]).abs().max()):.1e} (the value of 'no act named'); share of states where a new act is the best: {float((l9.argmax(1) >= 5).float().mean()):.3f}")
    print(f"  m2 of new channels {net.m2[M.NX0:].tolist()[:3]}..., m1 {net.m1[M.NX0:].tolist()[:3]}...")


def c_speed():
    print("(c) throughput (picture and body senses rendered every beat; random acts)")
    g = torch.Generator(device=DEV).manual_seed(3); out = {}
    for n, beats in ((64, 120), (256, 40)):
        w = W.World(n, seed=5, dark=0)
        for _ in range(5):
            w.picture(); w.step(torch.randint(0, 9, (n,), generator=g, device=DEV))
        torch.cuda.synchronize(); t0 = time.time(); tp = 0.
        for _ in range(beats):
            t1 = time.time(); w.picture(); w.body(); torch.cuda.synchronize(); tp += time.time() - t1
            w.step(torch.randint(0, 9, (n,), generator=g, device=DEV))
        torch.cuda.synchronize(); dt = time.time() - t0; out[n] = dt / beats
        print(f"  N={n}: {beats / dt:.1f} batch beats/s = {n * beats / dt:.0f} life-beats/s = {n * beats * W.BEAT / dt:.0f} frames/s = {n * beats * W.BEAT * W.FRAME / dt:.0f} physics steps/s  (picture + senses {1000 * tp / beats:.1f} ms of {1000 * dt / beats:.1f} ms a beat; {w.threads} threads)")
    return out


def d_life(n=16):
    print(f"(d) one life batch, N={n}, the being as it entered (its own best act every beat)")
    for name, act in (("all 9 acts", None), ("reference: only its old five acts offered", lambda t, lg, x, h: lg[:, :5].argmax(1))):
        net = M.enter(M.load()); w = W.World(n, seed=11); A = []; t0 = time.time(); q0 = w.q[:, :2].copy()
        M.roll(net, w, act=act, beat=lambda b: A.append(torch.where(b.al, b.a, torch.full_like(b.a, -1))))
        A = torch.stack(A)[W.DARK:]; lived = (A >= 0).sum().clamp(min=1)
        print(f"  {name}: alive at the end {float(w.alive.float().mean()):.3f} | meals a life {float(w.meals.mean()):.2f} | harming touches {float(w.harms.mean()):.2f} | ended {np.linalg.norm(w.q[:, :2] - q0, axis=1).mean():.2f} m from its start | {time.time() - t0:.1f} s")
        print("    share of each act (lit beats it lived): " + ", ".join(f"{k}:{float((A == k).sum() / lived):.3f}" for k in range(9)))


def e_grow(sec_beat, n=16):
    print(f"(e) three grow_steps, N={n}")
    net = M.enter(M.load()); opt = M.optim(net); g = torch.Generator(device=DEV).manual_seed(7); net.train()
    w_new = lambda: float((net.cell.weight_ih[:, M.NX0:].abs().sum() + net.pre[0].weight[:, net.hid + M.A0:].abs().sum() + net.pre[2].weight[M.NX0:].abs().sum() + net.far[0].weight[:, net.hid + M.A0:].abs().sum()).detach())
    print(f"  sum |new weights| before: {w_new():.4f}")
    for u in range(3):
        t0 = time.time(); lives = M.live(net, W.World(n, seed=100 + u), g); t1 = time.time(); o = M.grow_step(net, opt, lives); torch.cuda.synchronize(); t2 = time.time()
        A = lives["A"][W.DARK:]; print(f"  step {u + 1}: " + ", ".join(f"{k} {v:.4f}" for k, v in o.items()) + f" | finite {all(math.isfinite(v) for v in o.values())} | new acts taken {float((A >= 5).float().mean()):.3f} | living {t1 - t0:.1f} s, learning {t2 - t1:.2f} s | sum |new weights| {w_new():.4f}")
    if sec_beat:
        X = lives["X"]; big = dict(X=X.repeat(1, 4, 1), A=lives["A"].repeat(1, 4), F=lives["F"].repeat(1, 4), AL=lives["AL"].repeat(1, 4))    # 64 lives (the 16 just lived, four times) to time the learning
        torch.cuda.synchronize(); t0 = time.time(); M.grow_step(net, opt, big); torch.cuda.synchronize(); gs = time.time() - t0
        h = torch.zeros(256, net.hid, device=DEV); x = X[40].repeat(16, 1); torch.cuda.synchronize(); t0 = time.time()
        for _ in range(50):
            M.logits9(net, net.cell(x, h), x)
        torch.cuda.synchronize(); think = (time.time() - t0) / 50
        print(f"  estimate for one growth update of 256 lives: living 384 x ({1000 * sec_beat[256]:.0f} ms world + {1000 * think:.1f} ms being) = {384 * (sec_beat[256] + think):.0f} s, learning about {gs:.1f} s (64 lives) to {4 * gs:.1f} s (x4) -> about {384 * (sec_beat[256] + think) + 4 * gs:.0f} s an update (GPU shared with other runs right now)")


def f_peer(n=64):
    print(f"(f) peer modes, N={n}, no being in the body")
    def run(mode, how, until=None, seed=21):
        w = W.World(n, seed=seed, peer=mode, peer_until=until, store0=1. if how == "still" else .5); g = torch.Generator(device=DEV).manual_seed(seed); ar = np.arange(n)
        dfood, dpeer, tch, back = [], [], [], []; t0 = time.time(); food = lambda: np.linalg.norm(w.q[:, :2] - w.boxn[ar, w.food], axis=1); d0 = food()
        for t in range(W.L):
            w.step(torch.randint(0, 9, (n,), generator=g, device=DEV) if how == "random" else acts(w, 0)); al = w.alive.cpu().numpy()
            if t == (300 if how == "still" else 150):
                d150 = food()
            if t >= W.DARK and al.any():
                dpeer.append(np.linalg.norm(w.q[:, 5:7] - w.boxn[ar, w.food], axis=1)[al].mean()); tch.append((w.touch[al] > 1).any(1).mean()); back.append((w.touch[al, 2] > 1).mean())
        return dict(alive=float(w.alive.float().mean()), meals=float(w.meals.mean()), fed_once=float((w.meals > 0).float().mean()), harms=float(w.harms.mean()), d0=d0.mean(), d150=d150.mean(), near=(d150 < W.BOX + .6).mean(),
                    d_peer_food=float(np.mean(dpeer[-50:])), touch=float(np.mean(tch)), touch_back=float(np.mean(back)), sec=time.time() - t0, w=w)
    for how in ("still", "random"):
        print(f"  body acts: {how}" + (" (store starts full so it lasts 333 beats; it never uses its hand, so no meals: shows the nudging alone; distance read at beat 300)" if how == "still" else " (uniform over the 9 acts; store starts at .5 as in a life: it lasts 167 beats unfed; distance read at beat 150)"))
        for mode in ("none", "knower", "guide"):
            for seed in (21, 22):
                o = run(mode, how, seed=seed)
                print(f"    {mode:6s} seed {seed}: fed at least once {o['fed_once']:.3f} | meals a life {o['meals']:.2f} | harming touches {o['harms']:.2f} | alive at end {o['alive']:.3f} | body-food distance at start {o['d0']:.2f} m, at beat 300 / 150 {o['d150']:.2f} m (within reach of it {o['near']:.2f}) | peer-food distance (last 5 s alive) {o['d_peer_food']:.2f} m | beats with any touch {o['touch']:.3f}, touched from behind {o['touch_back']:.3f} | {o['sec']:.0f} s")
    o = run("guide", "random", until=100); w = o["w"]
    print(f"  guide taken out at beat 100 (random body): peer present at the end {bool(w.peer_on.any())}, peer parked at {w.q[0, 5:7].tolist()}, in any picture ray {bool(torch.isfinite(w._rays(w.eye, w.gaze[:, None])[2]).any())} | fed at least once {o['fed_once']:.3f}, meals {o['meals']:.2f}")


if __name__ == "__main__":
    sb = None
    if "a" in which: a_physics()
    if "b" in which: b_identity()
    if "c" in which: sb = c_speed()
    if "d" in which: d_life()
    if "e" in which: e_grow(sb)
    if "f" in which: f_peer()
