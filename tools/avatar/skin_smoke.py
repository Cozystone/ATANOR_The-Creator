"""Skin v1 checks (numbers only, short). From the being's checkout:
  CORES=<dir> PYTHONPATH=. AVATAR_SKIN=1 python <this file> [a b c d e f]      (default: all)
  python <this file> dump <out.npz>   - the fixed-seed dump the pre-edit reference ref/default_body_ref_1216.npz was made with
(a) wall pushes: head-on, at 45 deg, backing in (the body has no backward act: a 200 N push along its back, as a check tool)
(b) the peer pushing the being's side (placed by hand, driven straight at it), and the scripted guide nudging it; living vs wall
(c) hand act facing a box / a wall / the peer / nothing within reach
(d) entry identity with the 13-sense layout (avatar_smoke.b_identity)
(e) AVATAR_SKIN=0 in a fresh process reproduces the pre-edit reference exactly; AVATAR_SKIN=1 leaves the physics, pictures and
    outcomes of the same runs unchanged (only the body senses differ)
(f) cost of the skin per beat (N=128, random acts)"""
import hashlib, math, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import torch
import mujoco
import avatar_world as W

DEV = W.DEV; REF = HERE / "ref" / "default_body_ref_1216.npz"
ZN = ["F", "FL", "L", "BL", "B", "BR", "R", "FR"]                 # zones counter-clockwise from the front
acts = lambda w, k: torch.full((w.n,), k, dtype=torch.long, device=DEV)


def dump(path):
    """Verbatim the loop that made the pre-edit reference (body senses, picture hashes, qpos, step returns)."""
    out = {}
    for mode, beats, dark in (("none", 120, 0), ("guide", 200, 0), ("knower", 120, 0), ("guide", 60, W.DARK)):
        tag = f"{mode}_{dark}"
        w = W.World(8, seed=77, peer=mode, dark=dark)
        g = torch.Generator(device=DEV).manual_seed(5)
        B, P, Q, RR, K, D = [], [], [], [], [], []
        for t in range(beats):
            B.append(w.body().cpu().numpy()); pic = w.picture().cpu().numpy(); P.append(hashlib.sha1(pic.tobytes()).hexdigest())
            a = torch.randint(0, 9, (w.n,), generator=g, device=DEV)
            if mode == "none":
                a = torch.where(torch.rand(w.n, generator=g, device=DEV) < .4, torch.full_like(a, 1), a)
            r, k, d = w.step(a); RR.append(r.cpu().numpy()); K.append(k.cpu().numpy()); D.append(d.cpu().numpy()); Q.append(w.q.copy())
        out[tag + "_body"] = np.stack(B); out[tag + "_pic"] = np.array(P); out[tag + "_q"] = np.stack(Q); out[tag + "_r"] = np.stack(RR); out[tag + "_k"] = np.stack(K); out[tag + "_d"] = np.stack(D)
    np.savez(path, **out)


def empty(peer="none", **kw):
    """One life, no dark beats, boxes in three corners; peer parked outside unless placed."""
    w = W.World(1, dark=0, box_h=1.0, peer=peer, hungry=10 ** 9, **kw)               # hungry: the guide never starts on its own
    for j, p in enumerate(((.5, .5), (.5, 6.5), (6.5, 6.5))):
        w.set_box(0, j, *p)
    if peer != "none":
        w.d[0].qpos[5:8] = (-20, -20, 0); w.q[0, 5:8] = (-20, -20, 0)
    return w


def show(b):
    b = b[0].tolist(); z = b[2:10]
    fired = " ".join(f"{ZN[k]}={z[k]:.2f}" for k in range(8) if z[k] > .01) or "-"
    return f"zones[{fired}] head={b[10]:.2f} living={b[11]:.2f} hand={b[12]:.0f}"


def a_wall():
    print(f"(a) wall pushes (forward act 200 N; pressure = tanh(log(1 + f / {W.F0_SKIN:.0f} N) / {W.K_SKIN:.0f}); 'raw' = frame-mean force in N; zones counter-clockwise from the front: {' '.join(ZN)})")
    for name, x, y, yaw in (("head-on into the east wall", 6.0, 3.5, 0.), ("at 45 deg into the east wall (wall on its front-right)", 6.0, 3.5, 45.)):
        w = empty(); w.set_pose(0, x, y, math.radians(yaw)); rows = []
        for t in range(10):
            w.step(acts(w, 1)); rows.append(f"    beat {t}: {show(w.body())}  raw max {w.skin[0, :8].max():.0f} N, yaw {math.degrees(w.q[0, 2]):.0f}")
        print(f"  {name}:"); print("\n".join(rows))
    w = empty(); w.set_pose(0, 6.0, 3.5, math.pi); tb = mujoco.mj_name2id(w.m, mujoco.mjtObj.mjOBJ_BODY, "trunk")   # facing west, the wall behind it
    print("  backing into the east wall (check tool: 200 N along its back for 10 beats, then let go):")
    for t in range(12):
        w.d[0].xfrc_applied[tb, :3] = (200., 0., 0.) if t < 10 else 0.
        w.step(acts(w, 0))
        if t >= 5:
            print(f"    beat {t}: {show(w.body())}  raw back {w.skin[0, 4]:.0f} N, x {w.q[0, 0]:.3f}" + ("  (let go)" if t == 10 else ""))
    w.d[0].xfrc_applied[:] = 0
    w = empty(); w.set_pose(0, 3.5, 3.5, 0.); d = w.d[0]
    d.mocap_pos[0] = (3.5 + .10 + W.BOX, 3.5, .97 + .5)                               # check tool: a box held in the air, bottom at .97 m (above the trunk's top .95),
    print("  head zone (nothing in the world reaches the head - it sits inside the trunk's outline; check tool: a box held in the air at head height, 2 cm into the head):")
    for t in range(3):                                                                # its face 2 cm into the head (radius .12)
        w.step(acts(w, 0)); print(f"    beat {t}: {show(w.body())}  raw head {w.skin[0, 8]:.0f} N, x {w.q[0, 0]:.3f}")
    w = empty(); w.set_pose(0, 3.5, 3.5, 0.); w.step(acts(w, 1)); w.step(acts(w, 0))
    print(f"  open floor (forward then stay, nothing touching): {show(w.body())}")


def b_peer():
    print("(b) the peer pushing the being")
    for side, py, pyaw, expect in (("left", 3.5 + .9, -90., "L"), ("right", 3.5 - .9, 90., "R")):
        w = empty(peer="guide"); w.set_pose(0, 3.5, 3.5, 0.)
        d = w.d[0]; d.qpos[5:8] = (3.5, py, math.radians(pyaw)); d.qvel[:] = 0; mujoco.mj_forward(w.m, d); w.q[0] = d.qpos; w._sync()
        orig = w._peer
        w._peer = lambda c, al: c.__setitem__((slice(None), 4), .8 * W.F_FWD)          # scripted for the check: the peer walks straight at it (the guide's nudge force)
        print(f"  peer placed on the being's {side}, walking into it at the guide's nudge force (expect zone {expect}):")
        for t in range(6):
            w.step(acts(w, 0)); print(f"    beat {t}: {show(w.body())}  raw living {w.skin[0, 9]:.0f} N, being moved {np.hypot(w.q[0, 0] - 3.5, w.q[0, 1] - 3.5):.2f} m")
        w._peer = orig
    n = 64; w = W.World(n, seed=21, peer="guide", dark=0, store0=1.); lv, wall, zone_hist = [], [], np.zeros(8)
    for t in range(300):
        w.step(acts(w, 0)); b = w.body().cpu().numpy(); lv.append(b[:, 11]); live_on = b[:, 11] > .05
        zone_hist += (b[live_on, 2:10] > .05).sum(0)
    lv = np.array(lv)
    print(f"  scripted guide, being still, {n} lives x 300 beats: beats with living > .05: {(lv > .05).mean():.3f}; living when it fires: mean {lv[lv > .05].mean():.2f}, max {lv.max():.2f}; zones firing with it (beats): " + " ".join(f"{ZN[k]} {int(zone_hist[k])}" for k in range(8)))
    w = empty(); w.set_pose(0, 6.0, 3.5, 0.); mx = 0.
    for _ in range(10):
        w.step(acts(w, 1)); mx = max(mx, float(w.body()[0, 11]))
    w2 = W.World(32, seed=5, dark=0); mx2 = 0.; anyp = 0.; g = torch.Generator(device=DEV).manual_seed(1)
    for _ in range(150):
        w2.step(torch.where(torch.rand(32, generator=g, device=DEV) < .5, 1, torch.randint(0, 9, (32,), generator=g, device=DEV))); b = w2.body(); mx2 = max(mx2, float(b[:, 11].max())); anyp = max(anyp, float(b[:, 2:10].max()))
    print(f"  living during the head-on wall push: max {mx:.3f}; no peer, 32 random lives x 150 beats (walls and boxes): living max {mx2:.3f} while pressure max {anyp:.2f}")


def c_hand():
    print(f"(c) hand act (REACH {W.REACH} m from the trunk centre)")
    cases = []
    w = empty(); w.set_pose(0, 1.0, 3.5, 0.); w.set_box(0, 0, 1.0 + .5 + W.BOX, 3.5); cases.append(("a box, near face .5 m ahead", w))
    w = empty(); w.set_pose(0, 6.2, 3.5, 0.); cases.append(("the east wall .8 m ahead", w))
    w = empty(peer="guide"); w.set_pose(0, 3.5, 3.5, 0.); d = w.d[0]; d.qpos[5:8] = (4.5, 3.5, math.pi); mujoco.mj_forward(w.m, d); w.q[0] = d.qpos; w._sync(); cases.append(("the peer, its body .75 m ahead", w))
    w = empty(); w.set_pose(0, 3.5, 3.5, 0.); cases.append(("nothing (wall 3.5 m ahead)", w))
    w = empty(); w.set_pose(0, 1.0, 3.5, 0.); w.set_box(0, 0, 1.0 + 1.5 + W.BOX, 3.5); cases.append(("a box 1.5 m ahead (beyond reach)", w))
    for name, w in cases:
        box0, q0 = w.boxn.copy(), w.q.copy(); s0 = float(w.store[0])
        r, kind, _ = w.step(acts(w, 4)); h1 = float(w.body()[0, 12]); w.step(acts(w, 0)); h2 = float(w.body()[0, 12])
        print(f"  facing {name}: hand {h1:.0f} (next beat, no hand act: {h2:.0f}) | box touched {int(kind[0])}, boxes re-placed {int((np.abs(w.boxn - box0).max(-1) > 1e-9).sum())}, felt {float(r[0]) * 10:+.3f}, body moved {np.abs(w.q[0, :3] - q0[0, :3]).max():.4f}")
    w = W.World(1, dark=W.DARK); w.step(acts(w, 4)); print(f"  on the dark screen (acts move nothing): hand {float(w.body()[0, 12]):.0f}")


def d_identity():
    print(f"(d) entry identity, {W.NB} body senses")
    import avatar_smoke as S
    S.b_identity()


def e_default():
    print("(e) default path vs the pre-edit reference")
    ref = np.load(REF); res = {}
    for skin in ("0", "1"):
        out = HERE / "ref" / f"_now_skin{skin}.npz"; env = dict(os.environ, AVATAR_SKIN=skin)
        subprocess.run([sys.executable, __file__, "dump", str(out)], env=env, check=True)
        with np.load(out) as z:
            now = {k: z[k] for k in z.files}
        same = {k: bool(np.array_equal(ref[k], now[k])) for k in ref.files}
        if skin == "0":
            print(f"  AVATAR_SKIN=0: {sum(same.values())}/{len(same)} arrays identical (body senses, picture hashes, qpos, felt, box touched, died; 4 runs, 500 batch beats)" + ("" if all(same.values()) else f"  DIFFER: {[k for k, v in same.items() if not v]}"))
        else:
            nb = [k for k in ref.files if not k.endswith("_body")]; ok = [k for k in nb if same[k]]
            dq = max(float(np.abs(ref[k] - now[k]).max()) for k in ref.files if k.endswith("_q"))
            print(f"  AVATAR_SKIN=1: {len(ok)}/{len(nb)} non-body arrays identical (pictures, qpos, felt, touches, deaths); max |qpos diff| {dq:.1e}; body shape {now['guide_0_body'].shape}; old neck channels identical: {all(np.array_equal(ref[k][..., :2], now[k][..., :2]) for k in ref.files if k.endswith('_body'))}")
        out.unlink()


def f_cost():
    print("(f) cost of a beat, N=128, random acts")
    g = torch.Generator(device=DEV).manual_seed(3); w = W.World(128, seed=5, dark=0, peer="guide")
    for _ in range(3):
        w.step(torch.randint(0, 9, (128,), generator=g, device=DEV))
    t0 = time.time()
    for _ in range(30):
        w.body(); w.step(torch.randint(0, 9, (128,), generator=g, device=DEV))
    print(f"  skin {'on' if W.SKIN else 'off'}: {1000 * (time.time() - t0) / 30:.1f} ms a beat (GPU shared)")


if __name__ == "__main__":
    if sys.argv[1:2] == ["dump"]:
        dump(sys.argv[2]); sys.exit()
    which = sys.argv[1:] or list("abcdef")
    if "e" in which: e_default()
    if "f" in which: f_cost()
    if not W.SKIN:
        print("AVATAR_SKIN=1 is needed for checks a-d"); sys.exit()
    if "a" in which: a_wall()
    if "b" in which: b_peer()
    if "c" in which: c_hand()
    if "d" in which: d_identity()
