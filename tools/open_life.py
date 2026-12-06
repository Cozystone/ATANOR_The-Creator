"""OL1 (atanor_os/WORLD_A_PROTOCOL.md): the open line - a life that can be gone back to. The being let loose in the open space of the
viewer (no lack, no task, six orbs that roll when pushed), nothing added to it or to the world; what it was given and what it did
are copied beat by beat, the judge's ledger (where the orbs really were, what it could have done) is kept apart, and checkpoints
are left at the start, on the way and at the end. Nothing here is a pass bar.
  PYTHONPATH=. python -m tools.open_life OUT_DIR --being DIR [--beats 6000 --record 1]            (a day)
  PYTHONPATH=. python -m tools.open_life OUT_DIR --being DIR --episodes 8 --beats 300 --tag lived  (the first minutes of a next day)"""
import argparse, hashlib, json, os, time
import numpy as np, torch
from tools.need_fork import place, DEV
from tools.a1_channel import V2
from tools.l1_life import make
from tools.s4_kin import being
from atanor_os.emerge.room_body import RoomBody
from atanor_os.emerge.room3d_gpu import FLOOR

ORB = 4


def space():
    g = np.full((16, 16), "."); g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = "#"; g[1, 1] = "w"; g[1, 2] = g[2, 1] = g[2, 2] = "#"; g[1, 14] = "f"; g[1, 13] = g[2, 14] = g[2, 13] = "#"
    return ["".join(r) for r in g], dict(x0=8.5, ys=8.5, layout="free", mirror=False)


def live(a, path, beats, seed, start=None, record=True, ckpt_dir=None, ckpt_every=2000, restore_full=False, block_push_at=None, initial_orbs=None, sticky=False, archive=None):
    rows, info = space(); torch.manual_seed(seed); B = make(rows, 1, seed, 0.0); O, Mi = being(B, 1, path); w = B.w; G = Mi.going; one = torch.ones(1, dtype=torch.bool, device=DEV)
    if restore_full:
        missing = Mi.load_life(f"{path}/life.pt")
        if missing:
            raise RuntimeError(f"Incomplete life restoration: {missing}")
    B.w.store[:] = 1.0; place(B, info)
    if a.lp:                                                             # DL1: the second bedrock the roadmap names (progress of its own learning), the same for every being of the test
        Mi.lp = a.lp
    yoke = np.load(a.yoke)["orbs"] if a.yoke else None                    # DL1: a life where the orbs move as they did in another's life, whatever this body does
    if start is not None:                                                 # a given place and heading to begin from (the next day's first minutes)
        w.pos[0, 0], w.pos[0, 1], w.head[0] = start
    O.reset(one); Mi.begin(one); Mi.prev = None; rs = np.random.RandomState(a.orbs); orbs = []
    if initial_orbs is not None:
        if a.noorbs or len(initial_orbs) != a.norbs:
            raise ValueError("Initial configuration and orb count disagree")
        for ox, oy in initial_orbs:
            if int(w.map[0, ox, oy]) != FLOOR:
                raise ValueError("An orb requires an empty floor cell")
            orbs.append((ox, oy))
            w.map[0, ox, oy] = ORB
    while len(orbs) < (0 if a.noorbs else a.norbs):
        c = (int(rs.randint(3, 13)), int(rs.randint(4, 13)))
        if int(w.map[0, c[0], c[1]]) == FLOOR and c not in orbs and c != (8, 8) and (start is None or abs(c[0] - start[0]) + abs(c[1] - start[1]) > 1.5):
            orbs.append(c); w.map[0, c[0], c[1]] = ORB
    vel = [None] * len(orbs); x = O(B.raw()); H = hashlib.sha256(); R = {k: [] for k in ("x", "act", "sense", "pos", "head", "orbs", "pushed", "orb_in_view", "nearest", "could_push", "tried_push")}

    def save(t):
        if ckpt_dir:
            d = f"{ckpt_dir}/ck_{t}"; os.makedirs(d, exist_ok=True); torch.save(Mi.going.state(), f"{d}/going.pt"); Mi.save(f"{d}/mind.pt")
    touching = False
    armed = False
    save(0)
    for t in range(beats):
        act = Mi.choose(x); B.step(act); hq = float(w.head[0]); dx, dy = int(round(np.cos(hq))), int(round(np.sin(hq))); px, py = int(w.pos[0, 0]), int(w.pos[0, 1])
        doing = int(B.hand[act[0]]) == 2 or int(B.legs[act[0]]) in (1, 5); facing = any((ox, oy) == (px + dx, py + dy) for ox, oy in orbs) and bool(dx or dy); pushed = False
        if yoke is not None:                                              # the orbs go where they went in the other life; this body's pushes move nothing
            for (ox, oy) in orbs:
                w.map[0, ox, oy] = FLOOR
            new = [tuple(int(v) for v in c) for c in yoke[min(t, len(yoke) - 1)]]; orbs = [c if c != (px, py) else orbs[j] for j, c in enumerate(new)]
            for (ox, oy) in orbs:
                w.map[0, ox, oy] = ORB
        for j, (ox, oy) in enumerate(orbs if yoke is None else []):      # the orbs' own physics, as in the viewer
            if doing and (dx or dy) and (ox, oy) == (px + dx, py + dy):
                pushed = True
                if sticky:
                    if not touching and armed:
                        vel[j] = [dx, dy, 3]
                    armed = True
                else:
                    vel[j] = None if t == block_push_at else [dx, dy, 3]
            if vel[j]:
                vx, vy, left = vel[j]; nx, ny = ox + vx, oy + vy
                if int(w.map[0, nx, ny]) == FLOOR and (nx, ny) != (px, py):
                    w.map[0, ox, oy] = FLOOR; w.map[0, nx, ny] = ORB; orbs[j] = (nx, ny); vel[j] = [vx, vy, left - 1] if left > 1 else None
                else:
                    vel[j] = None
        touching = facing and doing
        rw = B.raw(); x2 = O(rw); H.update(act.cpu().numpy().tobytes()); H.update(x2.detach().cpu().numpy().tobytes())
        if record:                                                        # a copy of what it was given and did; the judge's ledger apart (true places, what it could have done)
            kind, dist = w.cast(w.head[:, None] + B.cols[None], step=0.05); seen = kind[0] == ORB
            R["x"].append(x2[0].detach().cpu().numpy().astype(np.float16)); R["act"].append(int(act[0]))
            R["sense"].append(torch.cat([rw[0], rw[1], rw[2], rw[3], rw[4], rw[5], torch.nn.functional.adaptive_avg_pool2d(rw[6].float().mean(-1)[:, None], (4, 6)).flatten(1)], 1)[0].cpu().numpy().astype(np.float16))
            R["pos"].append(w.pos[0].cpu().numpy().copy()); R["head"].append(hq); R["orbs"].append(np.array(orbs).reshape(-1, 2)); R["pushed"].append(pushed); R["orb_in_view"].append(bool(seen.any()))
            R["nearest"].append(float(min([np.hypot(ox + 0.5 - float(w.pos[0, 0]), oy + 0.5 - float(w.pos[0, 1])) for ox, oy in orbs] or [99.0]))); R["could_push"].append(bool(facing)); R["tried_push"].append(bool(facing and doing))
        Mi.after(x, act, x2, torch.zeros(1, dtype=torch.bool, device=DEV), torch.zeros(1, dtype=torch.bool, device=DEV)); x = x2
        if (t + 1) % 1000 == 0:
            G.learn()
            if hasattr(Mi, "rest"):
                Mi.rest()
            with torch.enable_grad():
                Mi.wo.learn(n=max(1, 2500 // max(1, getattr(Mi.wo, "per_call", 1))))
        if (t + 1) % ckpt_every == 0 or t + 1 == beats:
            save(t + 1)
    if archive is not None:
        from tools.native_being import save_being
        from tools.pair_fork import PairLifeFork
        state = dict(B=B, O=O, Mi=Mi, x=x, t=beats, orbs=orbs, velocity=vel,
                     touching=touching, armed=armed, sticky=sticky)
        save_being(archive, state, PairLifeFork(state,torch.default_generator,None),np.random.default_rng(seed),
                   dict(seed=seed, beats=beats, parent=str(path), replay=a.yoke))
    return {k: np.array(v) for k, v in R.items()}, H.hexdigest(), B


def describe(R, B):
    pos = R["pos"]; step = np.linalg.norm(np.diff(pos, axis=0), axis=1); act = R["act"]; legs = B.legs.cpu().numpy()[act]; hand = B.hand.cpu().numpy()[act]; neck = B.neck.cpu().numpy()[act]; pu = np.nonzero(R["pushed"])[0]
    return dict(beats=len(act), pushes=int(R["pushed"].sum()), first_push_at=(int(pu[0]) if len(pu) else None), beats_with_an_orb_in_view=int(R["orb_in_view"].sum()), beats_it_could_have_pushed=int(R["could_push"].sum()), beats_it_tried_at_a_chance=int(R["tried_push"].sum()), tried_per_chance=round(float(R["tried_push"].sum() / max(R["could_push"].sum(), 1)), 3),
                pushes_per_chance=round(float(R["pushed"].sum() / max(R["could_push"].sum(), 1)), 3), share_of_beats_moving=round(float((step > 0.02).mean()), 3), distance_walked=round(float(step.sum()), 1), cells_visited=int(len(set(map(tuple, pos.astype(int))))),
                mean_distance_to_nearest_orb=round(float(R["nearest"].mean()), 2), share_of_beats_within_2_of_an_orb=round(float((R["nearest"] < 2).mean()), 3), share_legs_still=round(float((legs == 0).mean()), 3), share_hand_reaching=round(float((hand == 2).mean()), 3),
                share_neck_turning=round(float(((neck == 1) | (neck == 2)).mean()), 3), orbs_moved_from_start=int((R["orbs"][0] != R["orbs"][-1]).any(1).sum()) if R["orbs"].size else 0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--being", required=True); ap.add_argument("--beats", type=int, default=6000); ap.add_argument("--seed", type=int, default=9971); ap.add_argument("--orbs", type=int, default=9104)
    ap.add_argument("--record", type=int, default=1); ap.add_argument("--episodes", type=int, default=0); ap.add_argument("--tag", default="day"); ap.add_argument("--eye", type=float, default=1.1); ap.add_argument("--noorbs", type=int, default=0); ap.add_argument("--norbs", type=int, default=6); ap.add_argument("--lp", type=float, default=0.0); ap.add_argument("--yoke", default="")
    a = ap.parse_args(); V2["on"] = True; RoomBody.default_cues = True; RoomBody.default_eye = a.eye; os.makedirs(a.out, exist_ok=True); t0 = time.time(); assert not 7701 <= a.seed <= 7712
    if a.episodes:                                                        # the first minutes of a next day: the same starts for whoever is put there
        rs = np.random.RandomState(4242); out = []
        for e in range(a.episodes):
            st = (float(rs.uniform(4, 12)), float(rs.uniform(5, 12)), float(rs.uniform(0, 2 * np.pi))); R, h, B = live(a, a.being, a.beats, a.seed + 100 + e, start=st); d = describe(R, B); d["start"] = [round(v, 2) for v in st]; out.append(d)
            np.savez_compressed(f"{a.out}/{a.tag}_ep{e}.npz", **R); print(a.tag, e, json.dumps(d), flush=True)
        json.dump(dict(protocol="atanor_os/WORLD_A_PROTOCOL.md OL1", tag=a.tag, being=a.being, episodes=out, seconds=round(time.time() - t0)), open(f"{a.out}/{a.tag}_episodes.json", "w"), indent=1); return
    R, h, B = live(a, a.being, a.beats, a.seed, record=bool(a.record), ckpt_dir=a.out if a.record else None)
    r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md OL1", being=a.being, beats=a.beats, seed=a.seed, recorded=bool(a.record), trajectory_sha256=h, seconds=round(time.time() - t0))
    if a.record:
        np.savez_compressed(f"{a.out}/{a.tag}_record.npz", **R); r["whole_day"] = describe(R, B); n = len(R["act"]) // 1000
        r["by_thousand"] = [describe({k: v[i * 1000:(i + 1) * 1000] for k, v in R.items()}, B) for i in range(n)]
    print(json.dumps({k: v for k, v in r.items() if k != "by_thousand"}), flush=True); json.dump(r, open(f"{a.out}/{a.tag}{'' if a.record else '_norecord'}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
