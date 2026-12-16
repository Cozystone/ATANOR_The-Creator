"""Native MuJoCo window (not the browser): the being living in avatar v0, in real time (one brain beat = 0.1 s).
The camera follows the being; its own eye picture is shown in the window's corner; the being is reloaded from the newest growth
checkpoint at the start of every life. env AVATAR_CKPT (default: tools/bench/results/avatar_none_1.pt), AVATAR_PEER (none|knower|guide).
Run from Astra's branch root: CORES=<dir> PYTHONPATH=. python <this file>
"""
import os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch, mujoco, mujoco.viewer
import torch.nn.functional as F
import move_in as M, avatar_world as W

CKPT = Path(os.environ.get("AVATAR_CKPT", "D:/ATANOR-experiments/2026-09-19/developmental-research/tools/bench/results/avatar_none_1.pt"))
PEER = os.environ.get("AVATAR_PEER", "none")
ACT = ["stay", "forward", "body left", "body right", "hand", "gaze left", "gaze right", "look down", "look up"]   # English: MuJoCo's font has no Hangul

show = W.World(1, seed=0, peer=PEER)                                  # the window's own copy; each life's state is copied into it
vm, vd = show.m, show.d[0]
box_geoms = [mujoco.mj_name2id(vm, mujoco.mjtObj.mjOBJ_BODY, f"box{j}") for j in range(3)]
box_geoms = [int(np.nonzero(vm.geom_bodyid == b)[0][0]) for b in box_geoms]
trunk = mujoco.mj_name2id(vm, mujoco.mjtObj.mjOBJ_BODY, "trunk")

with mujoco.viewer.launch_passive(vm, vd, show_left_ui=False, show_right_ui=False) as v:
    v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; v.cam.trackbodyid = trunk; v.cam.distance = 7.0; v.cam.elevation = -60; v.cam.azimuth = 90
    life = 0
    while v.is_running():
        net = M.load(); M.enter(net)
        upd = "just moved in"
        if CKPT.exists():
            net.load_state_dict(torch.load(CKPT, map_location=M.DEV)); upd = time.strftime("%H:%M", time.localtime(CKPT.stat().st_mtime)) + " checkpoint"
        net.eval(); life += 1
        w = W.World(1, seed=int(time.time()) % 100000, peer=PEER)
        for j, gi in enumerate(box_geoms):
            vm.geom_rgba[gi, :3] = w.col[0, j].cpu().numpy(); vm.geom_rgba[gi, 3] = 1.
        food = int(w.food[0]); h = torch.zeros(1, net.hid, device=M.DEV); felt = torch.zeros(1, device=M.DEV); last = torch.zeros(1, M.A9, device=M.DEV)
        log = []
        with torch.no_grad():
            for t in range(W.L):
                if not v.is_running():
                    break
                t0 = time.time()
                pic = w.picture(); x = M.sense9(pic, felt, w.store, last, w.body()); h = net.cell(x, h); a = M.logits9(net, h, x).argmax(1)
                al = w.alive.clone(); r, kind, died = w.step(a); felt = r * 10; last = F.one_hot(a, M.A9).float() * al[:, None]
                k = int(kind[0])
                if k >= 0:
                    log.append(f"beat {t}: touched {'FOOD' if k == food else ('harm' if float(w.val[0, k]) < 0 else 'nothing')}")
                with v.lock():
                    vd.qpos[:] = w.d[0].qpos; vd.qvel[:] = 0; vd.mocap_pos[:] = w.d[0].mocap_pos; mujoco.mj_forward(vm, vd)
                    try:
                        eye = (F.interpolate(pic, scale_factor=4, mode="nearest")[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                        v.set_images([(mujoco.MjrRect(0, 0, eye.shape[1], eye.shape[0]), np.ascontiguousarray(eye))])
                    except Exception:
                        pass
                    try:
                        v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                      f"ATANOR avatar v0 ({upd})\nlife {life}  beat {t}/{W.L}\nstore {float(w.store[0]):.2f}  {'alive' if bool(w.alive[0]) else 'dead'}\nact: {ACT[int(a[0])]}\n" + ("(dark screen)" if t < W.DARK else ""),
                                      "\n".join(log[-5:]))])
                    except Exception:
                        pass
                v.sync()
                if not bool(w.alive[0]):
                    time.sleep(1.5); break
                time.sleep(max(0., .1 - (time.time() - t0)))
        time.sleep(1.0)
