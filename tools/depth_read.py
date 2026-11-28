"""DP1 (atanor_os/WORLD_A_PROTOCOL.md): what does the being's depth eye say of a spring it sees - and is it the distance along the ray or
along the camera axis? Judge-side read of the eye's own output; no being lives here.
  PYTHONPATH=. ATANOR_RENDER_FIX=1 python -m tools.depth_read OUT.json [--lay 9104_0]"""
import argparse, json, math
import numpy as np, torch
import torch.nn.functional as F
from tools.need_fork import t_room, DEV, DEPTH
from tools.l1_life import make
from tools.a1_channel import V2
from atanor_os.emerge.room_body import RoomBody, FY, W
from atanor_os.emerge.mc_depth import DepthEye, PH, PW, H0, CROP
from atanor_os.emerge import room3d_gpu as G


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--lay", default="9104_0"); ap.add_argument("--eye", type=float, default=1.1); a = ap.parse_args()
    RoomBody.default_eye = a.eye; RoomBody.default_cues = True; seed, mirror = map(int, a.lay.split("_")); rows, info = t_room(seed, bool(mirror))
    B0 = make(rows, 1, seed, V2["drain"]); S = B0.w.map.shape[1]; fl = [(x, y) for x in range(S) for y in range(S) if int(B0.w.map[0, x, y]) == G.FLOOR]; n = len(fl)
    B = make(rows, n, seed, V2["drain"]); w = B.w; pos = torch.tensor(fl, device=DEV).float() + 0.5; w.pos[:] = pos; DE = DepthEye(DEPTH, DEV)
    cy = int(H0 / 2 * PH / (H0 - CROP)); rec = []
    for ci in (0, 1):
        sp = w.src[:, ci].float() + 0.5; v = sp - pos; to = torch.atan2(v[:, 1], v[:, 0])
        for off in (-30, -15, 0, 15, 30):
            w.head[:] = to - math.radians(off)                              # the spring stands at `off` degrees in the picture
            k, d = w.cast(to[:, None], step=0.02); seen = k[:, 0] == (G.WATER if ci == 0 else G.FOOD)
            pic = B.render().float(); small = F.interpolate(pic.permute(0, 3, 1, 2) / 255.0, size=(PH, PW), mode="bilinear", align_corners=False); dep = DE.depth(small)
            col = int(round((W / 2 + FY * math.tan(math.radians(off))) * PW / W)); col = min(max(col, 1), PW - 2)
            est = dep[:, max(cy - 4, 0):cy + 4, col - 1:col + 2].reshape(n, -1).median(1).values
            for i in torch.nonzero(seen)[:, 0].tolist():
                rec.append((float(d[i, 0]), off, float(est[i])))
    R = np.array(rec); ray = R[:, 0]; z = ray * np.cos(np.radians(R[:, 1])); e = R[:, 2]
    fit = lambda t: dict(corr=round(float(np.corrcoef(t, e)[0, 1]), 3), slope=round(float(np.polyfit(t, e, 1)[0]), 3), rel_err_median=round(float(np.median(np.abs(e - t) / t)), 3),
                         log_corr=round(float(np.corrcoef(np.log(t), np.log(e))[0, 1]), 3))
    bins = [(0, 2), (2, 4), (4, 6), (6, 9), (9, 99)]
    out = dict(layout=a.lay, views=len(R), against_ray_distance=fit(ray), against_camera_axis_distance=fit(z),
               by_distance=[dict(dist=f"{lo}-{hi}", views=int(((ray >= lo) & (ray < hi)).sum()), true_ray_median=round(float(np.median(ray[(ray >= lo) & (ray < hi)])), 2), eye_depth_median=round(float(np.median(e[(ray >= lo) & (ray < hi)])), 2))
                            for lo, hi in bins if ((ray >= lo) & (ray < hi)).any()],
               off_axis_ratio=dict(at_30deg=round(float(np.median(e[np.abs(R[:, 1]) == 30] / ray[np.abs(R[:, 1]) == 30])), 3), at_0deg=round(float(np.median(e[R[:, 1] == 0] / ray[R[:, 1] == 0])), 3), cos30=round(math.cos(math.radians(30)), 3)))
    print(json.dumps(out)); json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
