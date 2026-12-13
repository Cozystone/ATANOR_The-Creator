"""S5 ceilings (atanor_os/S5_ROOM_CORE_PLAN.md, "Before any bar"): what the room allows, measured with NO learning and NO being.
On told Carry lives (tools.og_carry.Carry, banner shown) and told ordered-job lives (tools.og_turns.Turns, banner shown):
  1 oracle    a script that reads world state (where the due kind is) and turns to it / walks / does
  2 floors    uniform random acts; a presser that goes to the nearest thing of any kind and does
  3 foretelling baselines on the 4 x 4 average-pooled picture (3 x 10 x 16 = 480 numbers): copy-last-frame and mean-frame, by act;
    felt (= whole change x 10, as O.life feeds it): predict-zero on `do` beats and on other beats
  4 pooling   one thing alone in the room: is its kind colour (and bearing) recoverable from the pooled picture, by distance;
    are the banner colours exact after pooling
  5 timing    room step + picture + pooling for n = 256
Seeds 27907, 27908 (used nowhere else in *.py / *.md).  "due" in Carry = the kind that feeds.
  PYTHONPATH=. python -m tools.s5_ceilings [--n 1024] [--seeds 27907,27908]"""
import argparse, json, math, time
from pathlib import Path
import torch
import torch.nn.functional as F
from atanor_os.emerge import room3d_gpu as G
from tools import og3_room as O
from tools import og_carry as C
from tools import og_turns as T

DEV, SHOW, L = O.DEV, C.SHOW, O.L
OUT = Path(__file__).parent / "results" / "s5_ceilings.json"
ACT_NAMES = ("stay", "forward", "left", "right", "do")


def pool(img):
    return F.avg_pool2d(img, 4)                                                           # [n, 3, 10, 16]


def due_of(R):
    return R.due() if hasattr(R, "due") else (R.val[:, :O.K] == O.GAIN).float().argmax(1)


TOL = math.radians(15)                                                                # how far off its heading the leader lets the goal be before it turns: half of a 30-degree turn (in_cond.py sets half of that room's own turn)


def seek(R, tgt, st):
    """Reads world state. `do` if the ray straight ahead meets the target within reach. Else: steps from every free cell to a free
    cell beside the target (things and walls block; flood over the 9 x 9 map); standing beside it, turn to its centre; otherwise
    turn to / walk to the centre of the neighbouring cell with fewer steps left. If a forward act did not move the body, step
    round: turn 30 once, walk once."""
    n = R.n; ar = torch.arange(n, device=DEV); S = O.S; INF = 99.
    w = R.where[ar, tgt]; free = R.map == G.FLOOR
    tm = torch.zeros(n, S, S, device=DEV); tm[ar, w[:, 0], w[:, 1]] = 1.

    def nb(x, fill):                                                                      # the four neighbours' values, [n, 4, S, S]: -x, +x, -y, +y
        q = F.pad(x, (1, 1, 1, 1), value=fill)
        return torch.stack([q[:, :-2, 1:-1], q[:, 2:, 1:-1], q[:, 1:-1, :-2], q[:, 1:-1, 2:]], 1)
    D = torch.where(free & (nb(tm, 0.).amax(1) > 0), 0., INF)
    for _ in range(24):
        D = torch.where(free, torch.minimum(D, nb(D, INF).amin(1) + 1), D)
    b = R.pos.long().clamp(0, S - 1); here = D[ar, b[:, 0], b[:, 1]]
    nD = nb(D, INF)[ar, :, b[:, 0], b[:, 1]]; best = nD.argmin(1); off = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1]], device=DEV)[best]
    way = (b + off).float() + .5
    goal = torch.where(((here == 0) | (nD.amin(1) >= INF))[:, None], w.float() + .5, way)
    d = goal - R.pos
    diff = (torch.atan2(d[:, 1], d[:, 0]) - R.head + math.pi) % (2 * math.pi) - math.pi
    k, dist = R.cast(R.head[:, None], step=.02, far=2.0); k, dist = k[:, 0].long(), dist[:, 0]
    hit = (k == O.THING0 + tgt) & (dist <= G.REACH)
    a = torch.where(diff > TOL, 3, torch.where(diff < -TOL, 2, 1))
    if "pos" in st:
        stuck = (st["a"] == 1) & ((R.pos - st["pos"]).abs().sum(1) < .02) & (st["det"] == 0)
        st["det"] = torch.where(stuck, torch.full_like(st["det"], 2), st["det"])
        a = torch.where(st["det"] == 2, st["side"], torch.where(st["det"] == 1, torch.ones_like(a), a))
        st["det"] = (st["det"] - 1).clamp(min=0); st["stuck"] += stuck.float()
    else:
        st["det"] = torch.zeros(n, dtype=torch.long, device=DEV); st["stuck"] = torch.zeros(n, device=DEV)
        st["side"] = torch.where(torch.rand(n, generator=st["g"], device=DEV) < .5, 2, 3)
    a = torch.where(hit, torch.full_like(a, 4), a)
    st["pos"] = R.pos.clone(); st["a"] = a.clone()
    return a


def p_oracle(R, st):
    return seek(R, due_of(R), st)


def p_nearest(R, st):
    c = R.where[:, :O.K].float() + .5; d = (c - R.pos[:, None]).norm(dim=2)
    return seek(R, d.argmin(1), st)


def p_random(R, st):
    return torch.randint(0, O.ACTS, (R.n,), generator=st["g"], device=DEV)


POLICIES = dict(oracle=p_oracle, random=p_random, nearest=p_nearest)


def make(world, n, seed):
    g = torch.Generator(device=DEV).manual_seed(seed); C.BLANK = False
    return (C.world(n, g) if world == "carry" else T.Turns(n, g)), g


def live(world, policy, n, seed):
    """One batch of told lives under a scripted policy; returns sums (so seeds can be pooled exactly)."""
    R, g = make(world, n, seed); st = dict(g=torch.Generator(device=DEV).manual_seed(seed + 100000))
    wall0 = R.map[torch.arange(n, device=DEV), R.pos[:, 0].long().clamp(0, O.S - 1), R.pos[:, 1].long().clamp(0, O.S - 1)] != G.FLOOR   # Room draws the body in [1.5, 8.5): cell 8 is wall
    pos0 = R.pos.clone()
    z = lambda *s: torch.zeros(*s, device=DEV, dtype=torch.float64)
    due_t, wrong_t, any_t, do_n = z(n), z(n), z(n), z(n)
    A = dict(cnt=z(5), copy=z(5), sx=z(5, 480), sxx=z(5, 480))                              # room beats, alive: by act
    extra = dict(screen_copy=z(1), screen_n=z(1), switch_copy=z(1), switch_n=z(1), dead_copy=z(1), dead_n=z(1), all_copy=z(1), all_n=z(1))
    felt = {k: z(1) for k in ("do_sq", "do_n", "do_touch_sq", "do_touch_n", "do_miss_sq", "do_miss_n", "other_sq", "other_n", "all_do_sq", "all_do_n", "all_other_sq", "all_other_n")}
    p = pool(R.picture()).flatten(1)
    for t in range(L):
        a = POLICIES[policy](R, st); al = R.alive.clone(); d = due_of(R); r, kind, died = R.step(a); f = (r * 10).double()
        q = pool(R.picture()).flatten(1); miss = ((q - p) ** 2).mean(1).double()
        tch = (kind >= 0) & al; any_t += tch; due_t += tch & (kind == d); wrong_t += tch & (kind != d)
        room = t >= SHOW; act = al & room; do = a == 4
        if room:
            do_n += (do & al)
            for i in range(5):
                m = act & (a == i)
                if m.any():
                    A["cnt"][i] += m.sum(); A["copy"][i] += miss[m].sum(); A["sx"][i] += q[m].double().sum(0); A["sxx"][i] += (q[m].double() ** 2).sum(0)
            for nm, m in (("do", act & do), ("do_touch", act & do & tch), ("do_miss", act & do & ~tch), ("other", act & ~do)):
                felt[nm + "_sq"] += (f[m] ** 2).sum(); felt[nm + "_n"] += m.sum()
            extra["dead_copy"] += miss[~al].sum(); extra["dead_n"] += (~al).sum()
        elif t == SHOW - 1:
            extra["switch_copy"] += miss.sum(); extra["switch_n"] += n
        else:
            extra["screen_copy"] += miss.sum(); extra["screen_n"] += n
        felt["all_do_sq"] += (f[do] ** 2).sum(); felt["all_do_n"] += do.sum(); felt["all_other_sq"] += (f[~do] ** 2).sum(); felt["all_other_n"] += (~do).sum()
        extra["all_copy"] += miss.sum(); extra["all_n"] += n
        p = q
    life = dict(n=n, alive=R.alive.double().sum(), store=R.store.double().sum(), store_alive=R.store[R.alive].double().sum(), due=due_t.sum(), wrong=wrong_t.sum(), any=any_t.sum(),
                zero=(any_t == 0).double().sum(), do=do_n.sum(), in_wall=wall0.double().sum(), wall_never_moved=(wall0 & ((R.pos - pos0).abs().sum(1) == 0)).double().sum(),
                floor_n=(~wall0).double().sum(), floor_alive=(R.alive & ~wall0).double().sum(), floor_due=due_t[~wall0].sum(), floor_wrong=wrong_t[~wall0].sum(), floor_zero=((any_t == 0) & ~wall0).double().sum(), stuck=st["stuck"].double().sum() if "stuck" in st else z(1)[0])
    return dict(life=life, A=A, extra=extra, felt=felt)


def add(a, b):
    if a is None:
        return b
    return {k: (add(a[k], b[k]) if isinstance(b[k], dict) else a[k] + b[k]) for k in b}


def summarise(s):
    lf = s["life"]; n = lf["n"]; f = lambda x, k=3: round(float(x), k)
    out = dict(lives=int(n), alive_end=f(lf["alive"] / n), mean_store_end=f(lf["store"] / n), mean_store_end_of_alive=f(lf["store_alive"] / max(float(lf["alive"]), 1)),
               due_touches_per_life=f(lf["due"] / n, 2), wrong_touches_per_life=f(lf["wrong"] / n, 2), touches_per_life=f(lf["any"] / n, 2), zero_touch_lives=f(lf["zero"] / n),
               do_beats_per_life=f(lf["do"] / n, 2), started_inside_wall=f(lf["in_wall"] / n), wall_starters_never_moved=f(lf["wall_never_moved"] / max(float(lf["in_wall"]), 1)),
               floor_start=dict(lives=int(lf["floor_n"]), alive_end=f(lf["floor_alive"] / lf["floor_n"]), due_touches_per_life=f(lf["floor_due"] / lf["floor_n"], 2),
                                wrong_touches_per_life=f(lf["floor_wrong"] / lf["floor_n"], 2), zero_touch_lives=f(lf["floor_zero"] / lf["floor_n"])), blocked_forward_per_life=f(lf["stuck"] / n, 2))
    A = s["A"]; tot = A["cnt"].sum().clamp(min=1); mean = A["sx"].sum(0) / tot                # mean pooled frame over alive room beats (this policy, this world)
    pic = {}
    for i, nm in enumerate(ACT_NAMES):
        c = A["cnt"][i]
        if c > 0:
            mf = (A["sxx"][i] / c - 2 * mean * A["sx"][i] / c + mean ** 2).mean()
            pic[nm] = dict(beats=int(c), copy_last=float(f"{float(A['copy'][i] / c):.3e}"), mean_frame=float(f"{float(mf):.3e}"))
        else:
            pic[nm] = dict(beats=0)
    c = A["cnt"].sum(); mf = ((A["sxx"].sum(0) - 2 * mean * A["sx"].sum(0)) / tot + mean ** 2).mean()
    pic["all_acts"] = dict(beats=int(c), copy_last=float(f"{float(A['copy'].sum() / tot):.3e}"), mean_frame=float(f"{float(mf):.3e}"))
    e = s["extra"]
    for nm in ("screen", "switch", "dead", "all"):
        pic[nm + "_beats_copy_last"] = float(f"{float(e[nm + '_copy'] / e[nm + '_n'].clamp(min=1)):.3e}")
    out["picture_miss_room_alive_beats"] = pic
    fe = s["felt"]; out["felt_predict_zero_mse"] = {}
    for nm in ("do", "do_touch", "do_miss", "other", "all_do", "all_other"):
        out["felt_predict_zero_mse"][nm] = dict(beats=int(fe[nm + "_n"]), mse=float(f"{float(fe[nm + '_sq'] / fe[nm + '_n'].clamp(min=1)):.3e}"))
    return out


def pooling_check(seed, batches=24, n=4096):
    """One thing alone in the room (the other two taken away), random body pose on the floor. 'aimed': heading = the thing's bearing
    plus U(-15, 15) degrees (what 30-degree turns can reach); 'anywhere': any heading, counted when the thing shows at all.
    The thing's cell in the pooled picture is found two ways: 'diff' = pooled cell most changed against the same scene without the
    thing (world state), 'sat' = pooled cell with the largest (max - min) channel (no world state). Its colour / its max channel is
    matched to the nearest of the life's three kind colours (chance 1/3). 'full' = the same on the most-changed full-size pixel."""
    g = torch.Generator(device=DEV).manual_seed(seed); res = {}
    for cond in ("aimed", "anywhere"):
        acc = torch.zeros(9, 8, dtype=torch.float64, device=DEV)                            # per distance bin: n, visible, pix, cover, diff ok, sat ok, full ok, bearing err
        for _ in range(batches):
            R = O.Room(torch.zeros(n, dtype=torch.long, device=DEV), g); ar = torch.arange(n, device=DEV)
            R._remove(ar, 1); R._remove(ar, 2)
            R.pos = 1.05 + 6.9 * torch.rand(n, 2, generator=g, device=DEV)
            w = R.where[:, 0]; c = w.float() + .5; d = c - R.pos; dist = d.norm(dim=1); bear = torch.atan2(d[:, 1], d[:, 0])
            ok = (R.pos.long() != w).any(1)                                               # body not inside the thing's cell
            if cond == "aimed":
                R.head = (bear + math.radians(30) * (torch.rand(n, generator=g, device=DEV) - .5)) % (2 * math.pi)
            diff = (bear - R.head + math.pi) % (2 * math.pi) - math.pi
            img = R.picture(); R._remove(ar, 0); img0 = R.picture()
            ch = (img != img0).any(1); pix = ch.flatten(1).sum(1).float(); vis = (pix > 0) & ok
            P, P0 = pool(img), pool(img0); dp = (P - P0).abs().sum(1).flatten(1); cell = dp.argmax(1)
            cover = F.avg_pool2d(ch.float()[:, None], 4).flatten(1).gather(1, cell[:, None])[:, 0]
            cols = R.col[:, :O.K]

            def cls(v):
                v = v / v.max(1, keepdim=True).values.clamp(min=1e-6)
                return ((v[:, None] - cols) ** 2).sum(2).argmin(1) == 0
            Pf = P.flatten(2); pc = Pf.gather(2, cell[:, None, None].expand(-1, 3, 1))[:, :, 0]
            sat = (Pf.max(1).values - Pf.min(1).values).argmax(1); ps = Pf.gather(2, sat[:, None, None].expand(-1, 3, 1))[:, :, 0]
            fpix = (img - img0).abs().sum(1).flatten(1).argmax(1); pf = img.flatten(2).gather(2, fpix[:, None, None].expand(-1, 3, 1))[:, :, 0]
            wcol = (P - P0).abs().sum((1, 2)); cen = (wcol * torch.arange(16, device=DEV)).sum(1) / wcol.sum(1).clamp(min=1e-9)   # change-weighted mean pooled column
            est = torch.atan((cen * 4 + 2 - O.W_ / 2) / O.FY); berr = (est - diff).abs() * 180 / math.pi
            b = dist.round().long().clamp(0, 8)
            for j, v in enumerate((ok.float(), vis.float(), pix * vis, cover * vis, cls(pc) & vis, cls(ps) & vis, cls(pf) & vis, berr * vis)):
                acc[:, j].index_add_(0, b, (v.double() * ok))
        rows = {}
        for dcell in range(1, 9):
            a = acc[dcell]; v = max(float(a[1]), 1)
            rows[str(dcell) if dcell < 8 else "8+"] = dict(n=int(a[0]), visible=round(float(a[1] / max(float(a[0]), 1)), 3), full_pixels=round(float(a[2]) / v, 1), cover_of_pooled_cell=round(float(a[3]) / v, 3),
                                                           kind_acc_diff_cell=round(float(a[4]) / v, 3), kind_acc_most_saturated_cell=round(float(a[5]) / v, 3),
                                                           kind_acc_full_size_pixel=round(float(a[6]) / v, 3), bearing_abs_err_deg=round(float(a[7]) / v, 2))
        res[cond] = rows
    return res


def banner_check(seed, n=1024):
    out = {}
    for world in ("carry", "turns"):
        R, g = make(world, n, seed); ar = torch.arange(n, device=DEV); errs = []; P = pool(R.picture())
        if world == "carry":
            col = R.col[ar, due_of(R)]; errs.append((P[:, :, 0, :] - col[:, :, None]).abs().max())
        else:
            for j, sl in ((0, slice(0, 8)), (1, slice(8, 16))):
                errs.append((P[:, :, 0, sl] - R.col[ar, R.two[:, j]][:, :, None]).abs().max())
        out[world] = dict(top_pooled_row_max_abs_err=float(torch.stack(errs).max()), exact=bool(torch.stack(errs).max() < 1e-6),
                          second_pooled_row_is_mix="rows 4-5 banner + rows 6-7 background (banner is 6 rows high)")
    return out


def timing(n=256, seed=27907):
    R, g = make("carry", n, seed); st = dict(g=g); torch.cuda.synchronize(); out = {}
    for nm, fn in (("picture", lambda: R.picture()), ("picture+pool", lambda: pool(R.picture()))):
        t0 = time.time()
        for _ in range(100):
            fn()
        torch.cuda.synchronize(); out[nm + "_ms"] = round((time.time() - t0) * 10, 3)
    R, g = make("carry", n, seed); torch.cuda.synchronize(); t0 = time.time()
    for t in range(L):
        R.step(p_random(R, st))
    torch.cuda.synchronize(); out["step_ms"] = round((time.time() - t0) / L * 1000, 3)
    R, g = make("carry", n, seed); torch.cuda.synchronize(); t0 = time.time()
    for t in range(L):
        pool(R.picture()); R.step(p_random(R, st))
    torch.cuda.synchronize(); dt = time.time() - t0
    out.update(n=n, beat_ms=round(dt / L * 1000, 3), life_batch_s=round(dt, 3), life_batches_per_hour_env_only=round(3600 / dt), lives_per_hour_env_only=round(3600 / dt * n),
               note="random acts, Carry, room step + picture + 4x4 pooling, no net, no backward; GPU shared with other runs at the time")
    return out


def markdown(res):
    ln = ["| world | policy | alive | store | due/life | wrong/life | touches/life | zero-touch lives | floor-start alive | floor-start due/life | floor-start zero-touch |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for w in ("carry", "turns"):
        for p in POLICIES:
            r = res["lives"][w][p]
            fs = r["floor_start"]; ln.append(f"| {w} | {p} | {r['alive_end']} | {r['mean_store_end']} | {r['due_touches_per_life']} | {r['wrong_touches_per_life']} | {r['touches_per_life']} | {r['zero_touch_lives']} | {fs['alive_end']} | {fs['due_touches_per_life']} | {fs['zero_touch_lives']} |")
    ln += ["", "pooled-picture miss (alive room beats), copy-last / mean-frame", "| world | policy | " + " | ".join(ACT_NAMES) + " |", "|---|---|" + "---|" * 5]
    for w in ("carry", "turns"):
        for p in ("random", "oracle"):
            pm = res["lives"][w][p]["picture_miss_room_alive_beats"]
            ln.append(f"| {w} | {p} | " + " | ".join(f"{pm[a].get('copy_last', '-')} / {pm[a].get('mean_frame', '-')}" for a in ACT_NAMES) + " |")
    ln += ["", "felt predict-zero mse (alive room beats): do / other", ""]
    for w in ("carry", "turns"):
        for p in ("random", "oracle"):
            fz = res["lives"][w][p]["felt_predict_zero_mse"]; ln.append(f"- {w} {p}: do {fz['do']['mse']} (touching {fz['do_touch']['mse']}, n={fz['do_touch']['beats']}; missing {fz['do_miss']['mse']}), other {fz['other']['mse']}")
    ln += ["", "pooling: kind accuracy by distance (aimed: diff cell / most saturated cell / full-size pixel; cover; bearing err deg)", ""]
    for d, r in res["pooling"]["aimed"].items():
        ln.append(f"- {d} cells: {r['kind_acc_diff_cell']} / {r['kind_acc_most_saturated_cell']} / {r['kind_acc_full_size_pixel']}; cover {r['cover_of_pooled_cell']}; {r['bearing_abs_err_deg']} deg; n={r['n']}")
    ln += ["", "banner: " + json.dumps(res["banner"]), "timing: " + json.dumps(res["timing"])]
    return "\n".join(ln)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=1024); ap.add_argument("--seeds", default="27907,27908"); ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(); seeds = [int(s) for s in a.seeds.split(",")]; torch.set_num_threads(2)
    res = dict(seeds=seeds, lives_per_seed=a.n, beats=L, screen_beats=SHOW, lives={}, per_seed={})
    with torch.no_grad():
        for w in ("carry", "turns"):
            res["lives"][w] = {}; res["per_seed"][w] = {}
            for p in POLICIES:
                tot = None; res["per_seed"][w][p] = {}
                for s in seeds:
                    one = live(w, p, a.n, s); tot = add(tot, one); o = summarise(one)
                    res["per_seed"][w][p][str(s)] = {k: o[k] for k in ("alive_end", "mean_store_end", "due_touches_per_life", "wrong_touches_per_life", "touches_per_life", "zero_touch_lives")}
                res["lives"][w][p] = summarise(tot); print(w, p, json.dumps(res["per_seed"][w][p]), flush=True)
        res["pooling"] = pooling_check(seeds[0]); res["banner"] = banner_check(seeds[0]); res["timing"] = timing()
    res["notes"] = ["Room draws the body in [1.5, 8.5) on each axis, so about 14% of lives start inside the wall ring (cell 8); most of those can never move (a step is allowed only into a floor cell) and die whatever is done: the all-lives ceiling of alive is below 1; floor_start = lives that began on the floor",
                    "the oracle is a sensible script, not the best possible one: a greedier script (turn straight to the thing, walk) touched more (14.0 a floor-start life in Carry) but lost 7.6% of floor-start lives behind other things",
                    "due in Carry = the kind that feeds; wrong = a touch of any other kind",
                    "picture miss = mean over the 480 pooled numbers of the squared miss of the NEXT pooled picture; by the act taken; alive room beats only (beats >= 16); mean-frame = per-pixel mean of those next pictures for this world and policy",
                    "felt = whole change x 10 (O.life); screen beats and dead beats are left out of do/other, and included in all_do/all_other",
                    "pooling: straight ahead on the grid reaches 6 cells at most (7 x 7 floor), so distance is centre distance from random poses with the heading aimed at the thing within +-15 degrees"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
    print(markdown(res))
