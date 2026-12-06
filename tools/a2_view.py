"""Watch the main line (gate 1 adopted: homing vector + own goal) live in one body of world A2 (food moves between three corners every
`period` beats), on the room viewer (port 8768). Judge-side display only; the being keeps living and learning in this body.
  PYTHONPATH=. python -m tools.a2_view 9104_0 s3_b"""
import os, sys, time
import numpy as np, torch
from tools.need_fork import t_room, place, DEV
from tools.a1_channel import V2
from tools.l1_life import make
from tools.s4_kin import being, rebirth, reread
from tools import room_live_view as VIEW
from atanor_os.emerge.room_body import RoomBody
from atanor_os.emerge.room3d_gpu import FLOOR, FOOD

lay = sys.argv[1] if len(sys.argv) > 1 else "9104_0"; path = sys.argv[2] if len(sys.argv) > 2 else "s3_b"
period = int(sys.argv[3]) if len(sys.argv) > 3 else 300
EYE_H = float(sys.argv[4]) if len(sys.argv) > 4 else 1.1                 # eye height (founder 2026-11-27: 1.1)
S5 = lay.startswith("s5")                                               # "s5_9501" = the strong detour room (born in a pocket that opens away from the food)
A3 = lay.startswith("a3") or S5                                               # gate 2 run 3 (2026-11-27): "a3_9301" = world A3 (two rooms, springs out of view), food does not move
if A3:
    seed, mirror = int(lay.split("_")[1]), 0; period = 10 ** 9
else:
    seed, mirror = map(int, lay.split("_"))
assert not 7701 <= seed <= 7712
V2["on"] = True; RoomBody.default_cues = True; RoomBody.default_eye = EYE_H; VIEW.start(int(os.environ.get("ATANOR_VIEW_PORT", "8768"))); n = 1   # a second being can be watched beside the first on other ports
if A3:
    if S5:
        from tools.s5_space import layout_strong
        rows, info = layout_strong()
    else:
        from tools.a3_rooms import layout as a3_layout
        rows, info, _ = a3_layout()
else:
    rows, info = t_room(seed, bool(mirror))
T0 = 0
if os.path.exists(f"{path}/free_life.json"):                                # beats already lived in the free space by this copy
    import json as _json0
    T0 = int(_json0.load(open(f"{path}/free_life.json")).get("free_beats", 0))
FREE = os.environ.get("ATANOR_FREE", "0") == "1"                      # FREE (founder 2026-11-29): let loose in an open space with nothing asked of it - no lack, no task, a few orbs it can push
if FREE:
    # founder 2026-11-30 ("애 심심하겠다. 더 다양한 활동 가능하게"): a wider space with places in it (pillars, a half wall with a gap, a nook) and
    # more kinds of things that behave differently - all world physics, nothing scored, no lack, nothing told; what it does with them is its own
    g_ = np.full((24, 24), "."); g_[0, :] = g_[-1, :] = g_[:, 0] = g_[:, -1] = "#"
    g_[1, 1] = "w"; g_[1, 2] = g_[2, 1] = g_[2, 2] = "#"; g_[1, 22] = "f"; g_[1, 21] = g_[2, 22] = g_[2, 21] = "#"      # the world needs its springs to exist; they are walled off
    for (yy_, xx_) in ((6, 6), (6, 17), (17, 6), (17, 17)):
        g_[yy_, xx_] = "#"                                                      # four pillars
    g_[12, 3:10] = "#"; g_[12, 14:21] = "#"                                     # a half wall across the middle with a gap
    g_[18, 18:22] = "#"; g_[18:22, 18] = "#"; g_[19, 18] = "."                  # a nook in a corner, entered from the side
    rows = ["".join(r) for r in g_]; info = dict(x0=12.5, ys=8.5, layout="free", mirror=False); period = 10 ** 9
    from atanor_os.emerge import room3d_gpu as G3_
    G3_.COLOR = torch.cat([G3_.COLOR, torch.tensor([[0.95, 0.88, 0.40], [0.90, 0.45, 0.75], [0.30, 0.25, 0.50], [1.00, 0.98, 0.80]])])   # 6 light ball, 7 wanderer, 8 lamp off, 9 lamp on
    G3_.TOYS = (6, 7, 8, 9)                                                     # low things: the wall behind them is drawn (room_body render fix)
torch.manual_seed(seed * 10 + mirror + 5)
g = np.array([list(r) for r in rows]); H, W = g.shape
f0 = tuple(int(v) for v in np.argwhere(g == "f")[0][::-1]); corners = [f0, (1, 1), (W - 2, 1)]
B = make(rows, n, seed, 0.0 if FREE else V2["drain"]); O, Mi = being(B, n, path); w = B.w; G = Mi.going
if os.path.exists(f"{path}/life.pt"):                                   # the same being goes on: its lived-but-unsettled memory comes back too
    print("life restored; not put back:", Mi.load_life(f"{path}/life.pt") or "nothing", flush=True)
NAME = (["정면 벽 너머 위쪽 (물은 아래쪽)"] * 3 if S5 else ["오른쪽 방 먼 구석 (물은 왼쪽 방 먼 구석)"] * 3) if A3 else ["다리 끝", "왼쪽 위 구석", "오른쪽 위 구석"]
if A3:
    corners = [f0] * 3


def put(k):
    c = corners[k]; old = w.src[:, 1].clone()
    w.map[torch.arange(n, device=DEV), old[:, 0], old[:, 1]] = FLOOR
    w.map[:, c[0], c[1]] = FOOD; w.src[:, 1] = torch.tensor(c, device=DEV); w.spots[FOOD] = torch.tensor([c], device=DEV)


one = torch.ones(1, dtype=torch.bool, device=DEV); B.w.store[:] = 1.0 if FREE else 0.75; place(B, info); O.reset(one); Mi.begin(one); Mi.prev = None
put(0); ORBS = []; VEL = []; pushes = 0
TOY = []; lamp_flips = 0; knocks = 0
if FREE:
    rs_ = np.random.RandomState(seed)
    # kind, how far a push carries it, whether it bounces off walls, whether it moves by itself, whether it is a lamp
    KINDS = [(4, 2, False, False, False)] * 3 + [(6, 7, True, False, False)] * 3 + [(7, 3, False, True, False)] * 2 + [(8, 0, False, False, True)] * 2
    for kd_ in KINDS:
        while True:
            c_ = (int(rs_.randint(2, 22)), int(rs_.randint(3, 22)))
            if int(w.map[0, c_[0], c_[1]]) == FLOOR and c_ not in [d_["c"] for d_ in TOY] and abs(c_[0] - 12) + abs(c_[1] - 8) > 2:
                break
        TOY.append(dict(kind=kd_[0], c=c_, vel=None, roll=kd_[1], bounce=kd_[2], wander=kd_[3], lamp=kd_[4], cool=0)); w.map[0, c_[0], c_[1]] = kd_[0]
    ORBS = [d_["c"] for d_ in TOY]
CH = {4: "o", 6: "u", 7: "r", 8: "q", 9: "Q"}
x = O(B.raw()); k = 0; t = 0; deaths = 0; got = [0, 0]; since = -1; waits = []
while True:
    if t % period == 0:
        k = (t // period) % 3; put(k)
    p_was, h_was = w.pos.clone(), w.head.clone()
    act = Mi.choose(x); al = ~B.dead.clone(); f = B.step(act)
    if FREE:                                                            # the things' own physics, nothing more (nothing here is scored or felt as lack)
        hq = float(w.head[0]); dx_, dy_ = int(round(np.cos(hq))), int(round(np.sin(hq))); px_, py_ = int(w.pos[0, 0]), int(w.pos[0, 1]); doing = int(B.hand[act[0]]) == 2 or int(B.legs[act[0]]) in (1, 5)
        free_ = lambda a_, b_: int(w.map[0, a_, b_]) == FLOOR and (a_, b_) != (px_, py_)
        at_ = {d_["c"]: d_ for d_ in TOY}
        for d_ in TOY:
            d_["cool"] = max(0, d_["cool"] - 1)
            if doing and (dx_ or dy_) and d_["c"] == (px_ + dx_, py_ + dy_):
                if d_["lamp"]:                                          # a lamp: walked or reached into, it switches (light <-> dark); it does not move
                    if d_["cool"] == 0:
                        d_["kind"] = 17 - d_["kind"]; w.map[0, d_["c"][0], d_["c"][1]] = d_["kind"]; d_["cool"] = 4; lamp_flips += 1
                else:
                    d_["vel"] = [dx_, dy_, d_["roll"]]; pushes += 1
        for d_ in TOY:
            ox_, oy_ = d_["c"]
            if d_["wander"] and d_["vel"] is None and rs_.rand() < 0.12:        # a wanderer drifts by itself now and then - a thing that moves without the body's doing
                d_["vel"] = [*[(1, 0), (-1, 0), (0, 1), (0, -1)][rs_.randint(4)], 1]
            if not d_["vel"]:
                continue
            vx_, vy_, left_ = d_["vel"]; nx_, ny_ = ox_ + vx_, oy_ + vy_
            if free_(nx_, ny_):
                w.map[0, ox_, oy_] = FLOOR; w.map[0, nx_, ny_] = d_["kind"]; del at_[(ox_, oy_)]; d_["c"] = (nx_, ny_); at_[(nx_, ny_)] = d_
                d_["vel"] = [vx_, vy_, left_ - 1] if left_ > 1 else None
            elif (nx_, ny_) in at_ and not at_[(nx_, ny_)]["lamp"]:              # knocks into another thing: the motion passes on to it
                o2_ = at_[(nx_, ny_)]; o2_["vel"] = [vx_, vy_, max(1, min(left_, o2_["roll"]))]; d_["vel"] = None; knocks += 1
            elif d_["bounce"] and (nx_, ny_) != (px_, py_):                     # a light ball comes back off a wall
                bx_ = -vx_ if not free_(ox_ + vx_, oy_) else vx_; by_ = -vy_ if not free_(ox_, oy_ + vy_) else vy_
                if (bx_, by_) == (vx_, vy_):
                    bx_, by_ = -vx_, -vy_
                d_["vel"] = [bx_, by_, left_ - 1] if left_ > 1 else None
            else:
                d_["vel"] = None
        ORBS = [d_["c"] for d_ in TOY]
    r = B.raw(); x2 = O(r); died = al & B.dead
    fl = f[0].cpu().numpy().astype(int); got[0] += fl[0]; got[1] += fl[1]
    st = B.w.store[0].cpu().numpy()
    if st[1] < 0.7 and since < 0:
        since = t
    if fl[1] and since >= 0:
        waits.append(t - since); since = -1
    gp = getattr(Mi, "goal_prev", None); goal = int(gp[0]) if gp is not None else -1
    # telemetry (Copilot / founder 2026-11-27: inner state as a few plain axes, not "brain waves"): rolling over recent beats, body 0
    if "TL" not in dir():
        from collections import deque
        TL = dict(pos=deque(maxlen=16), stuck=deque(maxlen=100), again=deque(maxlen=100), cells=deque(maxlen=100), mm=deque(maxlen=300), mm_last=0)
    TL["pos"].append(w.pos[0].cpu().numpy().copy()); P_ = np.array(TL["pos"])
    TL["stuck"].append(1.0 if len(P_) >= 16 and np.linalg.norm(np.diff(P_, axis=0), axis=1).sum() > 3 and np.linalg.norm(P_[-1] - P_[0]) < 1 else 0.0)
    TL["again"].append(float(Mi.again[0])); TL["cells"].append(tuple(w.pos[0].long().tolist()))
    mmn = getattr(Mi, "mm_n", 0); TL["mm"].append(mmn - TL["mm_last"]); TL["mm_last"] = mmn
    SRC_ = ["강한 끌림", "값", "무작위", "하던 것 유지", "시도"][int(Mi.src[0])]
    lw_ = getattr(Mi, "learned_home", None); trust_ = f"{lw_.w:.2f}" if lw_ is not None else "-"
    if "TV" not in dir():
        from tools import tele_view as TV
        TV.start(int(os.environ.get("ATANOR_TELE_PORT", "8777")))
    ret0 = O.ret[O.img[0]]; att_ = 0.0
    if getattr(ret0, "attend", False) and getattr(ret0, "phi", None) is not None:
        att_ = float(((ret0.phi[0] - ret0.ab) * ret0.aw).sum(-1).clamp(min=0).sum() > 0)
    with torch.no_grad():                                               # general inner-state indices (founder 2026-11-28): the being's own, the same in any body or world
        u_now = int(G.unit(G.place(x))[0]) if G.C is not None else 0
        gi_ = getattr(Mi, "gj", None); gl_ = float(getattr(Mi, "g_len", 100.0))
        rm_now = getattr(G, "remaps", 0) + getattr(G, "sm_writes", 0) * 0 ; TL.setdefault("rm", deque(maxlen=100)).append(rm_now - TL.get("rm_last", 0)); TL["rm_last"] = rm_now
        row_ = dict(t=t, whole=float(Mi.wo.whole(x)[0]) if Mi.wo is not None else 0.0, lack=float(1 - min(st)),
                    habit=1.0 - float(np.mean(TL["again"])), unfamiliar=1.0 / (1.0 + float(G.Vn[u_now]) / 20.0),
                    gut=(getattr(Mi, "g_known", 0) / max(getattr(Mi, "g_asked", 0), 1)), eye=max(0.0, 1.0 - float(getattr(G, "sm_err", 3.0)) / 3.0),
                    sees=float(G.sr_last[0].max()) if getattr(G, "sr_last", None) is not None else 0.0,
                    journey=(min(1.0, float(Mi.gt[0]) / max(3 * gl_, 1.0)) if gi_ is not None and int(gi_[0]) >= 0 else 0.0), memory=min(1.0, sum(TL["rm"]) / 10.0))
    TV.push(row_, label=f"ATANOR 속 상태 - 박자 {t}" + (f" | 장소 다시 배치 (R1) {getattr(G, 'remaps', 0)}번" if os.environ.get("ATANOR_REMAP", "0") == "1" else "") + (f" | 눈으로 본 지도: 제 눈의 틀림 {getattr(G, 'sm_err', 9):.1f}칸 (1칸 아래면 지도에 적음), 지금 앞이 트였다고 보는 거리 {float(G.sm_last[0]) if getattr(G, 'sm_last', None) is not None else 0:.1f}칸, 적은 횟수 {getattr(G, 'sm_writes', 0)} | 눈으로 본 샘: 맞힌 비율 {getattr(G, 'sr_hit', 0):.2f} (.7 넘으면 기억에 적음), 지금 물/먹이가 앞에 있다고 보는 정도 {float(G.sr_last[0, 0]) if getattr(G, 'sr_last', None) is not None else 0:.2f}/{float(G.sr_last[0, 1]) if getattr(G, 'sr_last', None) is not None else 0:.2f}, 적은 횟수 {getattr(G, 'sr_writes', 0)}, 보이는 쪽으로 걸은 박자 {getattr(G, 'sm3_n', 0)} | 누가 얼마나 틀려 왔나 (샘의 자리, 칸): 눈 {getattr(G, 'eye_err', 2.0):.1f} / 기억 {getattr(G, 'mem_err', 2.0):.1f} -> 눈이 이끈 박자 {getattr(G, 'rely_eye', 0)}, 기억이 이끈 박자 {getattr(G, 'rely_mem', 0)}" if os.environ.get("ATANOR_SEEN", "0") == "1" else "") + (f" | 감: 여정 {getattr(Mi, 'g_ends', 0)}번 끝남, 목표 물음 {getattr(Mi, 'g_asked', 0)}번 중 감이 아는 것 {getattr(Mi, 'g_known', 0)}, 감이 기억과 달리 고름 {getattr(Mi, 'g_diff', 0)}" if os.environ.get("ATANOR_GUT", "0") == "1" else "") + (f" | R2 읽는 세계 묶음 {getattr(G, 'r2_read', -1)} (-1 = 아직 모름, 빈 묶음) | 칸 재활용 {int(G.r2.moves)} | 묶음 갈아씀 {int(G.r2.forgotten)}" if getattr(G, "r2", None) is not None else ""))
    if t % 25 == 0 and getattr(G, "Pu", None) is not None:              # the being's own map (its place units by its own path sense)
        with torch.no_grad():
            Vn_ = G.Pn; seen_ = torch.nonzero(Vn_ > 0)[:, 0].tolist()
            V_ = G.V if getattr(G, "V", None) is not None else torch.zeros(G.KU, 2, device=DEV)
            vm = V_.clamp(min=0); vm = (vm / vm.max(0).values.clamp(min=1e-6)).cpu().numpy()
            units = [[float(G.Pu[i, 0]), float(G.Pu[i, 1]), float(Vn_[i]), float(vm[i, 0]), float(vm[i, 1])] for i in seen_]
            idx = {u: k for k, u in enumerate(seen_)}; S_ = (G.T + G.T.t()).cpu().numpy()
            links = [[idx[a], idx[b]] for a in seen_ for b in seen_ if a < b and S_[a, b] > 0.5]
            me = O.path.p[0].cpu().numpy().tolist(); gk = idx.get(goal, -1)
            wm_ = getattr(G, "wmap", None); wl = []
            if wm_ is not None:
                wl = [[float(i_ - 32), float(j_ - 32)] for i_, j_ in torch.nonzero(wm_ > 1.0).tolist()]   # IM1: the walls in its own map
        TV.push(None, dict(units=units, links=links, me=me, goal=gk, walls=wl))
    tele = (f"[속] 귀가 믿음 {trust_} | 모자람 {float(1 - min(st)):.2f} | 고착(최근 100박자 맴돎) {np.mean(TL['stuck']):.0%} | 다시 생각 {np.mean(TL['again']):.0%}"
            f" | 탐색(최근 100박자 칸 수) {len(set(TL['cells']))} | 어긋남 (최근 300박자) {sum(TL['mm'])}번 | 이 몸짓을 정한 것: {SRC_}")
    Mi.after(x, act, x2, died, B.dead & ~died); x = x2; t += 1
    if bool(died.any()):
        deaths += 1; since = -1; x = reread(B, O, x, rebirth(B, O, Mi, info))
    if t % 1000 == 0:
        G.learn()
        if hasattr(Mi, "rest"):
            Mi.rest()                                                      # RL1: the rest - what the waking beats owed is learned now
        with torch.enable_grad():
            Mi.wo.learn(n=max(1, 2500 // max(1, getattr(Mi.wo, "per_call", 1))))
        KEEP = os.environ.get("ATANOR_KEEP", "")                         # founder 2026-11-30: the free life counts as its experience - kept in its OWN copy
        if KEEP and os.path.abspath(KEEP) == os.path.abspath(path):      # (only when the being was started from that copy; the source being is never written)
            import json as _json
            Mi.save(f"{KEEP}/mind.tmp"); torch.save(G.state(), f"{KEEP}/going.tmp")
            Mi.save_life(f"{KEEP}/life.tmp")                                 # what is still being lived: replay ring (filled part), momentum, fast state, trust
            for nm_ in ("mind", "going", "life"):                            # all three written before any is replaced: a failed write leaves the old matching set
                os.replace(f"{KEEP}/{nm_}.tmp", f"{KEEP}/{nm_}.pt")
            _json.dump(dict(free_beats=T0 + t, pushes=pushes, knocks=knocks, lamp_flips=lamp_flips, saved=time.strftime("%Y-%m-%d %H:%M:%S")), open(f"{KEEP}/free_life.json", "w"))
    if True:                                                            # display only: four in-between pictures per beat, at the world's own tempo (a beat = 0.2 s)
        sk = B.w.stock[0].cpu().numpy(); left = period - t % period
        if goal >= 0 and getattr(G, "Pu", None) is not None:
            aim = "제 목표 있음 (스스로 믿는 자리로 귀가 벡터가 걸음)"
        else:
            aim = "목표 없음 (부족 .3 이하 - 평소 고름)"
        med = f"{int(np.median(waits[-20:]))}" if waits else "-"
        p_now, h_now = w.pos.clone(), w.head.clone(); dh = (h_now - h_was + np.pi) % (2 * np.pi) - np.pi; jump = bool((p_now - p_was).norm() > 1.0)
        for k_ in range(1, 5):
            al_ = 1.0 if jump else k_ / 4
            w.pos = p_was + (p_now - p_was) * al_; w.head = (h_was + dh * al_) % (2 * np.pi)
            eye_ = B.render()[0].cpu().numpy().copy(); pos_ = w.pos[0].cpu().numpy(); hd_ = float(w.head[0])   # the being's own picture (its renderer, its wall cues)
            ret_ = O.ret[O.img[0]]                                         # its own eye (canon fovea): where it fixates this beat - centre and the four rings
            for j_, bx in enumerate(ret_.boxes):
                x0_, y0_, hh, ww = int(bx[0][0]), int(bx[1][0]), int(bx[2]), int(bx[3]); Hh, Ww = eye_.shape[:2]
                c_ = np.array([255, 255, 0]) if j_ == 0 else np.array([0, 230, 255]) * (1.0 - 0.18 * j_)
                x1_, y1_ = min(x0_ + ww, Ww) - 1, min(y0_ + hh, Hh) - 1
                eye_[y0_, x0_:x1_ + 1] = c_; eye_[y1_, x0_:x1_ + 1] = c_; eye_[y0_:y1_ + 1, x0_] = c_; eye_[y0_:y1_ + 1, x1_] = c_
            w.pos, w.head = p_now.clone(), h_now.clone()
            fx, fy = corners[k]; rows_now = [("".join("." if ch == "f" else ch for ch in r_)) for r_ in rows]
            rows_now[fy] = rows_now[fy][:fx] + "f" + rows_now[fy][fx + 1:]      # the map shows where food is now (it moves), not where it started
            if FREE:
                rows_now = list(rows)
                for d_ in TOY:
                    ox_, oy_ = d_["c"]; rows_now[oy_] = rows_now[oy_][:ox_] + CH[d_["kind"]] + rows_now[oy_][ox_ + 1:]
                VIEW.push(eye_, rows_now, pos_, hd_, st, None, f"ATANOR {os.path.basename(path)} - 풀어 둠 (아무것도 시키지 않음), 박자 {t}" + (f" (이 공간에서 산 박자 {T0 + t}, 1000박자마다 제 사본에 남김)" if os.environ.get("ATANOR_KEEP", "") and os.path.abspath(os.environ["ATANOR_KEEP"]) == os.path.abspath(path) else ""),
                          f"모자람 없음, 과제 없음, 판정 없음. 민 횟수 {pushes} | 물건끼리 부딪힘 {knocks} | 등 켜고 끔 {lamp_flips}" + chr(10) + tele + chr(10)
                          + "지도: 초록 = 무거운 공 (조금 구름) | 노랑 = 가벼운 공 (멀리 구르고 벽에서 튐) | 분홍 = 저 혼자 떠도는 것 | 보라/흰 = 등 (밀면 켜지고 꺼짐). 기둥, 가운데 반쪽 벽, 구석의 작은 굴." + chr(10)
                          + "존재는 왼쪽의 제 눈만 봄. 무엇을 할지는 제가 고름; 우리는 의미를 주지 않음.")
                import colorsys                                              # its inner state as one plain block for any display (the cube): nothing here is acted on by the being
                P16 = np.array(TL["pos"]); act_ = float(np.clip(np.linalg.norm(np.diff(P16, axis=0), axis=1).mean() / 0.4, 0, 1)) if len(P16) > 1 else 0.0
                think_ = float(np.mean(TL["again"])); new_ = float(row_["unfamiliar"]); whole_ = float(row_["whole"])
                rgb_ = colorsys.hsv_to_rgb(0.60 - 0.50 * act_, 0.35 + 0.60 * new_, 0.35 + 0.65 * whole_)   # still = blue, moving = warm; the unfamiliar deepens the colour; wholeness lights it
                with VIEW.LOCK:
                    VIEW.STATE["vital"] = dict(t=t, activity=round(act_, 3), rethinking=round(think_, 3), unfamiliar=round(new_, 3), wholeness=round(whole_, 3), habit=round(float(row_["habit"]), 3), pushes=pushes, knocks=knocks, lamp_flips=lamp_flips, things=[dict(at=list(d_["c"]), kind=CH[d_["kind"]], moving=bool(d_["vel"])) for d_ in TOY],
                                               touching_an_orb=bool(any(abs(ox_ - pos_[0]) < 1.6 and abs(oy_ - pos_[1]) < 1.6 for ox_, oy_ in ORBS)), rgb=[int(255 * v) for v in rgb_], orbs=[list(o_) for o_ in ORBS], me=[round(float(pos_[0]), 2), round(float(pos_[1]), 2), round(hd_, 2)])
                time.sleep(0.04); continue
            VIEW.push(eye_, rows_now, pos_, hd_, st, sk,
                  ((f"강한 우회 방 (주머니 안에서 태어남: 먹이에서 먼저 멀어져야 감), 시작 {seed}, 눈높이 {EYE_H}칸, 박자 {t}" if S5 else f"관문 2 - 세계 A3 (두 방, 샘은 문 너머 안 보임), 시작 {seed}, 눈높이 {EYE_H}칸, 박자 {t}") if A3 else f"관문 1 주선 존재 (귀가 벡터 + 제 목표) - 세계 A2, 방 {lay}, 눈높이 {EYE_H}칸, 박자 {t}"),
                  (f"물 {st[0]:.2f}  먹이 {st[1]:.2f} | 먹이는 {NAME[k]} | {aim}" if A3 else f"물 {st[0]:.2f}  먹이 {st[1]:.2f} | 먹이는 지금 {NAME[k]} ({left}박자 뒤 옮김) | {aim}") + chr(10)
                  + f"채움 물 {got[0]} / 먹이 {got[1]} | 죽음 {deaths} | 배고픔->먹이 대기 (최근 20번 중앙값) {med}박자" + chr(10)                  + tele + chr(10)
                  + "지도는 판정 쪽만 봄 (파랑 물, 주황 먹이). 존재는 왼쪽의 제 눈만 봄. 64몸 삶을 마친 마음이 한 몸으로 이어 삶." + chr(10)
                  + "화면은 박자 사이를 이어 그림 (보기만 부드럽게; 존재의 몸짓은 그대로 한 박자 0.2초에 하나)." + chr(10)
                  + "왼쪽은 존재 자신의 그림. 노란 네모 = 중심와 (가장 자세히 봄), 하늘색 네모들 = 주변 고리 넷 (멀수록 거칠게). 둘째 길 (전체 그림 80x48, 깊이)은 화면 전체.")
            time.sleep(0.04)
