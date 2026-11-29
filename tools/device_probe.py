"""FQ0-S (atanor_os/WORLD_A_PROTOCOL.md): what each act lets a body observe at the FQ0 device - the judge's reading with scripted hands,
no being. The same start (a steady presser, 17 phases) is cloned across fault kinds and hands; every hand uses only what a body can
sense: its own presses and the rises. Read: when the missed rise can be noticed, when the first check's outcome is in and what it rules
out, when control is regained - and, per pair of kinds, the first beat at which one hand's stream of rises differs between the kinds.
  PYTHONPATH=. python -m tools.device_probe OUT.json"""
import argparse, json, time
import numpy as np, torch
from tools.need_fork import place, DEV
from tools.a1_channel import V2
from tools.lever_world import layout
from tools.device_fault import FaultBody, D0
from atanor_os.emerge.room_body import RoomBody
from atanor_os.emerge.body_contract import Channel

KINDS = ("late", "moved", "dead"); HANDS = ("keep", "none", "wait_first", "switch_first"); PH = 17; T0 = 70; WIN = 150
PLAN = dict(keep=["K"], none=[], wait_first=["W", "S"], switch_first=["S", "W"])


def run(d1, seed=9961):
    cells = [(k, hnd, ph) for k in KINDS for hnd in HANDS for ph in range(PH)]; n = len(cells)
    rows, info = layout(); torch.manual_seed(seed); gen = torch.Generator(); gen.manual_seed(seed)
    B = FaultBody(n, rows, drain=1 / 50.0, seed=seed, device=DEV, regrow=None); B.c.sensors[2] = Channel("vector", (3,), motion=True)
    B.setup(torch.zeros(n, device=DEV), gen); B.work[:] = 1; B.old[:] = 1; B.nxt[:] = 10 ** 6; w = B.w; w.store[:] = 0.75; place(B, info)
    idx = {tuple(c): i for i, c in enumerate(B.combos)}; code = torch.tensor([idx[(0, 0, 0)], idx[(0, 0, 1)], idx[(0, 0, 2)]], device=DEV)
    S = [dict(mode="steady", lp=-99, li=0, plan=list(PLAN[hnd]), detect=None, verdicts=[], regain=None, refused=0) for _, hnd, _ in cells]
    rose = np.zeros((T0 + WIN, n), bool); press = np.zeros((T0 + WIN, n), np.int8)
    for t in range(T0 + WIN):
        if t == T0:                                                       # the fault begins, unseen
            for i, (k, _, _) in enumerate(cells):
                if k == "late":
                    B.mode[i] = 1; B.delay[i] = d1
                elif k == "moved":
                    B.mode[i] = 2; B.work[i] = 2
                else:
                    B.mode[i] = 3
        a = np.zeros(n, int)
        for i, (k, hnd, ph) in enumerate(cells):
            s = S[i]; free = t - s["lp"] >= 17; m = s["mode"]
            if m == "steady":
                a[i] = 1 if (free and t >= ph) else 0
            elif m == "keep":
                a[i] = 1 if free else 0
            elif m in ("W_press", "late_known"):                          # press the old input, then hold off through the late answer's beat
                a[i] = 1 if (free and t - s["lp"] > d1) else 0
            elif m in ("S_press", "moved_known"):
                a[i] = 2 if free else 0
        w.store[:] = 0.75; w.dead[:] = False
        B.step(code[torch.tensor(a, device=DEV)]); ro = B.rose.cpu().numpy(); pr = B.pressed.cpu().numpy(); rose[t] = ro; press[t] = pr
        for i, (k, hnd, ph) in enumerate(cells):
            s = S[i]; m = s["mode"]
            if a[i]:
                if pr[i] != a[i]:
                    s["refused"] += 1
                else:
                    s["lp"], s["li"] = t, int(a[i])
                    if m == "W_press":
                        s["mode"] = "W_hold"
                    elif m == "S_press":
                        s["mode"] = "S_hold"
            m = s["mode"]; due = t - s["lp"]

            def nxt():
                if s["plan"]:
                    c = s["plan"].pop(0); s["mode"] = dict(K="keep", W="W_press", S="S_press")[c]
                    if c == "W" and s["li"] == 1 and due <= d1:               # a press of the old input is still out: hold off on that one
                        s["mode"] = "W_hold"
                else:
                    s["mode"] = "stop"
            if t >= T0 and ro[i] and s["detect"] is not None and s["regain"] is None:
                s["regain"] = t - T0
            if m == "steady" and s["li"] == 1 and due == D0 and not ro[i]:  # the rise that was due did not come
                s["detect"] = t - T0; nxt(); m = s["mode"]; due = t - s["lp"]
            if m == "W_hold":
                if ro[i]:
                    s["verdicts"].append(["wait", t - T0, "late"]); s["mode"] = "late_known"
                elif due >= d1:
                    s["verdicts"].append(["wait", t - T0, "not late"]); nxt()
            elif m == "S_hold" and due == D0:
                if ro[i]:
                    s["verdicts"].append(["switch", t - T0, "moved"]); s["mode"] = "moved_known"
                else:
                    s["verdicts"].append(["switch", t - T0, "not moved"]); nxt()
    assert sum(s["refused"] for s in S) == 0 and rose[:T0].sum() > 0
    rng = lambda v: None if not v else [int(min(v)), float(np.median(v)), int(max(v))]
    out = {}; streams = {}
    for k in KINDS:
        for hnd in HANDS:
            I = [i for i, c in enumerate(cells) if c[0] == k and c[1] == hnd]; Q = [S[i] for i in I]; streams[(k, hnd)] = rose[T0:, I]
            v1 = [q["verdicts"][0] for q in Q if q["verdicts"]]; v2 = [q["verdicts"][1] for q in Q if len(q["verdicts"]) > 1]
            out[f"{k} | {hnd}"] = dict(missed_rise_noticed_at=rng([q["detect"] for q in Q if q["detect"] is not None]), first_check_outcome_at=rng([v[1] for v in v1]), first_check_says=sorted(set(v[2] for v in v1)),
                                       second_check_outcome_at=rng([v[1] for v in v2]), second_check_says=sorted(set(v[2] for v in v2)), regained=sum(q["regain"] is not None for q in Q), regained_at=rng([q["regain"] for q in Q if q["regain"] is not None]),
                                       regain_mean=(round(float(np.mean([q["regain"] for q in Q])), 1) if all(q["regain"] is not None for q in Q) else None))
    tell = {}
    for ka, kb, name in (("late", "moved", "FQ0: late or moved"), ("moved", "dead", "moved or dead (waiting cannot tell)"), ("late", "dead", "late or dead (switching cannot tell)")):
        for hnd in HANDS:
            A, Bm = streams[(ka, hnd)], streams[(kb, hnd)]; first = []
            for j in range(A.shape[1]):
                df = np.nonzero(A[:, j] != Bm[:, j])[0]; first.append(int(df[0]) if len(df) else None)
            got = [f for f in first if f is not None]
            tell[f"{name} | {hnd}"] = dict(phases_where_the_streams_differ=len(got), first_beat_they_differ=rng(got))
    return out, tell


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); a = ap.parse_args(); V2["on"] = True; RoomBody.default_eye = 1.1; RoomBody.default_cues = True; t0 = time.time(); r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md FQ0-S", window=WIN, phases=PH)
    for d1 in (18, 30, 40):
        out, tell = run(d1); exp = {}
        for p in (0.8, 0.2):
            for hnd in ("wait_first", "switch_first"):
                la, mo = out[f"late | {hnd}"]["regain_mean"], out[f"moved | {hnd}"]["regain_mean"]
                exp[f"{int(p * 100)}% late | {hnd}"] = None if la is None or mo is None else round(p * la + (1 - p) * mo, 1)
        r[f"late_delay_{d1}"] = dict(by_kind_and_hand=out, what_tells_the_kinds_apart=tell, expected_beats_to_regain=exp)
        print(d1, json.dumps(exp), flush=True)
        for k, v in tell.items():
            print("  ", k, v, flush=True)
        if d1 == 18:
            for k, v in out.items():
                print("  ", k, json.dumps(v), flush=True)
    r["seconds"] = round(time.time() - t0); json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
