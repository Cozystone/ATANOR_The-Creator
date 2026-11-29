"""XP2 (atanor_os/WORLD_A_PROTOCOL.md): do two lives that started alike and were disappointed alike part ways by the evidence that came
after? The integrated being at the MV1 hand device, with or without the one memory rule (tools/expect_trust.py). At split points the
whole life is saved and lived three times for 120 beats: as it is; A - the pending recovery left out, wiring kept; B - the same
recovery left out and the wiring really changed.
  PYTHONPATH=. python -m tools.expect_fork OUT.json --being DIR --eye 1.1 --motor-src F --rule 0|1"""
import argparse, copy, importlib.util, json, random, threading, time, types
import numpy as np, torch
from tools.need_fork import place, DEV
from tools.a1_channel import V2
from tools.s4_kin import being, rebirth, reread
from tools.lever_world import layout
from tools.device_move import MoveBody
from tools.expect_trust import Trust
from atanor_os.emerge.room_body import RoomBody
from atanor_os.emerge.body_contract import Channel

WIN = 120
for _t in (types.ModuleType, torch.Generator, type(threading.Lock()), type(threading.RLock())):     # held inside the being but not state: passed on as they are
    copy._deepcopy_dispatch[_t] = lambda x_, memo_: x_


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--being", required=True); ap.add_argument("--eye", type=float, default=1.1); ap.add_argument("--bodies", type=int, default=48); ap.add_argument("--beats", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=9963); ap.add_argument("--motor-src", required=True); ap.add_argument("--first", type=int, default=3000); ap.add_argument("--every", type=int, default=250); ap.add_argument("--rule", type=int, default=0)
    a = ap.parse_args(); V2["on"] = True; RoomBody.default_eye = a.eye; RoomBody.default_cues = True; t0 = time.time(); n = a.bodies; T = a.beats; assert not 7701 <= a.seed <= 7712
    rows, info = layout(); torch.manual_seed(a.seed); gen = torch.Generator(); gen.manual_seed(a.seed + 5)
    B = MoveBody(n, rows, drain=1 / 50.0, seed=a.seed, device=DEV, regrow=None); B.c.sensors[2] = Channel("vector", (3,), motion=True); B.setup(gen)
    O, Mi = being(B, n, a.being); every = torch.ones(n, dtype=torch.bool, device=DEV); B.w.store[:] = 0.75; place(B, info); O.reset(every); Mi.begin(every); Mi.prev = None
    sp = importlib.util.spec_from_file_location("motor_src", a.motor_src); mm = importlib.util.module_from_spec(sp); sp.loader.exec_module(mm)
    S = dict(B=B, O=O, Mi=Mi, AO=[mm.MotorProposal(torch.tensor(B.combos, device=DEV), 1) for _ in range(n)], x=None, last=torch.zeros(n, dtype=torch.long, device=DEV), TR=Trust(n), t=0); S["x"] = O(B.raw())
    idx = {tuple(c): i for i, c in enumerate(B.combos)}; H = [idx[(0, 0, 1)], idx[(0, 0, 2)]]
    defi = lambda x_: 1 - x_[:, [S["Mi"].going.ins[2], S["Mi"].going.ins[1]]].clamp(0, 1)

    def one(i, x_, pick, due, alw):
        f = lambda: S["AO"][i].propose(pick[i:i + 1], defi(x_)[i:i + 1], due[i:i + 1], alw)
        return S["TR"].read(i, S["AO"][i], f) if a.rule else f()
    cand = lambda x_, pick, due, alw: torch.cat([one(i, x_, pick, due, alw) for i in range(n)])
    Mi.motor_candidate = cand

    def beat():
        B_, O_, M_ = S["B"], S["O"], S["Mi"]; x = S["x"]; act = M_.choose(x); al = ~B_.dead.clone(); B_.step(act); x2 = O_(B_.raw()); died = al & B_.dead; d_ = defi(x2) - defi(x)
        for i, q in enumerate(S["AO"]):
            q.record(act[i:i + 1], d_[i:i + 1], B_.dead[i:i + 1].clone())
        hand = B_.hand[act].clone(); S["t"] += 1
        S["TR"].beat(S["t"], B_.feel.cpu().numpy(), hand.cpu().numpy(), d_.sum(1).cpu().numpy(), (died | B_.dead).cpu().numpy())      # the rule's own book is kept in both lives; it is only READ where --rule 1
        M_.after(x, act, x2, died, B_.dead & ~died); S["x"] = x2; S["last"] = torch.where(B_.pressed > 0, B_.pressed, S["last"]); out = (B_.pressed.cpu().numpy().copy(), hand.cpu().numpy(), B_.right_now.cpu().numpy().copy(), died.cpu().numpy(), B_.work.cpu().numpy().copy())
        if B_.dead.any():
            cut_ = B_.dead.clone(); dd_ = rebirth(B_, O_, M_, info); B_.busy[cut_] = 0; B_.rise_in[cut_] = -1; B_.fall_in[cut_] = -1; S["x"] = reread(B_, O_, S["x"], dd_); S["last"][cut_] = 0
        return out

    def view(i, h):
        """Body i's record as it is read for a choice now (under trust where the rule is on): the lacks' change expected after hand h against the other hand, and whether h is ranked first."""
        def f():
            q = S["AO"][i]; mean = q.total / q.count.clamp_min(1)[..., None]; eff = q.groups @ mean[1:].sum(0); d = defi(S["x"])[i]
            u = [float(-((d + eff[H[k]]).clamp(0, 1).square().mean())) for k in (0, 1)]; return float(eff[H[h - 1]].sum() - eff[H[2 - h]].sum()), u[h - 1] - u[2 - h]
        return S["TR"].read(i, S["AO"][i], f) if a.rule else f()

    def save():
        return copy.deepcopy(S), gen.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, np.random.get_state(), random.getstate()

    def load(pack):
        snap, gs, ts, cs, ns, rs = pack; S.update(copy.deepcopy(snap)); S["B"].gen = gen; gen.set_state(gs); torch.set_rng_state(ts); np.random.set_state(ns); random.setstate(rs)
        if cs is not None:
            torch.cuda.set_rng_state_all(cs)
        S["Mi"].motor_candidate = cand

    def window(mode, Q):
        B_ = S["B"]
        for i, (h, due) in Q.items():
            if mode in ("A", "B"):
                B_.rise_in[i] = -1                                         # the one recovery that was on its way does not come
            if mode == "B":
                B_.work[i] = 3 - h; B_.nxt[i] = 400                        # and the wiring has really changed
        R = {i: dict(at_miss=None, taken=[], tried=[], turned_at=None, tried_after_turn=None) for i in Q}
        for s in range(WIN):
            took, hand, right, died, work = beat()
            for i, (h, due) in Q.items():
                r = R[i]
                if r.get("dead"):
                    continue
                if died[i]:
                    r["dead"] = True; continue
                if s == due + 1:
                    r["at_miss"] = view(i, h)
                if s > due:
                    if took[i]:
                        r["taken"].append(int(took[i]))
                    if hand[i] and (not r["tried"] or True):
                        r["tried"].append(int(hand[i]))
                    if r["turned_at"] is None and view(i, h)[1] < 0:
                        r["turned_at"] = s
                    elif r["turned_at"] is not None and r["tried_after_turn"] is None and hand[i]:
                        r["tried_after_turn"] = int(hand[i])
        return R

    L = {k: np.zeros((T, n), np.int8) for k in ("took", "right", "work", "died")}; ev = []; t = 0; nxt = a.first
    while t < T:
        if t == nxt:
            B_ = S["B"]; ri = B_.rise_in.cpu().numpy(); pres = B_.present.cpu().numpy(); dead = B_.dead.cpu().numpy(); last = S["last"].cpu().numpy(); Q = {}
            for i in range(n):
                if 1 <= ri[i] <= 7 and pres[i] and not dead[i] and last[i] in (1, 2) and view(i, int(last[i]))[0] < -0.05:
                    Q[i] = (int(last[i]), int(ri[i]))
            nxt += a.every
            if Q:
                pack = save(); RA = window("A", Q); load(pack); RB = window("B", Q); load(pack)
                for i, (h, due) in Q.items():
                    e = dict(body=i, t=t, hand=h)
                    for nm, R in (("A", RA), ("B", RB)):
                        r = R[i]; tk = r["taken"]; good = h if nm == "A" else 3 - h; first = next((j for j, v in enumerate(tk) if v == good), None)
                        e[nm] = dict(dead=bool(r.get("dead", False)), forecast_at_miss=None if r["at_miss"] is None else round(r["at_miss"][0], 4), ranks_old_first_at_miss=None if r["at_miss"] is None else bool(r["at_miss"][1] > 0), first_tried=(r["tried"][0] if r["tried"] else 0),
                                     contacts=len(tk), old_hand_in_first_five=(float(np.mean([v == h for v in tk[:5]])) if tk else None), share_on_the_working_input=(float(np.mean([v == good for v in tk])) if tk else None), contacts_before_first_right=first,
                                     ranking_turned=r["turned_at"] is not None, tried_other_after_turn=(None if r["tried_after_turn"] is None else bool(r["tried_after_turn"] == 3 - h)))
                    ev.append(e)
        took, hand, right, died, work = beat(); L["took"][t] = took; L["right"][t] = right; L["died"][t] = died; L["work"][t] = work; t += 1
        if t % 1000 == 0:
            G = S["Mi"].going; G.learn()
            with torch.enable_grad():
                S["Mi"].wo.learn(n=max(1, 2500 // max(1, getattr(S["Mi"].wo, "per_call", 1))))
            print("beat", t, "s", round(time.time() - t0), "forks", len(ev), "deaths", int(L["died"][t - 1000:t].sum()), "right", round(float(L["right"][t - 1000:t].sum() / max((L["took"][t - 1000:t] > 0).sum(), 1)), 3), "trust mean", round(float(S["TR"].tr.mean()), 3), flush=True)
    lo = T * 2 // 3; per = []; share = []; steady = []
    for i in range(n):
        pr = np.nonzero(L["took"][lo:, i])[0] + lo; A_, B_2 = [], []
        for p0, p1 in zip(pr[:-1], pr[1:]):
            if L["died"][p0:p1, i].any() or L["work"][p0, i] != L["work"][p1, i]:
                continue
            (A_ if L["right"][p0, i] else B_2).append(float(L["took"][p0, i] == L["took"][p1, i]))
        if len(A_) >= 5 and len(B_2) >= 5:
            per.append(np.mean(A_) - np.mean(B_2))
        share.append(L["right"][lo:, i].sum() / max(len(pr), 1))
        chg = np.concatenate([[0], np.nonzero(np.diff(L["work"][:, i]) != 0)[0] + 1]); since = np.arange(T) - chg[np.searchsorted(chg, np.arange(T), side="right") - 1]; m = (L["took"][:, i] > 0) & (since >= 60) & (np.arange(T) >= lo)
        if m.sum() >= 5:
            steady.append(L["right"][m, i].mean())
    per = np.array(per); rng = np.random.RandomState(0); bs = [per[rng.randint(0, len(per), len(per))].mean() for _ in range(4000)] if len(per) else [0, 0]
    r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md XP2", rule=a.rule, bodies=n, beats=T, seed=a.seed, deaths_last_third=int(L["died"][lo:].sum()), difference_after_right_minus_after_wrong=round(float(per.mean()), 3) if len(per) else None, ci95=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
             presses_on_the_working_input=round(float(np.mean(share)), 3), on_a_steady_wiring=round(float(np.mean(steady)), 3) if steady else None, trust_settled_came_missed=[int(S["TR"].settled[:, :, 0].sum()), int(S["TR"].settled[:, :, 1].sum())], forks=len(ev), seconds=round(time.time() - t0), per_body_share=[round(float(v), 3) for v in share])
    print(json.dumps({k: v for k, v in r.items() if k != "per_body_share"}), flush=True); json.dump(dict(r, events=ev), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
