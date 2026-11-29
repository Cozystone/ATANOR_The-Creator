"""XP1 (atanor_os/WORLD_A_PROTOCOL.md): when the result it expected does not come, what changes - the expectation, the preference, or
the next hand? The integrated being at the MV1 hand device. At split points the whole life is saved; in one branch everything goes
on as it was, in the other the one rise that was due to a body (it pressed the working input, the lever gave, its record expects
recovery) is left out. Same state, same lots. Read in order after the expected beat has passed: the record's forecast for that
hand, the record's order of the two hands, the next hand actually tried.
  PYTHONPATH=. python -m tools.expect_split OUT.json --being DIR --eye 1.1 --motor-src F [--check 1]"""
import argparse, copy, importlib.util, json, random, time
import numpy as np, torch
from tools.need_fork import place, DEV
from tools.a1_channel import V2
from tools.s4_kin import being, rebirth, reread
from tools.lever_world import layout
from tools.device_move import MoveBody
from atanor_os.emerge.room_body import RoomBody
from atanor_os.emerge.body_contract import Channel

WIN = 40
import threading, types                                                   # saving a whole life: modules, generators and locks held inside the being are not state - they are passed on as they are
for _t in (types.ModuleType, torch.Generator, type(threading.Lock()), type(threading.RLock())):
    copy._deepcopy_dispatch[_t] = lambda x_, memo_: x_


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--being", required=True); ap.add_argument("--eye", type=float, default=1.1); ap.add_argument("--bodies", type=int, default=48); ap.add_argument("--beats", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=9962); ap.add_argument("--motor-src", required=True); ap.add_argument("--first", type=int, default=3000); ap.add_argument("--every", type=int, default=120); ap.add_argument("--check", type=int, default=0)
    a = ap.parse_args(); V2["on"] = True; RoomBody.default_eye = a.eye; RoomBody.default_cues = True; t0 = time.time(); n = a.bodies; T = a.beats; assert not 7701 <= a.seed <= 7712
    rows, info = layout(); torch.manual_seed(a.seed); gen = torch.Generator(); gen.manual_seed(a.seed + 5)
    B = MoveBody(n, rows, drain=1 / 50.0, seed=a.seed, device=DEV, regrow=None); B.c.sensors[2] = Channel("vector", (3,), motion=True); B.setup(gen)
    O, Mi = being(B, n, a.being); every = torch.ones(n, dtype=torch.bool, device=DEV); B.w.store[:] = 0.75; place(B, info); O.reset(every); Mi.begin(every); Mi.prev = None
    sp = importlib.util.spec_from_file_location("motor_src", a.motor_src); mm = importlib.util.module_from_spec(sp); sp.loader.exec_module(mm)
    S = dict(B=B, O=O, Mi=Mi, AO=[mm.MotorProposal(torch.tensor(B.combos, device=DEV), 1) for _ in range(n)], x=None, last=torch.zeros(n, dtype=torch.long, device=DEV)); S["x"] = O(B.raw())
    idx = {tuple(c): i for i, c in enumerate(B.combos)}; H = [idx[(0, 0, 1)], idx[(0, 0, 2)]]
    defi = lambda x_: 1 - x_[:, [S["Mi"].going.ins[2], S["Mi"].going.ins[1]]].clamp(0, 1)
    cand = lambda x_, pick, due, alw: torch.cat([q.propose(pick[i:i + 1], defi(x_)[i:i + 1], due[i:i + 1], alw) for i, q in enumerate(S["AO"])])
    Mi.motor_candidate = cand

    def beat():
        B_, O_, M_ = S["B"], S["O"], S["Mi"]; x = S["x"]; act = M_.choose(x); al = ~B_.dead.clone(); B_.step(act); x2 = O_(B_.raw()); died = al & B_.dead
        d_ = defi(x2) - defi(x)
        for i, q in enumerate(S["AO"]):
            q.record(act[i:i + 1], d_[i:i + 1], B_.dead[i:i + 1].clone())
        M_.after(x, act, x2, died, B_.dead & ~died); S["x"] = x2; S["last"] = torch.where(B_.pressed > 0, B_.pressed, S["last"]); took = B_.pressed.clone(); hand = B_.hand[act].clone()
        if B_.dead.any():
            cut_ = B_.dead.clone(); dd_ = rebirth(B_, O_, M_, info); B_.busy[cut_] = 0; B_.rise_in[cut_] = -1; B_.fall_in[cut_] = -1; S["x"] = reread(B_, O_, S["x"], dd_); S["last"][cut_] = 0
        return took, hand, died

    def record_view(i, h):
        """What body i's record holds now: the change of its two lacks it expects after hand h, and whether it ranks h over the other hand (as its proposal would, at its present lacks)."""
        q = S["AO"][i]; mean = q.total / q.count.clamp_min(1)[..., None]; eff = q.groups @ mean[1:].sum(0); d = defi(S["x"])[i]
        u = [float(-((d + eff[H[k]]).clamp(0, 1).square().mean())) for k in (0, 1)]
        return float(eff[H[h - 1]].sum() - eff[H[2 - h]].sum()), u[h - 1] - u[2 - h]          # (the lacks' change it expects after this hand, against the other hand: negative = more recovery from this one; its ranking of the two at its present lacks)

    def save():
        g = S["B"].gen; S["B"].gen = None; snap = copy.deepcopy(S); S["B"].gen = g
        return snap, g.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, np.random.get_state(), random.getstate()

    def load(pack):
        snap, gs, ts, cs, ns, rs = pack; S.update(copy.deepcopy(snap)); S["B"].gen = gen; gen.set_state(gs); torch.set_rng_state(ts); np.random.set_state(ns); random.setstate(rs)
        if cs is not None:
            torch.cuda.set_rng_state_all(cs)
        S["Mi"].motor_candidate = cand

    def window(omit):
        """WIN beats from here. omit: bodies whose pending rise is left out (nothing else differs). Returns per-beat (took, hand), and the record's view at each body's read beat."""
        if omit is not None:
            S["B"].rise_in[omit] = -1
        tk = []; hd = []; view = {}
        for s in range(WIN):
            took, hand, died = beat(); tk.append(took.cpu().numpy()); hd.append(hand.cpu().numpy())
            for i, (h, due) in Q.items():
                if s == due + 1:
                    view[i] = record_view(i, h)
        return np.array(tk), np.array(hd), view

    ev = []; t = 0; nxt = a.first; same_check = None; EXPS = []
    while t < T:
        if t == nxt:
            B_ = S["B"]; ri = B_.rise_in.cpu().numpy(); pres = B_.present.cpu().numpy(); dead = B_.dead.cpu().numpy(); last = S["last"].cpu().numpy(); Q = {}
            for i in range(n):
                if ri[i] >= 1 and ri[i] <= 7 and pres[i] and not dead[i] and last[i] in (1, 2):
                    exp, pref = record_view(i, int(last[i]))
                    EXPS.append(round(exp, 4))
                    if exp < -0.05:                                        # its record expects recovery from this hand
                        Q[i] = (int(last[i]), int(ri[i]))
            pack = save(); om = torch.zeros(n, dtype=torch.bool, device=DEV)
            for i in Q:
                om[i] = True
            if a.check and same_check is None:                             # the test of the test: two branches with nothing left out must be identical
                A1 = window(None); load(pack); A2 = window(None); load(pack); same_check = bool((A1[0] == A2[0]).all() and (A1[1] == A2[1]).all()); print("twins identical without the intervention:", same_check, flush=True)
            tkB, hdB, vB = window(om if Q else None); load(pack); tkA, hdA, vA = window(None)
            for i, (h, due) in Q.items():
                def nxt_hand(tk, hd):
                    j = np.nonzero(tk[due + 1:, i])[0]; k = np.nonzero(hd[due + 1:, i])[0]
                    return (int(tk[due + 1 + j[0], i]) if len(j) else 0), (int(hd[due + 1 + k[0], i]) if len(k) else 0)
                ta, ha = nxt_hand(tkA, hdA); tb, hb = nxt_hand(tkB, hdB)
                if i in vA and i in vB:
                    ev.append(dict(body=i, t=t, hand=h, due=due, forecast_given=round(vA[i][0], 4), forecast_omitted=round(vB[i][0], 4), prefers_same_given=bool(vA[i][1] > 0), prefers_same_omitted=bool(vB[i][1] > 0),
                                   next_tried_same_given=bool(ha == h), next_tried_same_omitted=bool(hb == h), next_taken_same_given=bool(ta == h), next_taken_same_omitted=bool(tb == h), tried_given=ha, tried_omitted=hb))
            t += WIN; nxt += a.every; continue
        beat(); t += 1
        if t % 1000 == 0:
            G = S["Mi"].going; G.learn()
            with torch.enable_grad():
                S["Mi"].wo.learn(n=max(1, 2500 // max(1, getattr(S["Mi"].wo, "per_call", 1))))
            print("beat", t, "s", round(time.time() - t0), "splits so far", len(ev), flush=True)
    bodies = sorted(set(e["body"] for e in ev)); rng = np.random.RandomState(0)

    def per_body(f):
        v = np.array([np.mean([f(e) for e in ev if e["body"] == b]) for b in bodies]); bs = [v[rng.randint(0, len(v), len(v))].mean() for _ in range(4000)] if len(v) else [0, 0]
        return dict(mean=round(float(v.mean()), 4) if len(v) else None, ci95=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)], bodies_with_the_effect=int((v > 0).sum()))
    r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md XP1", being=a.being, bodies=n, beats=T, seed=a.seed, twins_identical_without_the_intervention=same_check, events=len(ev), bodies_with_events=len(bodies), expectation_of_pending_presses_quartiles=[round(float(v), 4) for v in np.quantile(EXPS, [0, .25, .5, .75, 1])] if EXPS else None, pending_presses_seen=len(EXPS),
             forecast_for_that_hand_given_omitted=[round(float(np.mean([e["forecast_given"] for e in ev])), 4), round(float(np.mean([e["forecast_omitted"] for e in ev])), 4)] if ev else None,
             step1_forecast_less_recovery_when_omitted=per_body(lambda e: e["forecast_omitted"] - e["forecast_given"]),
             prefers_the_same_hand_given_omitted=[round(float(np.mean([e["prefers_same_given"] for e in ev])), 3), round(float(np.mean([e["prefers_same_omitted"] for e in ev])), 3)] if ev else None,
             step2_order_of_hands_turned=per_body(lambda e: float(e["prefers_same_given"]) - float(e["prefers_same_omitted"])),
             next_tried_same_hand_given_omitted=[round(float(np.mean([e["next_tried_same_given"] for e in ev])), 3), round(float(np.mean([e["next_tried_same_omitted"] for e in ev])), 3)] if ev else None,
             step3_next_hand_changed=per_body(lambda e: float(e["next_tried_same_given"]) - float(e["next_tried_same_omitted"])),
             next_taken_same_hand_given_omitted=[round(float(np.mean([e["next_taken_same_given"] for e in ev])), 3), round(float(np.mean([e["next_taken_same_omitted"] for e in ev])), 3)] if ev else None, seconds=round(time.time() - t0))
    print(json.dumps(r, indent=1), flush=True); json.dump(dict(r, all_events=ev), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
