"""EM1 (atanor_os/WORLD_A_PROTOCOL.md): one independent being with the two-speed event memory at the seat of the motor candidate (in place of
Astra's scene-1 record), living an OBJECT or a SIDE life at the six-choice two-thing device. At checkpoints the whole life is saved and
tested on things never shown (the organ's slow learner held fixed; one idle beat after the new things are set, so the first choice
sees them): at each problem, right after the first press, two branches - the organ keeps the event it lived, or is handed an event
drawn from another time of its life - to the second press. Restored after.
  PYTHONPATH=. python -m tools.em_life OUT.json --being DIR --life object|side --seed N"""
import argparse, copy, gc, json, random, threading, time, types
import numpy as np, torch
from tools.need_fork import place, DEV
from tools.a1_channel import V2
from tools.s4_kin import being, rebirth, reread
from tools.pair_world import PairBody, layout, TRAIN, HELD
from atanor_os.emerge.event_memory import EventMemory
from atanor_os.emerge.room_body import RoomBody
from atanor_os.emerge.body_contract import Channel

for _t in (types.ModuleType, torch.Generator, type(threading.Lock()), type(threading.RLock())):
    copy._deepcopy_dispatch[_t] = lambda x_, memo_: x_


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--being", required=True); ap.add_argument("--eye", type=float, default=1.1); ap.add_argument("--life", required=True, choices=["object", "side"]); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--beats", type=int, default=6000); ap.add_argument("--every", type=int, default=2000); ap.add_argument("--problems", type=int, default=12); ap.add_argument("--cap", type=int, default=1600)
    a = ap.parse_args(); V2["on"] = True; RoomBody.default_eye = a.eye; RoomBody.default_cues = True; t0 = time.time(); assert not 7701 <= a.seed <= 7712
    rows, info = layout(); torch.manual_seed(a.seed); gen = torch.Generator(); gen.manual_seed(a.seed + 5)
    B = PairBody(1, rows, drain=1 / 50.0, seed=a.seed, device=DEV, regrow=None); B.c.sensors[2] = Channel("vector", (3,), motion=True); B.setup(gen, a.life, TRAIN)
    O, Mi = being(B, 1, a.being); one = torch.ones(1, dtype=torch.bool, device=DEV); B.w.store[:] = 0.75; place(B, info); O.reset(one); Mi.begin(one); Mi.prev = None; x0 = O(B.raw())
    S = dict(B=B, O=O, Mi=Mi, EM=EventMemory(B.combos, x0.shape[1], DEV, seed=a.seed), x=x0, seen=(int(B.left[0]), int(B.right[0])))
    idx = {tuple(c): i for i, c in enumerate(B.combos)}; REST = idx[(0, 0, 0)]
    defi = lambda x_: 1 - x_[:, [S["Mi"].going.ins[2], S["Mi"].going.ins[1]]].clamp(0, 1)
    cand = lambda x_, pick, due, alw: S["EM"].propose(x_[0].detach(), pick, due); Mi.motor_candidate = cand

    def beat(force=None):
        B_, O_, M_ = S["B"], S["O"], S["Mi"]; x = S["x"]; seen = S["seen"]; tr = int(B_.trial[0]); pb = int(B_.problem[0]); act = M_.choose(x)
        if force is not None:
            act = torch.full_like(act, force)
        al = ~B_.dead.clone(); took_pair = (int(B_.left[0]), int(B_.right[0])); B_.step(act); x2 = O_(B_.raw()); died = al & B_.dead
        S["EM"].beat(x[0].detach(), act, x2[0].detach(), float((defi(x) - defi(x2)).sum()), bool(died[0] | B_.dead[0])); M_.after(x, act, x2, died, B_.dead & ~died); S["x"] = x2; S["seen"] = (int(B_.left[0]), int(B_.right[0]))
        out = dict(pr=int(B_.pressed[0]), obj=int(B_.took_obj[0]), ok=bool(B_.right_now[0]), died=bool(died[0]), tr=tr, pb=pb, aligned=(seen == took_pair))
        if B_.dead.any():
            cut_ = B_.dead.clone(); dd_ = rebirth(B_, O_, M_, info); B_.busy[cut_] = 0; B_.rise_in[cut_] = -1; B_.swap_in[cut_] = -1; S["x"] = reread(B_, O_, S["x"], dd_)
        return out

    def save():
        return copy.deepcopy(S), gen.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, np.random.get_state(), random.getstate()

    def load(pack):
        snap, gs, ts, cs, ns, rs = pack; S.update(copy.deepcopy(snap)); S["B"].gen = gen; gen.set_state(gs); torch.set_rng_state(ts); np.random.set_state(ns); random.setstate(rs)
        if cs is not None:
            torch.cuda.set_rng_state_all(cs)
        S["Mi"].motor_candidate = cand
        gc.collect()                                                      # memory only (2026-11-29): the copies of a whole life made for branching held tens of GB until collected; no effect on what the being does

    def to_second(pb):
        """From just after the first press of test problem pb to its second press. Returns (right, same thing, same side) or None."""
        for _ in range(120):
            o = beat()
            if o["died"] or o["pb"] != pb:
                return None
            if o["pr"]:
                return o
        return None

    def test(form, t):
        B_ = S["B"]; rs = np.random.RandomState(a.seed * 7 + t + (0 if form == "object" else 1)); plan = [True] * (a.problems // 2) + [False] * (a.problems - a.problems // 2); rs.shuffle(plan)
        life_store = list(S["EM"].store); S["EM"].frozen = True
        B_.rule = form; B_.pool = HELD; B_.trials_per = 3; B_.plan = plan; B_.problem[:] = 0; B_.new_problem(0); B_.swapped[:] = False; B_.draw(); B_.busy[:] = 0; B_.rise_in[:] = -1; B_.swap_in[:] = -1
        beat(force=REST)                                                  # the new things are seen before anything is chosen
        out = []; rs2 = np.random.RandomState(a.seed * 11 + t); steps = 0
        while steps < a.cap:
            o = beat(); steps += 1
            if o["pb"] > a.problems:
                break
            if o["pr"] and o["tr"] == 0 and not o["died"]:
                first = o; pack = save(); A = to_second(o["pb"]); load(pack)
                S["EM"].override = life_store[rs2.randint(len(life_store))] if life_store else None; Bb = to_second(o["pb"]); S["EM"].override = None; load(pack)
                if A is not None and Bb is not None:
                    out.append(dict(first_right=first["ok"], exchanged=bool(S["B"].plan[(o["pb"] - 1) % len(plan)]), own_right=A["ok"], shuffled_right=Bb["ok"], own_same_thing=A["obj"] == first["obj"], own_same_side=A["pr"] == first["pr"],
                                    shuffled_same_thing=Bb["obj"] == first["obj"], shuffled_same_side=Bb["pr"] == first["pr"]))
        S["EM"].frozen = False
        return out

    life = []; tests = {}; t = 0; mis = 0
    while True:
        if t % a.every == 0:
            pack = save(); tests[t] = {}
            for form in ("object", "side"):
                tests[t][form] = test(form, t); load(pack)
            print("checkpoint", t, "s", round(time.time() - t0), {f: len(v) for f, v in tests[t].items()}, flush=True)
        if t >= a.beats:
            break
        o = beat(); t += 1
        if o["pr"]:
            mis += not o["aligned"]; life.append((t, o["pb"], o["tr"], o["pr"], o["obj"], int(o["ok"])))
        if t % 1000 == 0:
            G = S["Mi"].going; G.learn()
            with torch.enable_grad():
                S["Mi"].wo.learn(n=max(1, 2500 // max(1, getattr(S["Mi"].wo, "per_call", 1))))
    L = np.array(life) if life else np.zeros((0, 6), int)
    r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md EM1", life=a.life, seed=a.seed, beats=a.beats, presses=int(len(L)), problems_met=int(L[:, 1].max()) if len(L) else 0, presses_where_the_seen_arrangement_was_not_the_one_taken=int(mis), events_settled=S["EM"].settled,
             right_in_life_last_third=round(float(L[L[:, 0] > a.beats * 2 // 3][:, 5].mean()), 3) if len(L) else None, right_by_choice_within_problem={str(k): (round(float(L[L[:, 2] == k][:, 5].mean()), 3) if (L[:, 2] == k).any() else None) for k in range(6)},
             choices=[list(map(int, c)) for c in L], tests={str(k): v for k, v in tests.items()}, seconds=round(time.time() - t0))
    print(json.dumps({k: v for k, v in r.items() if k not in ("tests", "choices")}), flush=True); json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
