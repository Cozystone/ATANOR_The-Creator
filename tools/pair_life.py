"""HL1 (atanor_os/WORLD_A_PROTOCOL.md): one independent being living an OBJECT life or a SIDE life at the two-thing device, its own mind
and record; at checkpoints the whole life is saved, given problems of things never shown (in both test forms, the exchange of
sides between first and second choice unforeseeable), and restored - the test leaves nothing in the life.
  PYTHONPATH=. python -m tools.pair_life OUT.json --being DIR --motor-src F --life object|side --seed N"""
import argparse, copy, importlib.util, json, random, threading, time, types
import numpy as np, torch
from tools.need_fork import place, DEV
from tools.a1_channel import V2
from tools.s4_kin import being, rebirth, reread
from tools.pair_world import PairBody, layout, TRAIN, HELD
from atanor_os.emerge.room_body import RoomBody
from atanor_os.emerge.body_contract import Channel

for _t in (types.ModuleType, torch.Generator, type(threading.Lock()), type(threading.RLock())):
    copy._deepcopy_dispatch[_t] = lambda x_, memo_: x_


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--being", required=True); ap.add_argument("--eye", type=float, default=1.1); ap.add_argument("--motor-src", required=True); ap.add_argument("--life", required=True, choices=["object", "side"])
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--beats", type=int, default=6000); ap.add_argument("--every", type=int, default=2000); ap.add_argument("--problems", type=int, default=12); ap.add_argument("--cap", type=int, default=1600)
    a = ap.parse_args(); V2["on"] = True; RoomBody.default_eye = a.eye; RoomBody.default_cues = True; t0 = time.time(); assert not 7701 <= a.seed <= 7712
    rows, info = layout(); torch.manual_seed(a.seed); gen = torch.Generator(); gen.manual_seed(a.seed + 5)
    B = PairBody(1, rows, drain=1 / 50.0, seed=a.seed, device=DEV, regrow=None); B.c.sensors[2] = Channel("vector", (3,), motion=True); B.setup(gen, a.life, TRAIN)
    O, Mi = being(B, 1, a.being); one = torch.ones(1, dtype=torch.bool, device=DEV); B.w.store[:] = 0.75; place(B, info); O.reset(one); Mi.begin(one); Mi.prev = None
    sp = importlib.util.spec_from_file_location("motor_src", a.motor_src); mm = importlib.util.module_from_spec(sp); sp.loader.exec_module(mm)
    S = dict(B=B, O=O, Mi=Mi, AO=mm.MotorProposal(torch.tensor(B.combos, device=DEV), 1), x=None); S["x"] = O(B.raw())
    defi = lambda x_: 1 - x_[:, [S["Mi"].going.ins[2], S["Mi"].going.ins[1]]].clamp(0, 1)
    cand = lambda x_, pick, due, alw: S["AO"].propose(pick, defi(x_), due, alw); Mi.motor_candidate = cand

    def beat():
        B_, O_, M_ = S["B"], S["O"], S["Mi"]; x = S["x"]; tr = int(B_.trial[0]); pb = int(B_.problem[0]); sw = bool(B_.swapped[0]); act = M_.choose(x); al = ~B_.dead.clone(); B_.step(act); x2 = O_(B_.raw()); died = al & B_.dead
        S["AO"].record(act, defi(x2) - defi(x), B_.dead.clone()); M_.after(x, act, x2, died, B_.dead & ~died); S["x"] = x2
        out = (int(B_.pressed[0]), int(B_.took_obj[0]), bool(B_.right_now[0]), bool(died[0]), tr, pb, sw)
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

    def test(form, t):
        """Problems of things never shown, three choices each; the sides are exchanged between the first and second choice in half of them, by a plan the body cannot foresee."""
        B_ = S["B"]; rs = np.random.RandomState(a.seed * 7 + t + (0 if form == "object" else 1)); plan = [True] * (a.problems // 2) + [False] * (a.problems - a.problems // 2); rs.shuffle(plan)
        B_.rule = form; B_.pool = HELD; B_.trials_per = 3; B_.plan = plan; B_.problem[:] = 0; B_.new_problem(0); B_.swapped[:] = False; B_.draw(); B_.busy[:] = 0; B_.rise_in[:] = -1; B_.swap_in[:] = -1; P = {}; dead = set()
        for _ in range(a.cap):
            pr, obj, ok, died, tr, pb, sw = beat()
            if pb > a.problems:
                break
            if died:
                dead.add(pb)
            if pr:
                P.setdefault(pb, []).append(dict(trial=tr, hand=pr, obj=obj, right=ok, exchanged_before=sw))
        out = []
        for pb, L in sorted(P.items()):
            if pb in dead or pb > a.problems or len(L) < 2 or L[0]["trial"] != 0 or L[1]["trial"] != 1:
                continue
            out.append(dict(first_right=L[0]["right"], exchanged=L[1]["exchanged_before"], second_right=L[1]["right"], second_same_hand=L[1]["hand"] == L[0]["hand"], second_same_thing=L[1]["obj"] == L[0]["obj"],
                            third_right=(L[2]["right"] if len(L) > 2 and L[2]["trial"] == 2 else None)))
        return out

    life = []; tests = {}; t = 0
    while True:
        if t % a.every == 0:
            pack = save(); tests[t] = {}
            for form in ("object", "side"):
                tests[t][form] = test(form, t); load(pack)
            print("checkpoint", t, "s", round(time.time() - t0), {f: len(v) for f, v in tests[t].items()}, flush=True)
        if t >= a.beats:
            break
        pr, obj, ok, died, tr, pb, sw = beat(); t += 1
        if pr:
            life.append((t, pb, tr, pr, obj, int(ok)))
        if t % 1000 == 0:
            G = S["Mi"].going; G.learn()
            with torch.enable_grad():
                S["Mi"].wo.learn(n=max(1, 2500 // max(1, getattr(S["Mi"].wo, "per_call", 1))))
    L = np.array(life) if life else np.zeros((0, 6), int)
    by_trial = {str(k): (round(float(L[L[:, 2] == k][:, 5].mean()), 3) if (L[:, 2] == k).any() else None) for k in range(6)}
    r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md HL1", life=a.life, seed=a.seed, beats=a.beats, choices_made=int(len(L)), problems_completed=int(L[:, 1].max()) if len(L) else 0, problems_completed_by_checkpoint={str(c): int(L[L[:, 0] <= c][:, 1].max()) if (L[:, 0] <= c).any() else 0 for c in tests},
             choices_by_checkpoint={str(c): int((L[:, 0] <= c).sum()) for c in tests}, right_in_life_by_choice_within_problem=by_trial, right_in_life_last_third=round(float(L[L[:, 0] > a.beats * 2 // 3][:, 5].mean()), 3) if len(L) else None, tests={str(k): v for k, v in tests.items()}, seconds=round(time.time() - t0))
    print(json.dumps({k: v for k, v in r.items() if k != "tests"}), flush=True); json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
