"""WP1 (atanor_os/WORLD_A_PROTOCOL.md): does one independent being learn WITHIN a problem? The HL1 device and lives, problems of 6, 30 or
60 choices, no checkpoint tests. Logged per choice: problem, its place in the problem, side, thing, right, and whether a death fell
inside the problem. Probes at set moments: right after a press is taken the whole life is saved; one branch lives on as it is, in
the other only the outcome of that press is flipped (a rise left out, or a rise given); the being's hand record's order of the two
hands and the next hand actually pressed are read in both. Alignment checked in the run: the arrangement the being saw when it
chose is the one its press took.
  PYTHONPATH=. python -m tools.wp_life OUT.json --being DIR --motor-src F --life object|side --trials 6|30|60 --seed N"""
import argparse, copy, importlib.util, json, random, threading, time, types
import numpy as np, torch
from tools.need_fork import place, DEV
from tools.a1_channel import V2
from tools.s4_kin import being, rebirth, reread
from tools.pair_world import PairBody, layout, TRAIN
from atanor_os.emerge.room_body import RoomBody
from atanor_os.emerge.body_contract import Channel

for _t in (types.ModuleType, torch.Generator, type(threading.Lock()), type(threading.RLock())):
    copy._deepcopy_dispatch[_t] = lambda x_, memo_: x_


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--being", required=True); ap.add_argument("--eye", type=float, default=1.1); ap.add_argument("--motor-src", required=True); ap.add_argument("--life", required=True, choices=["object", "side"])
    ap.add_argument("--trials", type=int, required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--beats", type=int, default=6000); ap.add_argument("--probe-from", type=int, default=1000); ap.add_argument("--probe-every", type=int, default=500)
    a = ap.parse_args(); V2["on"] = True; RoomBody.default_eye = a.eye; RoomBody.default_cues = True; t0 = time.time(); assert not 7701 <= a.seed <= 7712
    rows, info = layout(); torch.manual_seed(a.seed); gen = torch.Generator(); gen.manual_seed(a.seed + 5)
    B = PairBody(1, rows, drain=1 / 50.0, seed=a.seed, device=DEV, regrow=None); B.c.sensors[2] = Channel("vector", (3,), motion=True); B.setup(gen, a.life, TRAIN); B.trials_per = a.trials
    O, Mi = being(B, 1, a.being); one = torch.ones(1, dtype=torch.bool, device=DEV); B.w.store[:] = 0.75; place(B, info); O.reset(one); Mi.begin(one); Mi.prev = None
    sp = importlib.util.spec_from_file_location("motor_src", a.motor_src); mm = importlib.util.module_from_spec(sp); sp.loader.exec_module(mm)
    S = dict(B=B, O=O, Mi=Mi, AO=mm.MotorProposal(torch.tensor(B.combos, device=DEV), 1), x=None, seen=(int(B.left[0]), int(B.right[0]))); S["x"] = O(B.raw())
    idx = {tuple(c): i for i, c in enumerate(B.combos)}; H = [idx[(0, 0, 1)], idx[(0, 0, 2)]]
    defi = lambda x_: 1 - x_[:, [S["Mi"].going.ins[2], S["Mi"].going.ins[1]]].clamp(0, 1)
    cand = lambda x_, pick, due, alw: S["AO"].propose(pick, defi(x_), due, alw); Mi.motor_candidate = cand

    def order():
        """The record's ranking of the first hand over the second at the body's present lacks (positive = first hand ahead)."""
        q = S["AO"]; mean = q.total / q.count.clamp_min(1)[..., None]; eff = q.groups @ mean[1:].sum(0); d = defi(S["x"])[0]
        u = [float(-((d + eff[h]).clamp(0, 1).square().mean())) for h in H]; return u[0] - u[1]

    def beat():
        B_, O_, M_ = S["B"], S["O"], S["Mi"]; x = S["x"]; seen = S["seen"]; tr = int(B_.trial[0]); pb = int(B_.problem[0]); act = M_.choose(x); al = ~B_.dead.clone()
        took_pair = (int(B_.left[0]), int(B_.right[0])); B_.step(act); x2 = O_(B_.raw()); died = al & B_.dead
        S["AO"].record(act, defi(x2) - defi(x), B_.dead.clone()); M_.after(x, act, x2, died, B_.dead & ~died); S["x"] = x2; S["seen"] = (int(B_.left[0]), int(B_.right[0]))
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

    def branch(flip, hand):
        """Live on to the next press; flip = the outcome of the press just taken is reversed. Returns the record's order at the first beat the device is free again, and the next hand pressed."""
        if flip:
            S["B"].rise_in[0] = -1 if int(S["B"].rise_in[0]) >= 0 else 7      # a rise left out, or a rise given at the beat it would have come
        od = None
        for _ in range(80):
            free = int(S["B"].busy[0]) == 0
            if free and od is None:
                od = order()
            o = beat()
            if o["died"]:
                return od, None
            if o["pr"]:
                return od, o["pr"]
        return od, None

    life = []; probes = []; nxt = a.probe_from; t = 0; mis = 0; probs_died = set()
    while t < a.beats:
        o = beat(); t += 1
        if o["died"]:
            probs_died.add(o["pb"])
        if o["pr"]:
            mis += not o["aligned"]; life.append((t, o["pb"], o["tr"], o["pr"], o["obj"], int(o["ok"])))
            if t >= nxt and o["tr"] + 1 < a.trials:                       # a probe: the press just taken; its outcome is still on the way
                nxt += a.probe_every; pack = save(); right = o["ok"]; oa, ha = branch(False, o["pr"]); load(pack); ob, hb = branch(True, o["pr"]); load(pack)
                sign = 1 if o["pr"] == 1 else -1                          # order expressed as "the hand just pressed over the other"
                probes.append(dict(t=t, trial=o["tr"], hand=o["pr"], was_right=right, order_as_lived=None if oa is None else round(sign * oa, 5), order_flipped=None if ob is None else round(sign * ob, 5),
                                   next_same_as_lived=None if ha is None else bool(ha == o["pr"]), next_same_flipped=None if hb is None else bool(hb == o["pr"])))
        if t % 1000 == 0:
            G = S["Mi"].going; G.learn()
            with torch.enable_grad():
                S["Mi"].wo.learn(n=max(1, 2500 // max(1, getattr(S["Mi"].wo, "per_call", 1))))
    L = np.array(life) if life else np.zeros((0, 6), int)
    r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md WP1", who="being", life=a.life, trials=a.trials, seed=a.seed, beats=a.beats, presses=int(len(L)), problems_met=int(L[:, 1].max()) if len(L) else 0, problems_with_a_death=len(probs_died),
             presses_where_the_seen_arrangement_was_not_the_one_taken=int(mis), choices=[list(map(int, row)) for row in L], probes=probes, seconds=round(time.time() - t0))
    print(json.dumps({k: v for k, v in r.items() if k not in ("choices", "probes")} | dict(probes=len(probes))), flush=True); json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
