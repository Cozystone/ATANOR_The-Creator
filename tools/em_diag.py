"""EM1-D (atanor_os/WORLD_A_PROTOCOL.md): the diagnosis of EM1, as Astra set it - the same life and test as tools/em_life.py, with the organ watched.
At the second press of each test problem, read backwards: was an event opened for the first press; was it settled, holding the first
outcome, before the second choice; did choice read it; did reading another event change the ranking of the hands; did the hand follow.
Original text of EM1 follows.
EM1: one independent being with the two-speed event memory at the seat of the motor candidate (in place of
Astra's scene-1 record), living an OBJECT or a SIDE life at the six-choice two-thing device. At checkpoints the whole life is saved and
tested on things never shown (the organ's slow learner held fixed; one idle beat after the new things are set, so the first choice
sees them): at each problem, right after the first press, two branches - the organ keeps the event it lived, or is handed an event
drawn from another time of its life - to the second press. Restored after.
  PYTHONPATH=. python -m tools.em_life OUT.json --being DIR --life object|side --seed N"""
import argparse, copy, gc, json, random, threading, time, types
import psutil
MEM = []
import numpy as np, torch
from tools.need_fork import place, DEV
from tools.a1_channel import V2
from tools.s4_kin import being, rebirth, reread
from tools.pair_world import PairBody, layout, TRAIN, HELD
from atanor_os.emerge.event_memory import EventMemory as _EM


class EventMemory(_EM):
    """The same organ; it only writes down what it does (beat of each open and settle, each time choice reads it)."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.t = 0; self.log_open = []; self.log_settle = []; self.log_read = []; self.alt = None; self.by_id = {}; self.restore_id = None

    def beat(self, x_before, act, x_after, gain, cut):
        self.t += 1; s0 = self.settled; super().beat(x_before, act, x_after, gain, cut)
        for o in self.open:
            if "id" not in o:
                o["id"] = self.t; self.log_open.append((self.t, o["h"]))
        if self.settled > s0:
            self.log_settle.append((self.t, self.fast[1], round(float(self.fast[2]), 4), self.fast[3]))

    def _settle(self, o):
        self._last_id = o.get('id'); super()._settle(o); self.fast = (self.fast[0], self.fast[1], self.fast[2], o.get('id')); self.by_id[o.get('id')] = self.fast

    def foretell(self, x_now, ev=None, use_fast=True):
        ev = self.fast if (use_fast and ev is None) else ev
        return super().foretell(x_now, ev=None if ev is None else ev[:3], use_fast=False)

    def propose(self, x_now, pick, due):
        restored = False
        if self.restore_id is not None and self.fast is not None and self.fast[3] != self.restore_id and self.restore_id in self.by_id:
            self.override = self.by_id[self.restore_id]; restored = True       # the UPPER-BOUND diagnosis: the judge puts back the first event the slot lost, at the moment choice asks
        live = self.fast if not restored else None
        out = super().propose(x_now, pick, due)
        if bool(due[0]) and int(self.hand[pick[0]]) != 0 and self.settled >= 5:
            p = self.foretell(x_now, ev=self.override, use_fast=self.override is None); q = self.foretell(x_now, ev=self.alt, use_fast=False) if self.alt is not None else p
            r_ = self.foretell(x_now, ev=self.fast, use_fast=False) if restored else p
            self.log_read.append(dict(t=self.t + 1, fast_id=None if self.fast is None else self.fast[3], restored=restored, own_best=1 if p[0] >= p[1] else 2, other_best=1 if q[0] >= q[1] else 2, margin=round(p[0] - p[1], 4),
                                      margin_without_restoring=round(r_[0] - r_[1], 4), best_without_restoring=1 if r_[0] >= r_[1] else 2, proposed=int(self.hand[out[0]])))
        if restored:
            self.override = None
        return out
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
        gc.collect(); MEM.append((round(psutil.Process().memory_info().rss / 2 ** 30, 2), round(torch.cuda.memory_reserved() / 2 ** 30, 2) if torch.cuda.is_available() else 0.0))     # memory read right after each restore; and below, memory only (2026-11-29): the copies of a whole life made for branching held tens of GB until collected; no effect on what the being does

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
            if o["pr"] and not (o["tr"] == 0 and not o["died"]):
                S["last_press_t"] = S["EM"].t
            if o["pr"] and o["tr"] == 0 and not o["died"]:
                first = o; pack = save(); t1 = S["EM"].t; alt_ev = life_store[rs2.randint(len(life_store))] if life_store else None; S["EM"].alt = alt_ev; n_o, n_s, n_r = len(S["EM"].log_open), len(S["EM"].log_settle), len(S["EM"].log_read)
                prev_press = S.get("last_press_t", 0); A = to_second(o["pb"]); t2 = S["EM"].t
                opens = [x for x in S["EM"].log_open if prev_press < x[0] <= t1 and x[1] == first["pr"]]; oid = opens[-1][0] if opens else None
                sets = [x for x in S["EM"].log_settle[n_s:] if oid is not None and x[3] == oid and x[0] < t2]
                reads = [x for x in S["EM"].log_read[n_r:] if x["t"] <= t2]; reads_it = [x for x in reads if oid is not None and x["fast_id"] == oid]
                D = dict(opened=oid is not None, beats_from_start_to_press=(t1 - oid) if oid else None, settled_before_second=bool(sets), outcome_held=(sets[0][2] if sets else None), read_by_choice=bool(reads_it),
                         ranking_changed_by_another_event=(reads_it[-1]["own_best"] != reads_it[-1]["other_best"]) if reads_it else None, hand_followed=(A is not None and reads_it and A["pr"] == reads_it[-1]["proposed"]) if reads_it else None,
                         reads_any=len(reads), proposed_last=(reads[-1]["proposed"] if reads else None)); S["EM"].alt = None; load(pack); S["last_press_t"] = S["EM"].t
                S["EM"].override = alt_ev; Bb = to_second(o["pb"]); S["EM"].override = None; load(pack); S["last_press_t"] = S["EM"].t          # the shuffled branch gets the SAME event the ranking was read against
                displaced = bool(sets) and any(x["fast_id"] != oid for x in reads if x["t"] > sets[0][0]); C = None; Dc = None
                if displaced:                                                     # only where the first event was settled and then pushed out of the slot: put it back where choice asks
                    n_r2 = len(S["EM"].log_read); S["EM"].restore_id = oid; C = to_second(o["pb"]); S["EM"].restore_id = None; rr = [x for x in S["EM"].log_read[n_r2:] if x["restored"]]
                    Dc = dict(restored_reads=len(rr), margin_restored=(rr[0]["margin"] if rr else None), margin_as_lived=(rr[0]["margin_without_restoring"] if rr else None), ranking_changed=(rr[0]["own_best"] != rr[0]["best_without_restoring"]) if rr else None,
                              proposed=(rr[0]["proposed"] if rr else None), next_hand=(C["pr"] if C else None), next_right=(C["ok"] if C else None)); load(pack); S["last_press_t"] = S["EM"].t
                if A is not None and Bb is not None:
                    out.append(dict(diag=D, displaced=displaced, restored=Dc, came=(D["outcome_held"] is not None and D["outcome_held"] > 0.1), first_right=first["ok"], exchanged=bool(S["B"].plan[(o["pb"] - 1) % len(plan)]), own_right=A["ok"], shuffled_right=Bb["ok"], own_same_thing=A["obj"] == first["obj"], own_same_side=A["pr"] == first["pr"],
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
            S["last_press_t"] = S["EM"].t; mis += not o["aligned"]; life.append((t, o["pb"], o["tr"], o["pr"], o["obj"], int(o["ok"])))
        if t % 1000 == 0:
            G = S["Mi"].going; G.learn()
            with torch.enable_grad():
                S["Mi"].wo.learn(n=max(1, 2500 // max(1, getattr(S["Mi"].wo, "per_call", 1))))
    L = np.array(life) if life else np.zeros((0, 6), int)
    r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md EM1-D", life=a.life, seed=a.seed, beats=a.beats, presses=int(len(L)), problems_met=int(L[:, 1].max()) if len(L) else 0, presses_where_the_seen_arrangement_was_not_the_one_taken=int(mis), memory_after_each_restore_gb_ram_gpu=MEM, events_settled=S["EM"].settled,
             right_in_life_last_third=round(float(L[L[:, 0] > a.beats * 2 // 3][:, 5].mean()), 3) if len(L) else None, right_by_choice_within_problem={str(k): (round(float(L[L[:, 2] == k][:, 5].mean()), 3) if (L[:, 2] == k).any() else None) for k in range(6)},
             choices=[list(map(int, c)) for c in L], tests={str(k): v for k, v in tests.items()}, seconds=round(time.time() - t0))
    print(json.dumps({k: v for k, v in r.items() if k not in ("tests", "choices")}), flush=True); json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
