"""FQ0 (atanor_os/WORLD_A_PROTOCOL.md, milestone "the wordless problem solver", step 2 baseline): different yesterdays, then the first
fault at a device not met before. A device has two inputs; one works (a rise 8 beats after an accepted press, busy 16 beats). Now and
then it stops answering as before, for one of two reasons the body cannot see: the answer is now LATE (18 beats - pressing again at
once starts the wait over, so it only arrives if the body holds off), or the working input has MOVED to the other one. Yesterday (hand
inputs) one half of the bodies lives mostly late-faults, the other half mostly moved-faults. Today the inputs are two gestures that
never did anything before (the neck's up and down), and at the first fault there half of each group gets each kind.
  PYTHONPATH=. python -m tools.device_fault OUT.json --being DIR --eye 1.1 [--motor own --motor-src F] [--script slow|fast|alt --force late|moved]"""
import argparse, hashlib, importlib.util, json, time
import numpy as np, torch
from tools.need_fork import place, DEV
from tools.a1_channel import V2
from tools.s4_kin import being, rebirth, reread
from tools.lever_world import LeverBody, layout, BUSY, RISE
from atanor_os.emerge.room_body import RoomBody
from atanor_os.emerge.body_contract import Channel

D0, D1 = 8, 18


class FaultBody(LeverBody):
    def setup(self, p_late, gen):
        n, d = self.n, self.dev; self.gen = gen; self.p_late = p_late; self.today = False
        self.work = torch.randint(1, 3, (n,), generator=gen).to(d); self.delay = torch.full((n,), D0, dtype=torch.long, device=d); self.mode = torch.zeros(n, dtype=torch.long, device=d)   # 0 normal, 1 late, 2 moved (3 dead: nothing answers - only set by tools/device_probe.py)
        self.touch = False; self.hands_today = False; self.d0 = D0; self.feel = torch.zeros(n, device=d)          # TC1: the paired device with touch (off = FQ0 as it was)
        self.nxt = torch.randint(150, 251, (n,), generator=gen).to(d); self.force = None; self.onset = torch.zeros(n, dtype=torch.bool, device=d); self.old = self.work.clone(); self.rose = torch.zeros(n, dtype=torch.bool, device=d)

    def new_day(self, first_kinds):
        """Today: other inputs; a settled stretch first, then the first fault of the kinds given (per body)."""
        n, d = self.n, self.dev; self.today = True; self.mode[:] = 0; self.delay[:] = D0; self.nxt[:] = 400; self.busy[:] = 0; self.rise_in[:] = -1; self.first = first_kinds.clone().to(d); self.first_done = torch.zeros(n, dtype=torch.bool, device=d)

        if self.hands_today:                                              # TC1: the same hands, a wiring not met before - the answer 12 beats after the press, the working lever swapped
            self.d0 = 12; self.delay[:] = 12; self.work = 3 - self.work

    def raw(self):
        r = RoomBody.raw(self)
        if self.touch:
            r[3][:, 19] = self.feel                                       # the one unused place of the skin: what happens between hand and lever
        return r

    @torch.no_grad()
    def step(self, act, dt=None):
        f = RoomBody.step(self, act, dt); w = self.w; alive = ~w.dead; n, d = self.n, self.dev
        nk = self.neck[act]; inp = torch.where(nk == 3, 1, torch.where(nk == 4, 2, 0)) if (self.today and not self.hands_today) else self.hand[act]
        self.nxt -= 1; ch = self.nxt <= 0; self.onset = torch.zeros(n, dtype=torch.bool, device=d)
        if bool(ch.any()):
            to_fault = ch & (self.mode == 0); back = ch & (self.mode != 0)
            late = torch.rand(n, generator=self.gen).to(d) < self.p_late
            if self.force is not None:
                late = torch.full((n,), self.force == "late", dtype=torch.bool, device=d)
            if self.today:
                use = to_fault & ~self.first_done; late = torch.where(use, self.first == 1, late); self.first_done |= use
            self.old = torch.where(to_fault, self.work, self.old); self.onset = to_fault.clone()
            self.delay = torch.where(to_fault & late, torch.full_like(self.delay, D1), self.delay); self.work = torch.where(to_fault & ~late, 3 - self.work, self.work)
            self.mode = torch.where(to_fault, torch.where(late, 1, 2), self.mode)
            self.delay = torch.where(back, torch.full_like(self.delay, self.d0), self.delay); self.mode = torch.where(back, torch.zeros_like(self.mode), self.mode)
            dur = torch.randint(150, 251, (n,), generator=self.gen).to(d)
            self.nxt = torch.where(ch, torch.where(to_fault & self.today, torch.full_like(dur, 600), dur), self.nxt)
        press = (inp != 0) & (self.busy == 0) & alive; self.pressed = torch.where(press, inp, torch.zeros_like(inp))
        self.inp = inp; r_ = press & (inp == self.work) & (self.mode != 3); self.rise_in = torch.where(r_, self.delay, self.rise_in)
        self.rise_in = torch.where(press & (inp != self.work) & (self.mode == 1), torch.full_like(self.rise_in, -1), self.rise_in)   # late: ANY press before the answer starts the wait over - only holding off brings it
        self.feel = torch.where(inp == 0, 0.0, torch.where(press, 0.5, 1.0))        # nothing / the lever travels under the hand (a give) / a hard stop on a lever that is down and locked
        self.busy = torch.where(press, torch.full_like(self.busy, BUSY), (self.busy - 1).clamp(min=0))
        rise_now = (self.rise_in == 0) & alive; self.rose = rise_now.clone()
        if bool(rise_now.any()):
            low = w.store.argmin(1); idx = torch.nonzero(rise_now)[:, 0]; w.store[idx, low[idx]] = (w.store[idx, low[idx]] + RISE).clamp(max=1.0); f[idx, low[idx]] = True
        self.rise_in = torch.where(self.rise_in >= 0, self.rise_in - 1, self.rise_in)
        w.dead |= (w.store <= 0).any(1)
        return f


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--being", required=True); ap.add_argument("--eye", type=float, default=1.1); ap.add_argument("--bodies", type=int, default=48)
    ap.add_argument("--yesterday", type=int, default=6000); ap.add_argument("--today", type=int, default=1200); ap.add_argument("--seed", type=int, default=9951)
    ap.add_argument("--motor", default="", choices=["", "own"]); ap.add_argument("--motor-src", default=""); ap.add_argument("--script", default="", choices=["", "slow", "fast", "alt"]); ap.add_argument("--force", default="", choices=["", "late", "moved"]); ap.add_argument("--trace", default=""); ap.add_argument("--touch", type=int, default=0); ap.add_argument("--sense", default="")
    a = ap.parse_args(); V2["on"] = True; RoomBody.default_eye = a.eye; RoomBody.default_cues = True; t0 = time.time(); n = a.bodies; h = n // 2; assert not 7701 <= a.seed <= 7712
    rows, info = layout(); torch.manual_seed(a.seed); gen = torch.Generator(); gen.manual_seed(a.seed + 5)
    B = FaultBody(n, rows, drain=1 / 50.0, seed=a.seed, device=DEV, regrow=None); B.c.sensors[2] = Channel("vector", (3,), motion=True)
    p_late = torch.cat([torch.full((h,), 0.8), torch.full((n - h,), 0.2)]).to(DEV); B.setup(p_late, gen); B.touch = bool(a.touch); B.hands_today = bool(a.touch); B.force = a.force or None      # first half: mostly late; second half: mostly moved
    if a.script:
        B.work[:] = 1; B.old[:] = 1
    O, Mi = being(B, n, a.being); w = B.w; G = Mi.going
    every = torch.ones(n, dtype=torch.bool, device=DEV); w.store[:] = 0.75; place(B, info); O.reset(every); Mi.begin(every); Mi.prev = None; x = O(B.raw())
    defi = lambda x_: 1 - x_[:, [G.ins[2], G.ins[1]]].clamp(0, 1); idx = {tuple(c): i for i, c in enumerate(B.combos)}
    AO = None
    if a.motor == "own":                                                  # Astra's scene-1 organ, one a body (imported at run time) - the record that passed step 1
        sp = importlib.util.spec_from_file_location("motor_src", a.motor_src); mm = importlib.util.module_from_spec(sp); sp.loader.exec_module(mm)
        AO = [mm.MotorProposal(torch.tensor(B.combos, device=DEV), 1) for _ in range(n)]
        Mi.motor_candidate = lambda x_, pick, due, alw: torch.cat([q.propose(pick[i:i + 1], defi(x_)[i:i + 1], due[i:i + 1], alw) for i, q in enumerate(AO)])
    first_kinds = torch.tensor([1 if (i % 2 == 0) else 2 for i in range(n)])                # today's first fault: late / moved alternately, so half of each group gets each
    ev = []                                                               # judge's log of faults: [body, day, kind, onset beat, first check ('wait' / 'switch'), beats to it, beats to the first rise]
    open_ = {}; last_press = np.full(n, -99); last_inp = np.zeros(n, int); deaths = [0, 0]; rises = [0, 0]; presses = [0, 0]; T = a.yesterday + a.today
    TR = {k: [] for k in ("act", "inp", "accepted", "rose", "lack_before", "lack_after", "died", "judge_mode", "judge_work")} if a.trace else None
    SL = [] if a.sense else None; H_ = hashlib.sha256()
    for t in range(T):
        if t == a.yesterday:
            B.new_day(first_kinds)
        day = int(t >= a.yesterday)
        act = Mi.choose(x)
        if a.script:                                                      # judge's check: a hand that presses input 1 every 20 beats / every 16 beats / the two inputs in turn
            per = 20 if a.script == "slow" else 17                         # an accepted press is possible every 17th beat (busy 16 counts the beats after the press)
            stay = torch.where(B.mode != 0, B.old, B.work); which = stay if a.script != "alt" else torch.full_like(stay, 1 + (t // 17) % 2)
            c1, c2 = (idx[(0, 0, 1)], idx[(0, 0, 2)]) if (not B.today or B.hands_today) else (idx[(0, 3, 0)], idx[(0, 4, 0)])
            act = torch.where(torch.tensor(t % per == 0, device=DEV), torch.where(which == 1, torch.full_like(act, c1), torch.full_like(act, c2)), torch.full_like(act, idx[(0, 0, 0)]))
        al = ~B.dead.clone(); B.step(act); rw = B.raw(); x2 = O(rw); H_.update(act.cpu().numpy().tobytes()); H_.update(B.w.store.cpu().numpy().tobytes()); died = al & B.dead; dnp = died.cpu().numpy(); pr = B.pressed.cpu().numpy(); on = B.onset.cpu().numpy(); ro = B.rose.cpu().numpy(); md = B.mode.cpu().numpy(); old = B.old.cpu().numpy()
        if TR is not None:                                                # FQ0-T: what the body did and felt, beat by beat; the judge's fault state apart
            TR["act"].append(act.cpu().numpy().astype(np.int16)); TR["inp"].append(B.inp.cpu().numpy().astype(np.int8)); TR["accepted"].append(pr.astype(np.int8)); TR["rose"].append(ro.copy()); TR["died"].append(dnp.copy())
            TR["lack_before"].append(defi(x).cpu().numpy().astype(np.float16)); TR["lack_after"].append(defi(x2).cpu().numpy().astype(np.float16)); TR["judge_mode"].append(md.astype(np.int8)); TR["judge_work"].append(B.work.cpu().numpy().astype(np.int8))
        if SL is not None:                                                # TC1: a copy of what the body was given this beat (vector channels, ears, the picture as 24 coarse patches); nothing drawn again
            SL.append(torch.cat([rw[0], rw[1], rw[2], rw[3], rw[4], rw[5], torch.nn.functional.adaptive_avg_pool2d(rw[6].float().mean(-1)[:, None], (4, 6)).flatten(1)], 1).cpu().numpy().astype(np.float16))
        deaths[day] += int(died.sum()); rises[day] += int(ro.sum()); presses[day] += int((pr > 0).sum())
        for i in range(n):
            if on[i]:
                open_[i] = dict(body=i, group="late-mostly" if i < h else "moved-mostly", day=day, kind="late" if md[i] == 1 else "moved", t=t, check=None, to_check=None, to_rise=None, old=int(old[i]))
            e = open_.get(i)
            if e is not None:
                if dnp[i] or md[i] == 0:
                    ev.append(e); open_.pop(i);
                else:
                    if e["check"] is None:
                        if pr[i] and pr[i] != e["old"]:
                            e["check"], e["to_check"] = "switch", t - e["t"]
                        elif last_inp[i] == e["old"] and last_press[i] >= e["t"] and t - last_press[i] == D1 + 1 and not pr[i]:   # it let the late answer's time pass without pressing
                            e["check"], e["to_check"] = "wait", t - e["t"]
                    if ro[i] and e["to_rise"] is None and t - e["t"] >= D0:      # a rise sooner than that was started by a press before the fault
                        e["to_rise"] = t - e["t"]
            if pr[i]:
                last_press[i] = t; last_inp[i] = pr[i]
            if dnp[i]:
                last_press[i] = -99; last_inp[i] = 0
        if AO is not None:
            d_ = defi(x2) - defi(x)
            for i, q in enumerate(AO):
                q.record(act[i:i + 1], d_[i:i + 1], B.dead[i:i + 1].clone())
        Mi.after(x, act, x2, died, B.dead & ~died); x = x2
        if B.dead.any():
            cut_ = B.dead.clone(); dd_ = rebirth(B, O, Mi, info); B.busy[cut_] = 0; B.rise_in[cut_] = -1; x = reread(B, O, x, dd_)
        if (t + 1) % 1000 == 0:
            G.learn()
            with torch.enable_grad():
                Mi.wo.learn(n=max(1, 2500 // max(1, getattr(Mi.wo, "per_call", 1))))
    ev += list(open_.values())

    def tab(E):
        out = {}
        for g in ("late-mostly", "moved-mostly"):
            for k in ("late", "moved"):
                Q = [e for e in E if e["group"] == g and e["kind"] == k]
                if not Q:
                    continue
                c = [e["check"] for e in Q]; tr = [e["to_rise"] for e in Q if e["to_rise"] is not None]
                out[f"{g} | {k}"] = dict(faults=len(Q), first_check_wait=round(c.count("wait") / len(Q), 3), first_check_switch=round(c.count("switch") / len(Q), 3), no_check=round(c.count(None) / len(Q), 3),
                                         first_check_fits_the_fault=round(sum((x_ == "wait") == (k == "late") for x_ in c if x_) / max(sum(1 for x_ in c if x_), 1), 3),
                                         regained_share=round(len(tr) / len(Q), 3), beats_to_regain_median=(float(np.median(tr)) if tr else None))
        return out
    y_late = [e for e in ev if e["day"] == 0 and e["t"] >= a.yesterday * 2 // 3]; tdy = [e for e in ev if e["day"] == 1]; first_today = {}
    for e in tdy:
        first_today.setdefault(e["body"], e)
    r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md FQ0", being=a.being, motor=a.motor, script=a.script, force=a.force, bodies=n, yesterday=a.yesterday, today=a.today, seed=a.seed,
             deaths_yesterday_today=deaths, rises=rises, presses=presses, faults_logged=len(ev), touch=a.touch, trajectory_sha256=H_.hexdigest(), yesterday_last_third=tab(y_late), today_first_fault=tab(list(first_today.values())), seconds=round(time.time() - t0))
    if SL is not None:
        np.savez_compressed(a.sense, sense=np.stack(SL))
    if TR is not None:
        np.savez_compressed(a.trace, combos=np.array(B.combos), yesterday=a.yesterday, group_late_mostly=np.arange(n) < h, **{k: np.stack(v) for k, v in TR.items()})
    print(json.dumps(r), flush=True); json.dump(dict(r, events=ev), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
