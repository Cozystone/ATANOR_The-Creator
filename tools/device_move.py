"""MV1 (atanor_os/WORLD_A_PROTOCOL.md): the cost of moving an ability already shown. The integrated being with the per-body record that
passed scene 1 and DV1, put as it is at the hand device of AU1 (no mouth, no ear): which input restores the body changes unseen every
150-250 beats, the wrong one costs, and the device is away for stretches (felt at the hand). Does its hand follow its own results here?
  PYTHONPATH=. python -m tools.device_move OUT.json --being DIR --eye 1.1 [--motor own --motor-src F] [--script stay]"""
import argparse, importlib.util, json, time
import numpy as np, torch
from tools.need_fork import place, DEV
from tools.a1_channel import V2
from tools.s4_kin import being, rebirth, reread
from tools.lever_world import LeverBody, layout, BUSY, RISE, FALL, RISE_AT, FALL_AT
from atanor_os.emerge.room_body import RoomBody
from atanor_os.emerge.body_contract import Channel


class MoveBody(LeverBody):
    rise_delay = RISE_AT
    fall_delay = FALL_AT

    def setup(self, gen):
        n, d = self.n, self.dev; self.gen = gen; self.work = torch.randint(1, 3, (n,), generator=gen).to(d); self.nxt = torch.randint(150, 251, (n,), generator=gen).to(d); self.present = torch.ones(n, dtype=torch.bool, device=d)
        self.pres_left = torch.randint(120, 201, (n,), generator=gen).to(d); self.feel = torch.zeros(n, device=d); self.right_now = torch.zeros(n, dtype=torch.bool, device=d); self.rose = torch.zeros(n, dtype=torch.bool, device=d)

    def raw(self):
        r = RoomBody.raw(self); r[3][:, 19] = self.feel; return r               # the touch at the hand (TC1): a give, a stop, nothing - nothing also when the device is away

    @torch.no_grad()
    def step(self, act, dt=None):
        f = RoomBody.step(self, act, dt); w = self.w; alive = ~w.dead; n, d = self.n, self.dev; hd = self.hand[act]
        self.nxt -= 1; ch = self.nxt <= 0
        if bool(ch.any()):
            self.work = torch.where(ch, 3 - self.work, self.work); self.nxt = torch.where(ch, torch.randint(150, 251, (n,), generator=self.gen).to(d), self.nxt)
        self.pres_left -= 1; tg = self.pres_left <= 0
        if bool(tg.any()):
            self.present = torch.where(tg, ~self.present, self.present); there = torch.randint(120, 201, (n,), generator=self.gen).to(d); away = torch.randint(50, 101, (n,), generator=self.gen).to(d)
            self.pres_left = torch.where(tg, torch.where(self.present, there, away), self.pres_left)
        press = (hd != 0) & (self.busy == 0) & alive & self.present; right = press & (hd == self.work); self.pressed = torch.where(press, hd, torch.zeros_like(hd)); self.right_now = right
        self.feel = torch.where((hd == 0) | ~self.present, 0.0, torch.where(press, 0.5, 1.0))
        self.rise_in = torch.where(right, torch.full_like(self.rise_in, self.rise_delay), self.rise_in)
        self.fall_in = torch.where(press & ~right, torch.full_like(self.fall_in, self.fall_delay), self.fall_in)
        self.busy = torch.where(press, torch.full_like(self.busy, BUSY), (self.busy - 1).clamp(min=0))
        rise_now = (self.rise_in == 0) & alive; fall_now = (self.fall_in == 0) & alive; self.rose = rise_now
        if bool(rise_now.any()):
            low = w.store.argmin(1); idx = torch.nonzero(rise_now)[:, 0]; w.store[idx, low[idx]] = (w.store[idx, low[idx]] + RISE).clamp(max=1.0); f[idx, low[idx]] = True
        if bool(fall_now.any()):
            w.store[fall_now] = w.store[fall_now] - FALL
        self.rise_in = torch.where(self.rise_in >= 0, self.rise_in - 1, self.rise_in); self.fall_in = torch.where(self.fall_in >= 0, self.fall_in - 1, self.fall_in)
        w.dead |= (w.store <= 0).any(1)
        return f


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--being", required=True); ap.add_argument("--eye", type=float, default=1.1); ap.add_argument("--bodies", type=int, default=48); ap.add_argument("--beats", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=9961); ap.add_argument("--motor", default="", choices=["", "own"]); ap.add_argument("--motor-src", default=""); ap.add_argument("--script", default="", choices=["", "stay"])
    a = ap.parse_args(); V2["on"] = True; RoomBody.default_eye = a.eye; RoomBody.default_cues = True; t0 = time.time(); n = a.bodies; T = a.beats; assert not 7701 <= a.seed <= 7712
    rows, info = layout(); torch.manual_seed(a.seed); gen = torch.Generator(); gen.manual_seed(a.seed + 5)
    B = MoveBody(n, rows, drain=1 / 50.0, seed=a.seed, device=DEV, regrow=None); B.c.sensors[2] = Channel("vector", (3,), motion=True); B.setup(gen)
    O, Mi = being(B, n, a.being); w = B.w; G = Mi.going; every = torch.ones(n, dtype=torch.bool, device=DEV); w.store[:] = 0.75; place(B, info); O.reset(every); Mi.begin(every); Mi.prev = None; x = O(B.raw())
    defi = lambda x_: 1 - x_[:, [G.ins[2], G.ins[1]]].clamp(0, 1); idx = {tuple(c): i for i, c in enumerate(B.combos)}; AO = None
    if a.motor == "own":                                                  # Astra's scene-1 record, one a body (imported at run time) - the record that passed scene 1 and DV1
        sp = importlib.util.spec_from_file_location("motor_src", a.motor_src); mm = importlib.util.module_from_spec(sp); sp.loader.exec_module(mm)
        AO = [mm.MotorProposal(torch.tensor(B.combos, device=DEV), 1) for _ in range(n)]
        Mi.motor_candidate = lambda x_, pick, due, alw: torch.cat([q.propose(pick[i:i + 1], defi(x_)[i:i + 1], due[i:i + 1], alw) for i, q in enumerate(AO)])
    L = {k: np.zeros((T, n), np.int8) for k in ("took", "right", "work", "died", "present", "rose")}; pick = torch.ones(n, dtype=torch.long, device=DEV); since = torch.full((n,), 99, device=DEV); pend = torch.full((n,), -1, device=DEV)
    code = torch.tensor([idx[(0, 0, 0)], idx[(0, 0, 1)], idx[(0, 0, 2)]], device=DEV)
    for t in range(T):
        act = Mi.choose(x)
        if a.script:                                                      # judge's check: a hand that keeps the input that brought a rise and shifts after a press that brought none
            act = torch.where(since >= 17, code[pick], code[0].expand(n))
        L["work"][t] = B.work.cpu().numpy(); L["present"][t] = B.present.cpu().numpy(); al = ~B.dead.clone(); B.step(act); x2 = O(B.raw()); died = al & B.dead
        L["took"][t] = B.pressed.cpu().numpy(); L["right"][t] = B.right_now.cpu().numpy(); L["died"][t] = died.cpu().numpy(); L["rose"][t] = B.rose.cpu().numpy()
        if a.script:
            tk = B.pressed > 0; pend = torch.where(tk, torch.zeros_like(pend), torch.where(pend >= 0, pend + 1, pend)); since = torch.where(tk, torch.zeros_like(since), since + 1)
            pend = torch.where(B.rose, torch.full_like(pend, -1), pend); miss = pend == RISE_AT + 1; pick = torch.where(miss, 3 - pick, pick); pend = torch.where(miss, torch.full_like(pend, -1), pend)
        if AO is not None:
            d_ = defi(x2) - defi(x)
            for i, q in enumerate(AO):
                q.record(act[i:i + 1], d_[i:i + 1], B.dead[i:i + 1].clone())
        Mi.after(x, act, x2, died, B.dead & ~died); x = x2
        if B.dead.any():
            cut_ = B.dead.clone(); dd_ = rebirth(B, O, Mi, info); B.busy[cut_] = 0; B.rise_in[cut_] = -1; B.fall_in[cut_] = -1; x = reread(B, O, x, dd_)
        if (t + 1) % 1000 == 0:
            G.learn()
            with torch.enable_grad():
                Mi.wo.learn(n=max(1, 2500 // max(1, getattr(Mi.wo, "per_call", 1))))
            print("beat", t + 1, "s", round(time.time() - t0), "deaths", int(L["died"][t - 999:t + 1].sum()), "right", round(float(L["right"][t - 999:t + 1].sum() / max((L["took"][t - 999:t + 1] > 0).sum(), 1)), 3), flush=True)
    lo = T * 2 // 3; per = []; sr = []; sw = []; share = []; first = []
    for i in range(n):
        pr = np.nonzero(L["took"][lo:, i])[0] + lo; A_, B_ = [], []
        for p0, p1 in zip(pr[:-1], pr[1:]):
            if L["died"][p0:p1, i].any() or L["work"][p0, i] != L["work"][p1, i]:
                continue
            (A_ if L["right"][p0, i] else B_).append(float(L["took"][p0, i] == L["took"][p1, i]))
        if len(A_) >= 5 and len(B_) >= 5:
            per.append(np.mean(A_) - np.mean(B_)); sr.append(np.mean(A_)); sw.append(np.mean(B_))
        share.append(L["right"][lo:, i].sum() / max(len(pr), 1))
        chg = np.nonzero(np.diff(L["work"][lo:, i]) != 0)[0] + lo + 1
        for c in chg:
            nx = pr[pr >= c]
            if len(nx):
                first.append(int(L["right"][nx[0], i]))
    per = np.array(per); rng = np.random.RandomState(0); bs = [per[rng.randint(0, len(per), len(per))].mean() for _ in range(4000)] if len(per) else [0, 0]
    r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md MV1", being=a.being, motor=a.motor, script=a.script, bodies=n, beats=T, seed=a.seed, deaths_total=int(L["died"].sum()), deaths_last_third=int(L["died"][lo:].sum()), presses_last_third=int((L["took"][lo:] > 0).sum()),
             same_input_after_right=round(float(np.mean(sr)), 3) if sr else None, same_input_after_wrong=round(float(np.mean(sw)), 3) if sw else None, difference=round(float(per.mean()), 3) if len(per) else None, ci95=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
             bodies_read=int(len(per)), bodies_with_positive_difference=int((per > 0).sum()), presses_on_the_working_input=round(float(np.mean(share)), 3), bodies_at_or_over_60pct=int((np.array(share) >= 0.6).sum()), per_body_share=[round(float(v), 2) for v in share],
             first_press_after_a_change_right=round(float(np.mean(first)), 3) if first else None, changes_read=len(first), seconds=round(time.time() - t0))
    r["bar_met"] = bool(r["difference"] is not None and r["difference"] >= 0.15 and r["ci95"][0] > 0 and r["presses_on_the_working_input"] >= 0.60)
    print(json.dumps({k: v for k, v in r.items() if k != "per_body_share"}), flush=True); json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
