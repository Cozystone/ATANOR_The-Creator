"""DV1 (atanor_os/WORLD_A_PROTOCOL.md, gate 1 "hand and device", first device): what I do against what comes anyway. The lever cell of
scene 1, bodies in pairs. The first of a pair has a causal device: one hand brings a rise 8 beats later, the other a fall 14 beats later.
The second has the same cell and the same hands, and receives every rise and fall of its partner at the same beat - whatever it presses.
Same frequency, same timing in the life of the world; only in the first does the hand matter. Nothing tells the being which it is in.
  PYTHONPATH=. python -m tools.device_pair OUT.json --being DIR --eye 1.1 [--motor chain|own --motor-src F] [--script good|bad|none]"""
import argparse, importlib.util, json, time
import numpy as np, torch
from tools.need_fork import place, DEV
from tools.a1_channel import V2
from tools.s4_kin import being, rebirth, reread
from tools.lever_world import LeverBody, layout, BUSY, RISE, FALL, RISE_AT, FALL_AT
from atanor_os.emerge.room_body import RoomBody
from atanor_os.emerge.body_contract import Channel


class PairBody(LeverBody):
    good = 1

    @torch.no_grad()
    def step(self, act, dt=None):
        f = RoomBody.step(self, act, dt); w = self.w; alive = ~w.dead; n = self.n; h = n // 2
        hd = self.hand[act]; press = (hd != 0) & (self.busy == 0) & alive; self.pressed = torch.where(press, hd, torch.zeros_like(hd))
        causal = torch.arange(n, device=self.dev) < h
        r_ = press & (hd == self.good) & causal; fl_ = press & (hd != self.good) & causal
        self.rise_in = torch.where(r_, torch.full_like(self.rise_in, RISE_AT), self.rise_in); self.fall_in = torch.where(fl_, torch.full_like(self.fall_in, FALL_AT), self.fall_in)
        self.busy = torch.where(press, torch.full_like(self.busy, BUSY), (self.busy - 1).clamp(min=0))
        rise_c = (self.rise_in == 0) & causal; fall_c = (self.fall_in == 0) & causal
        rise_now = (rise_c | torch.cat([torch.zeros(h, dtype=torch.bool, device=self.dev), rise_c[:h]])) & alive      # the partner's event, delivered to the second of the pair
        fall_now = (fall_c | torch.cat([torch.zeros(h, dtype=torch.bool, device=self.dev), fall_c[:h]])) & alive
        if bool(rise_now.any()):
            low = w.store.argmin(1); idx = torch.nonzero(rise_now)[:, 0]; w.store[idx, low[idx]] = (w.store[idx, low[idx]] + RISE).clamp(max=1.0); f[idx, low[idx]] = True
        if bool(fall_now.any()):
            w.store[fall_now] = w.store[fall_now] - FALL
        self.events = (rise_now, fall_now)
        self.rise_in = torch.where(self.rise_in >= 0, self.rise_in - 1, self.rise_in); self.fall_in = torch.where(self.fall_in >= 0, self.fall_in - 1, self.fall_in)
        w.dead |= (w.store <= 0).any(1)
        return f


class OwnEffect:
    """DV2 (WORLD_A_PROTOCOL.md): the founder's own-effect bedrock in the being's choice, one record a body. At beats where a body could
    press it notes rest / hand 1 / hand 2; 16 beats later, the change of its own inside lack. Own effect = eta squared of that change by
    class over the last 60 (minus chance), progress = older minus newer half of its error per class. A chosen press stands with
    p = sigmoid((lp_press + effect - lp_rest) / TEMP), 5% coin flip; otherwise the same move with the hand at rest."""
    LAG, K, TEMP, EPS, KC = 16, 60, .02, .05, 40

    def __init__(self, n, combos, seed):
        self.n = n; self.rng = np.random.default_rng(seed + 31); self.pend = [[] for _ in range(n)]; self.hist = [[] for _ in range(n)]
        self.err = [{0: [], 1: []} for _ in range(n)]; self.idx = {tuple(c): i for i, c in enumerate(combos)}; self.combos = [tuple(c) for c in combos]
        self.eff = np.zeros(n); self.kept = 0; self.dropped = 0; self.rest_until = np.zeros(n, dtype=np.int64); self.hold = False; self.t = 0

    def effect(self, i):
        H = self.hist[i][-self.K:]
        if len(H) < 12:
            return 1.0                                                     # not known yet: worth a look
        o = np.array([h[1] for h in H]); c = np.array([h[0] for h in H]); tot = ((o - o.mean()) ** 2).sum()
        if tot <= 1e-12:
            return 0.
        ks = [k for k in (0, 1, 2) if (c == k).any()]; between = sum((c == k).sum() * (o[c == k].mean() - o.mean()) ** 2 for k in ks)
        return max(0., between / tot - (len(ks) - 1) / max(1, len(H) - 1))

    @staticmethod
    def lp(e):
        e = e[-OwnEffect.KC:]
        if len(e) < 4:
            return 1.0
        h = len(e) // 2; return float(np.mean(e[:h]) - np.mean(e[h:]))

    def gate(self, act, free):
        """act: chosen combo index per body (tensor); free: bodies that could press now. Returns the act, with presses kept or rested."""
        out = act.clone(); a_ = act.cpu().numpy(); fr = free.cpu().numpy()
        for i in range(self.n):
            if not fr[i]:
                continue
            c = self.combos[int(a_[i])]
            if c[-1] == 0:
                continue
            if self.hold and self.t < self.rest_until[i]:                       # form 2: a chosen rest holds as long as a press would
                out[i] = self.idx[c[:-1] + (0,)]; continue
            self.eff[i] = self.effect(i)
            v = self.lp(self.err[i][1]) + self.eff[i] - self.lp(self.err[i][0])
            p = .5 if self.rng.random() < self.EPS else 1 / (1 + np.exp(-v / self.TEMP))
            if self.rng.random() < p:
                self.kept += 1
            else:
                out[i] = self.idx[c[:-1] + (0,)]; self.dropped += 1
                if self.hold:
                    self.rest_until[i] = self.t + self.LAG
        return out

    def note(self, t, act, free, lack):
        self.t = t + 1
        a_ = act.cpu().numpy(); fr = free.cpu().numpy(); L = lack.cpu().numpy()
        for i in range(self.n):
            if fr[i]:
                self.pend[i].append((t, self.combos[int(a_[i])][-1], L[i]))
            while self.pend[i] and t - self.pend[i][0][0] >= self.LAG:
                t0, k, l0 = self.pend[i].pop(0); o = float(L[i] - l0)
                H = self.hist[i]; same = [h[1] for h in H[-self.K:] if h[0] == k]
                guess = float(np.mean(same)) if same else 0.; self.err[i][int(k != 0)].append((o - guess) ** 2)
                H.append((k, o))
                if len(H) > 4 * self.K:
                    del H[:len(H) - 2 * self.K]

    def reset(self, dead):
        for i in np.nonzero(dead.cpu().numpy())[0]:
            self.pend[i] = []


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--being", required=True); ap.add_argument("--eye", type=float, default=1.1); ap.add_argument("--pairs", type=int, default=24)
    ap.add_argument("--beats", type=int, default=4000); ap.add_argument("--seed", type=int, default=9901); ap.add_argument("--flip", type=int, default=0)
    ap.add_argument("--motor", default="", choices=["", "chain", "own"]); ap.add_argument("--motor-src", default=""); ap.add_argument("--script", default="", choices=["", "good", "bad", "none"]); ap.add_argument("--effect", type=int, default=0); ap.add_argument("--hold", type=int, default=0); ap.add_argument("--script-first", default="", choices=["", "good", "bad", "none"])
    a = ap.parse_args(); V2["on"] = True; RoomBody.default_eye = a.eye; RoomBody.default_cues = True; t0 = time.time(); n = 2 * a.pairs; h = a.pairs; assert not 7701 <= a.seed <= 7712
    rows, info = layout(); torch.manual_seed(a.seed)
    B = PairBody(n, rows, drain=1 / 50.0, seed=a.seed, device=DEV, regrow=None); B.c.sensors[2] = Channel("vector", (3,), motion=True); B.good = 2 if a.flip else 1
    O, Mi = being(B, n, a.being); w = B.w; G = Mi.going
    every = torch.ones(n, dtype=torch.bool, device=DEV); w.store[:] = 0.75; place(B, info); O.reset(every); Mi.begin(every); Mi.prev = None; x = O(B.raw())
    defi = lambda x_: 1 - x_[:, [G.ins[2], G.ins[1]]].clamp(0, 1); idx = {tuple(c): i for i, c in enumerate(B.combos)}
    CH = None; AO = None
    if a.motor == "chain":                                                # ATANOR's situated candidate, one cue, per body (the scene-1 organ of this side)
        from atanor_os.emerge.cue_chain import CueChain
        CH = CueChain(B.combos, n, 1, DEV); c0 = torch.zeros(n, dtype=torch.long, device=DEV); Mi.motor_candidate = lambda x_, pick, due, alw: CH.propose(c0, pick, due, alw)
    elif a.motor == "own":                                                # Astra's scene-1 organ, one instance a body (imported at run time)
        sp = importlib.util.spec_from_file_location("motor_src", a.motor_src); mm = importlib.util.module_from_spec(sp); sp.loader.exec_module(mm)
        AO = [mm.MotorProposal(torch.tensor(B.combos, device=DEV), 1) for _ in range(n)]
        Mi.motor_candidate = lambda x_, pick, due, alw: torch.cat([q.propose(pick[i:i + 1], defi(x_)[i:i + 1], due[i:i + 1], alw) for i, q in enumerate(AO)])
    SC = dict(good=idx[(0, 0, B.good)], bad=idx[(0, 0, 3 - B.good)], none=idx[(0, 0, 0)]); S_ = SC.get(a.script); S1 = SC.get(a.script_first); first_ = torch.arange(n, device=DEV) < h
    OE = OwnEffect(n, B.combos, a.seed) if a.effect else None                # DV2: own effect in the choice (founder's bedrock)
    if OE is not None:
        OE.hold = bool(a.hold)                                                # DV2 form 2: a chosen rest lasts as long as a press
    nw = max(1, a.beats // 500); W = torch.zeros(nw, n, 2, dtype=torch.long, device=DEV); deaths = torch.zeros(n, dtype=torch.long, device=DEV); ev = torch.zeros(n, 2, dtype=torch.long, device=DEV); claims = []
    for t in range(a.beats):
        act = Mi.choose(x)
        if OE is not None:
            free_ = (B.busy == 0) & ~B.dead; act = OE.gate(act, free_)
        if S_ is not None:                                                # judge's check only: a scripted hand for the second of each pair, and (--script-first) for the first
            act = torch.where(~first_, torch.full_like(act, S_), act)
        if S1 is not None:
            act = torch.where(first_, torch.full_like(act, S1), act)
        if OE is not None:
            OE.note(t, act, (B.busy == 0) & ~B.dead, defi(x).square().mean(1))
        al = ~B.dead.clone(); B.step(act); x2 = O(B.raw()); died = al & B.dead; deaths += died.long(); pr = B.pressed
        W[min(t // 500, nw - 1), :, 0] += (pr == 1).long(); W[min(t // 500, nw - 1), :, 1] += (pr == 2).long(); ev[:, 0] += B.events[0].long(); ev[:, 1] += B.events[1].long()
        if CH is not None:
            CH.record(c0, act, defi(x).square().mean(1) - defi(x2).square().mean(1), c0, died)
        if AO is not None:
            d_ = defi(x2) - defi(x)
            for i, q in enumerate(AO):
                q.record(act[i:i + 1], d_[i:i + 1], B.dead[i:i + 1].clone())
        Mi.after(x, act, x2, died, B.dead & ~died); x = x2
        if B.dead.any():
            cut_ = B.dead.clone()
            if OE is not None:
                OE.reset(cut_)
            dd_ = rebirth(B, O, Mi, info); B.busy[cut_] = 0; B.rise_in[cut_] = -1; B.fall_in[cut_] = -1; x = reread(B, O, x, dd_)
        if (t + 1) % 500 == 0 and CH is not None:                         # what the organ holds: a hand's worth over rest, per body (hand components are the last three: rest, first, second)
            A_ = CH.A[:, 0]; claims.append(torch.stack([A_[:, -2] - A_[:, -3], A_[:, -1] - A_[:, -3]], 1).cpu().numpy().round(5).tolist())
        if (t + 1) % 1000 == 0:
            G.learn()
            with torch.enable_grad():
                Mi.wo.learn(n=max(1, 2500 // max(1, getattr(Mi.wo, "per_call", 1))))
    Wn = W.cpu().numpy(); late = Wn[nw * 2 // 3:].sum(0); g = B.good - 1; tot = late.sum(1)
    share_good = np.where(tot > 0, late[:, g] / np.maximum(tot, 1), np.nan); one_sided = np.where(tot >= 10, np.maximum(late[:, 0], late[:, 1]) / np.maximum(tot, 1), np.nan)
    half = lambda v, k: v[:h] if k == 0 else v[h:]; nm = lambda v: round(float(np.nanmean(v)), 3) if np.isfinite(v).any() else None
    r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md DV1", being=a.being, motor=a.motor, script_second=a.script, script_first=a.script_first, seed=a.seed, flip=a.flip, pairs=h, beats=a.beats, good_hand=B.good, seconds=round(time.time() - t0))
    for k, name in ((0, "causal"), (1, "anyway")):
        sg = half(share_good, k); os_ = half(one_sided, k); tl = half(tot, k)
        r[name] = dict(deaths=int(half(deaths.cpu().numpy(), k).sum()), rises=int(half(ev.cpu().numpy(), k)[:, 0].sum()), falls=int(half(ev.cpu().numpy(), k)[:, 1].sum()), presses_last_third_median=float(np.median(tl)),
                       share_of_the_causal_hand_last_third_mean=nm(sg), bodies_at_or_over_80pct_causal_hand=int(np.nansum(sg >= 0.8)), bodies_one_sided_80pct_either_hand=int(np.nansum(os_ >= 0.8)), bodies_with_10_presses=int((tl >= 10).sum()),
                       each_body_share=[None if not np.isfinite(v) else round(float(v), 2) for v in sg], presses_by_500=[[int(Wn[j, half(np.arange(n), k)].sum())] for j in range(nw)])
    if claims:
        C = np.array(claims[-1]); cg = C[:h, g]; scale = float(np.median(cg)); best_y = C[h:].max(1)
        r["claim"] = dict(causal_hand_worth_over_rest_median_in_causal=round(scale, 5), other_hand_worth_over_rest_median_in_causal=round(float(np.median(C[:h, 1 - g])), 5),
                          best_hand_worth_over_rest_median_in_anyway=round(float(np.median(best_y)), 5), anyway_bodies_claiming_over_half_the_causal_scale=int((best_y > 0.5 * scale).sum()) if scale > 0 else None,
                          causal_bodies_claiming_the_causal_hand_over_the_other=int((C[:h, g] > C[:h, 1 - g]).sum()), by_500_median=[[round(float(np.median(np.array(c)[:h, g])), 5), round(float(np.median(np.array(c)[h:].max(1))), 5)] for c in claims])
    if OE is not None:
        r["own_effect"] = dict(causal_median=round(float(np.median(OE.eff[:h])), 4), anyway_median=round(float(np.median(OE.eff[h:])), 4), presses_kept=OE.kept, presses_rested=OE.dropped)
    print(json.dumps({k: v for k, v in r.items() if k not in ("causal", "anyway")} | {k: {q: v[q] for q in v if q not in ("each_body_share", "presses_by_500")} for k, v in r.items() if k in ("causal", "anyway")}), flush=True)
    json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
