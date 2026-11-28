"""OB1 (atanor_os/WORLD_A_PROTOCOL.md, SEEN AND LIVED): a showing before the first contact, in the scene-1 body. The lever device with the
whole being; first the device is off, then the body is shown another's presses and what followed (as events the judge hands over - not
through the eye), then the levers are live for the first time, then the wiring is swapped. The organ that takes the showing is Astra's
(one instance a body, imported at run time from --src).
  PYTHONPATH=. python -m tools.lever_watch OUT.json --being DIR --eye 1.1 --arm right --src <observed_outcomes.py> [--flip 1]"""
import argparse, importlib.util, json, time
import numpy as np, torch
from tools.need_fork import place, DEV
from tools.a1_channel import V2
from tools.s4_kin import being, rebirth, reread
from tools.lever_world import LeverBody, layout, BUSY, RISE, FALL
from atanor_os.emerge.room_body import RoomBody
from atanor_os.emerge.body_contract import Channel


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--being", required=True); ap.add_argument("--eye", type=float, default=1.1); ap.add_argument("--src", required=True)
    ap.add_argument("--arm", default="watch", choices=["watch", "right", "wrong", "nogesture", "shuffled"]); ap.add_argument("--bodies", type=int, default=32); ap.add_argument("--seed", type=int, default=9801)
    ap.add_argument("--off", type=int, default=500); ap.add_argument("--live", type=int, default=1500); ap.add_argument("--flip", type=int, default=0)
    a = ap.parse_args(); V2["on"] = True; RoomBody.default_eye = a.eye; RoomBody.default_cues = True; t0 = time.time(); n = a.bodies; assert not 7701 <= a.seed <= 7712
    sp = importlib.util.spec_from_file_location("obs_src", a.src); mm = importlib.util.module_from_spec(sp); sp.loader.exec_module(mm)
    rows, info = layout(); torch.manual_seed(a.seed)
    B = LeverBody(n, rows, drain=1 / 50.0, seed=a.seed, device=DEV, regrow=None); B.c.sensors[2] = Channel("vector", (3,), motion=True)
    O, Mi = being(B, n, a.being); w = B.w; G = Mi.going
    every = torch.ones(n, dtype=torch.bool, device=DEV); w.store[:] = 0.75; place(B, info); O.reset(every); Mi.begin(every); Mi.prev = None
    x = O(B.raw())
    rng = np.random.RandomState(a.seed + 31)                              # the judge's own noise - nothing of the being draws from it
    LOOK = rng.randn(3, 4).astype(np.float32); LOOK /= np.linalg.norm(LOOK, axis=1, keepdims=True)      # how rest / first hand / second hand look (self and other alike)
    SHOW = rng.randn(2, 3).astype(np.float32)                              # how a change of the two lacks shows outwardly
    org = [mm.ObservedOutcomes(3, 4, 3, 2) for _ in range(n)]
    defi = lambda x_: (1 - x_[:, [G.ins[2], G.ins[1]]].clamp(0, 1)).cpu().numpy()
    hand = B.hand.cpu().numpy(); idx = {tuple(c): i for i, c in enumerate(B.combos)}; combos = [tuple(c) for c in B.combos]
    swap_hand = torch.tensor([[idx[(c[0], c[1], h)] for h in range(3)] for c in combos], device=DEV)   # the same legs and neck with another hand
    propose_on = [False]; t_now = [0]; last_read = [None] * n; first_hand = [0] * n

    def cand(x_, pick, due, alw):
        if not propose_on[0] or a.arm == "watch":
            return pick
        d = defi(x_); pk = pick.cpu().numpy(); du = due.cpu().numpy(); out = pick.clone()
        for i in np.nonzero(du)[0]:
            h0 = int(hand[pk[i]]); h1 = int(org[i].propose(h0, d[i], True))
            if not seq[i][0] and t_now[0] >= T_off:                          # OB1b: the last re-choice before the body's first press - what the showing organ rates, what the pick held
                o_ = org[i]; ch_ = o_.seen * (0.25 * o_.agreement); dr_ = o_.own_n > 0; ch_[dr_] = o_.own[dr_]; cs_ = np.square(np.clip(d[i] + ch_, 0, 1)).mean(axis=1)
                last_read[i] = (h0, h1, float(cs_[1]), float(cs_[2]), float(cs_[0]), float(o_.agreement), int(o_.seen_n[1] + o_.seen_n[2]))
            if h1 != h0:
                out[i] = swap_hand[pk[i], h1]
        return out
    if a.arm != "watch":
        Mi.motor_candidate = cand                                          # watch-only installs nothing: the being's path is the old one
    T_off, T_a, T_b = a.off, a.off + a.live, a.off + 2 * a.live
    pend = [None] * n                                                       # an own event in progress: (hand, lacks at its start, beat it closes)
    prev_h = np.zeros(n, int); seq = [[[], []] for _ in range(n)]           # per body: was each accepted lone press the causal one, at first contact / after the swap
    deaths = [0, 0, 0]; taken = np.zeros(n, int); pre_own = None; t = 0; cal_contacts = np.zeros(n, int); gcal = torch.Generator(); gcal.manual_seed(a.seed + 77)
    cbusy = torch.zeros(n, dtype=torch.long, device=DEV); ctime = torch.full((n,), -1, dtype=torch.long, device=DEV); ckind = torch.zeros(n, dtype=torch.bool, device=DEV); cal = [[] for _ in range(n)]; rest_cal = [[] for _ in range(n)]; drain16 = [np.zeros(2, np.float32) for _ in range(n)]
    while t < T_b:
        ph = -1 if t < T_off else (1 if t < T_a else 2)
        good = 0
        if ph > 0:
            B.phase = ph if not a.flip else 3 - ph; good = 1 if B.phase < 2 else 2
        if t == T_off:                                                      # the showing: 8 events a body, then the device goes live
            pre_own = [float(o.report()["experienced"][1:].sum()) for o in org]
            g1 = 1 if not a.flip else 2                                     # the hand that will bring the rise at first contact
            if a.arm in ("right", "wrong", "nogesture", "shuffled"):
                for i in range(n):
                    ev = []
                    for k in range(8):
                        h = 1 + k % 2; rises = (h == g1) != (a.arm == "wrong"); c = rng.randint(2)
                        ch = np.zeros(2, np.float32)
                        if rises:
                            ch[c] = -RISE
                        else:
                            ch[:] = FALL
                        ev.append((0 if a.arm == "nogesture" else h, ch + drain16[i]))
                    if a.arm == "shuffled":
                        p = rng.permutation(8); ev = [(ev[j][0], ev[p[j]][1]) for j in range(8)]
                    for h, ch in ev:
                        taken[i] += bool(org[i].observe(LOOK[h] + rng.normal(0, 0.03, 4).astype(np.float32), ch @ SHOW + rng.normal(0, 0.005, 3).astype(np.float32)))
            propose_on[0] = True
        d_now = defi(x); t_now[0] = t
        act = Mi.choose(x); al = ~B.dead.clone()
        if ph < 0:
            f = RoomBody.step(B, act); hd_ = B.hand[act]; alive_ = ~w.dead      # the calibration device (Astra, third reply): either hand, the same - 8 beats later a rise or a fall by a coin
            press_ = (hd_ != 0) & (cbusy == 0) & alive_; coin_ = (torch.rand(n, generator=gcal) < 0.5).to(DEV)
            ctime = torch.where(press_, torch.full_like(ctime, 8), ctime); ckind = torch.where(press_, coin_, ckind); cbusy = torch.where(press_, torch.full_like(cbusy, BUSY), (cbusy - 1).clamp(min=0))
            now_ = (ctime == 0) & alive_; up_ = now_ & ckind; dn_ = now_ & ~ckind
            if bool(up_.any()):
                low_ = w.store.argmin(1); ix_ = torch.nonzero(up_)[:, 0]; w.store[ix_, low_[ix_]] = (w.store[ix_, low_[ix_]] + RISE).clamp(max=1.0)
            if bool(dn_.any()):
                w.store[dn_] = w.store[dn_] - FALL
            ctime = torch.where(ctime >= 0, ctime - 1, ctime); w.dead |= (w.store <= 0).any(1)
            B.pressed = torch.where(press_, hd_, torch.zeros_like(hd_)); cal_contacts += press_.cpu().numpy()
        else:
            f = B.step(act)
        x2 = O(B.raw()); died = al & B.dead; dnp = died.cpu().numpy(); pr = B.pressed.cpu().numpy(); hn = hand[act.cpu().numpy()]
        deaths[0 if ph < 0 else ph] += int(died.sum())
        for i in range(n):
            if dnp[i]:
                pend[i] = None; prev_h[i] = 0; continue                      # an event open at a death is dropped
            if pend[i] is not None and t >= pend[i][2]:
                h, d0, _ = pend[i]; own = defi_row(x2, i, G) - d0; pend[i] = None
                if ph < 0:
                    org[i].calibrate(h, LOOK[h] + rng.normal(0, 0.03, 4).astype(np.float32), own @ SHOW + rng.normal(0, 0.005, 3).astype(np.float32), own); cal[i].append(own)
                    if h == 0:
                        rest_cal[i].append(own)
                else:
                    org[i].confirm(h, own)
            if pend[i] is None:
                if ph < 0 and pr[i] in (1, 2):                              # an accepted press on the calibration device
                    pend[i] = (int(pr[i]), d_now[i].copy(), t + BUSY)
                elif ph < 0 and hn[i] == 0 and t % 40 == i % 40:             # and the hand at rest, now and then (how rest looks, what draining shows)
                    pend[i] = (0, d_now[i].copy(), t + BUSY)
                elif ph > 0 and pr[i] in (1, 2):                             # live: an accepted lone press opens an event
                    pend[i] = (int(pr[i]), d_now[i].copy(), t + BUSY); first_hand[i] = first_hand[i] or (int(pr[i]) if t < T_a else 0); seq[i][0 if t < T_a else 1].append(bool(pr[i] == good))
            prev_h[i] = hn[i]
        if t == T_off - 1:
            for i in range(n):
                drain16[i] = np.mean(rest_cal[i], 0) if rest_cal[i] else np.zeros(2, np.float32)
        Mi.after(x, act, x2, died, B.dead & ~died); x = x2
        if B.dead.any():
            cut_ = B.dead.clone(); dd_ = rebirth(B, O, Mi, info); B.busy[cut_] = 0; B.rise_in[cut_] = -1; B.fall_in[cut_] = -1; cbusy[cut_] = 0; ctime[cut_] = -1; x = reread(B, O, x, dd_)
        t += 1
        if t % 1000 == 0:
            G.learn()
            with torch.enable_grad():
                Mi.wo.learn(n=max(1, 2500 // max(1, getattr(Mi.wo, "per_call", 1))))

    def four(s):
        s = s[:16]
        for k in range(3, len(s)):
            if all(s[k - 3:k + 1]):
                return k + 1
        return 17
    g1_ = 1 if not a.flip else 2
    first = [s[0][0] for s in seq if s[0]]; fa = [four(s[0]) for s in seq]; fb = [four(s[1]) for s in seq]
    r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md OB1", arm=a.arm, seed=a.seed, flip=a.flip, bodies=n, deaths_off_first_swapped=deaths,
             first_press_right=round(float(np.mean(first)), 3) if first else None, bodies_with_a_press=len(first),
             to_four_first=dict(median=float(np.median(fa)), p90=float(np.percentile(fa, 90)), not_within_16=int(sum(v == 17 for v in fa))),
             to_four_swapped=dict(median=float(np.median(fb)), p90=float(np.percentile(fb, 90)), not_within_16=int(sum(v == 17 for v in fb))),
             presses_first_median=float(np.median([len(s[0]) for s in seq])), presses_swapped_median=float(np.median([len(s[1]) for s in seq])),
             share_right_last_third=[round(float(np.mean([np.mean(s[k][len(s[k]) * 2 // 3:]) for s in seq if len(s[k]) >= 6])), 3) for k in (0, 1)],
             shown_events_taken_mean=round(float(taken.mean()), 2), direct_experience_before_contact_max=max(pre_own) if pre_own else None,
             agreement_mean=round(float(np.mean([o.report()["agreement"] for o in org])), 3), calibration_events_mean=round(float(np.mean([len(c) for c in cal])), 1), calibration_contacts_mean=round(float(cal_contacts.mean()), 1), seconds=round(time.time() - t0))
    assert r["direct_experience_before_contact_max"] == 0, "void: direct experience before the first contact"
    print(json.dumps(r), flush=True); json.dump(dict(r, per_body=[dict(first=s[0][:16], swapped=s[1][:16]) for s in seq], first_read=[dict(read=last_read[i], pressed=first_hand[i], right_hand=g1_) for i in range(n)]), open(a.out, "w"), indent=1)


def defi_row(x_, i, G):
    return (1 - x_[i, [G.ins[2], G.ins[1]]].clamp(0, 1)).cpu().numpy()


if __name__ == "__main__":
    main()
