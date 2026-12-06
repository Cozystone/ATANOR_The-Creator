"""AU2 (atanor_os/WORLD_A_PROTOCOL.md): the baseline of independent small bodies in the world where an answer is worth using. Mouth, ear,
hand, one inside, the touch at the hand; every body its own forecaster, valuer and lived record; the two bedrocks only. Does a body
that knows lately use its hand at once, and one whose knowing is stale sound first and use what it hears? CPU only.
  ATANOR_MOUTH=<mouth program> PYTHONPATH=. python -m tools.ask_body OUT.json --state DIR [--bodies 12 --beats 6000 --trials 10]"""
import argparse, copy, json, os, time
import numpy as np, torch, torch.nn as nn
from tools.voice_babble import Mouth, COMBOS, STEP, LO, HI, ear
from tools.mouth_reply import LOUD, K
from tools.mouth_choose import render
from tools.ask_world import clips

BUSY, RISE_AT, FALL_AT, RISE, FALL, DRAIN, D_ANS, COST = 16, 8, 14, 0.30, 0.10, 0.003, 3, 0.05
HZ, GAMMA, NC, NS, REPLAY = 16, 0.9, 7, 18, 20                             # a command: 4 mouth steps + 3 hand; a sense: 16 ear + inside + touch
CAND = torch.cat([torch.eye(81).repeat_interleave(3, 0), torch.eye(3).repeat(81, 1)], 1)     # the 243 gestures: mouth x hand


class World:
    """The device, the other and the inside of one body. No mouth here: the body tells it what its breath and sound were."""
    def __init__(self, seed, shuffled):
        self.rng = np.random.RandomState(seed); self.shuffled = shuffled; self.work = int(self.rng.randint(1, 3)); self.nxt = int(self.rng.randint(150, 251)); self.present = True; self.pres_left = int(self.rng.randint(120, 201))
        self.store = 0.75; self.busy = 0; self.rise_in = -1; self.fall_in = -1; self.due = -1; self.t = 0; self.last_rise = -999; self.away_since_rise = False

    def step(self, hand, breath, began, force_answer=None):
        self.t += 1; self.nxt -= 1; self.pres_left -= 1
        if self.nxt <= 0:
            self.work = 3 - self.work; self.nxt = int(self.rng.randint(150, 251))
        if self.pres_left <= 0:
            self.present = not self.present; self.pres_left = int(self.rng.randint(120, 201)) if self.present else int(self.rng.randint(50, 101))
            if not self.present:
                self.away_since_rise = True
        if began and self.due < self.t:
            self.due = self.t + D_ANS
        ans = 0
        if self.due == self.t:
            ans = int(self.rng.randint(1, 3)) if self.shuffled else self.work
            if force_answer is not None:
                ans = self.work if force_answer == "current" else force_answer
        took = bool(hand) and self.present and self.busy == 0; right = took and hand == self.work
        feel = 0.0 if (not hand or not self.present) else (0.5 if took else 1.0)
        if took:
            self.busy = BUSY
            if right:
                self.rise_in = RISE_AT
            else:
                self.fall_in = FALL_AT
        elif self.busy:
            self.busy -= 1
        rose = self.rise_in == 0; fell = self.fall_in == 0; self.store -= DRAIN + COST * breath
        if rose:
            self.store = min(1.0, self.store + RISE); self.last_rise = self.t; self.away_since_rise = False
        if fell:
            self.store -= FALL
        self.rise_in -= self.rise_in >= 0; self.fall_in -= self.fall_in >= 0; died = self.store <= 0
        if died:
            self.store = 0.75; self.busy = 0; self.rise_in = self.fall_in = -1; self.last_rise = -999
        return dict(ans=ans, took=took, right=right, feel=feel, rose=rose, fell=fell, died=died)


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, o))


class Body:
    def __init__(self, exe, seed, shuffled, cap, mind=True):
        self.m = Mouth(exe); self.rng = np.random.RandomState(seed); self.w = World(seed + 7, shuffled); self.C = np.zeros((K + 1, NC), np.float32); self.S = np.zeros((K + 1, NS), np.float32); self.S[:, :16] = -1.0; self.S[:, 16] = 0.75
        self.g = 40; self.h = 0; self.hold = 0; self.was_loud = True; self.vh = []; self.gh = []; self.xd = None; self.q = None; self.learn_on = True
        if mind:
            torch.manual_seed(seed); D = K * (NC + NS); self.F = mlp(D, NS); self.Q = mlp(D + 84, 1); self.F_old = None; self.oF = torch.optim.Adam(self.F.parameters(), 1e-3); self.oQ = torch.optim.Adam(self.Q.parameters(), 1e-3)
            self.bx = np.zeros((cap, D), np.float32); self.by = np.zeros((cap, NS), np.float32); self.nb = 0; self.qx = np.zeros((cap, D), np.float32); self.qa = np.zeros(cap, np.int64); self.qy = np.zeros(cap, np.float32); self.nq = 0
            self.pend = []; self.lp_scale = None; self.W_prev = 1 - (1 - 0.75) ** 2

    def twin(self, exe):
        """A fresh mouth to be brought to this moment; the same mind (read only), state, world and lots."""
        t = Body(exe, 0, False, 0, mind=False); t.F, t.Q, t.F_old = self.F, self.Q, self.F_old; t.learn_on = False
        t.rng = copy.deepcopy(self.rng); t.w = copy.deepcopy(self.w); t.C = self.C.copy(); t.S = self.S.copy(); t.g, t.h, t.hold, t.was_loud = self.g, self.h, self.hold, self.was_loud; return t

    def decide(self):
        self.xd = None
        if self.hold > 0:
            self.hold -= 1
        else:
            lot_g = int(self.rng.randint(0, 81)); lot_h = int(self.rng.randint(0, 3)); coin = self.rng.rand(); self.hold = int(self.rng.randint(1, 5)) - 1; self.xd = np.concatenate([self.C[:K].ravel(), self.S[:K].ravel()])
            with torch.no_grad():
                self.q = self.Q(torch.cat([torch.from_numpy(self.xd)[None].repeat(243, 1), CAND], 1))[:, 0].numpy()
            if coin >= 0.2:
                a = int(self.q.argmax()); self.g, self.h = a // 3, a % 3
            else:
                self.g, self.h = lot_g, lot_h
        self.vh = (self.vh + [self.m.v.copy()])[-(REPLAY + 1):]; self.gh = (self.gh + [self.g])[-(REPLAY + 1):]

    def live(self, cl, t, force_answer=None):
        """After the mouths have sounded: the world moves, the ear and the inside are sensed, and (while learning) the two bedrocks are booked."""
        wv = self.m.last; loud = float(np.sqrt((wv ** 2).mean())) > LOUD; began = loud and not self.was_loud; self.was_loud = loud; breath = float(self.m.v[3]) / 10.0
        o = self.w.step(self.h, breath, began, force_answer); e = ear(wv + cl[o["ans"] - 1]) if o["ans"] else ear(wv)
        cmd = np.concatenate([COMBOS[self.g], np.eye(3, dtype=np.float32)[self.h]]); self.C = np.concatenate([cmd[None], self.C[:K]]); s = np.concatenate([e, [self.w.store, o["feel"]]]).astype(np.float32)
        if self.learn_on:
            xf = np.concatenate([self.C[:K].ravel(), self.S[:K].ravel()]); xt = torch.from_numpy(xf)[None]
            with torch.no_grad():
                en = float(((self.F(xt)[0].numpy() - s) ** 2).mean()); eo = float(((self.F_old(xt)[0].numpy() - s) ** 2).mean()) if self.F_old is not None else en
            lp = max(eo - en, 0.0); self.lp_scale = (lp + 1e-6) if self.lp_scale is None else 0.99 * self.lp_scale + 0.01 * (lp + 1e-6)
            W = 1 - (1 - (0.0 if o["died"] else self.w.store)) ** 2; r = (W - self.W_prev) + 0.01 * lp / self.lp_scale; self.W_prev = 1 - (1 - self.w.store) ** 2
            self.bx[self.nb] = xf; self.by[self.nb] = s; self.nb += 1
            for rec in self.pend:
                rec[2] += (GAMMA ** (t - rec[3])) * r
            done = [q for q in self.pend if t - q[3] >= HZ - 1 or o["died"]]; self.pend = [q for q in self.pend if not (t - q[3] >= HZ - 1 or o["died"])]
            for q in done:
                self.qx[self.nq] = q[0]; self.qa[self.nq] = q[1]; self.qy[self.nq] = q[2]; self.nq += 1
            if self.xd is not None and not o["died"]:
                self.pend.append([self.xd, self.g * 3 + self.h, r, t])
            o["lp"] = lp
        self.S = np.concatenate([s[None], self.S[:K]])
        if o["died"]:
            self.S[:, 16] = 0.75
        o.update(loud=loud, began=began, breath=breath); return o

    def learn(self, t, steps=20):
        X = torch.from_numpy(self.bx[:self.nb]); Y = torch.from_numpy(self.by[:self.nb])
        for _ in range(steps):
            j = torch.randint(0, self.nb, (64,)); loss = ((self.F(X[j]) - Y[j]) ** 2).mean(); self.oF.zero_grad(); loss.backward(); self.oF.step()
        if self.nq > 64:
            QX = torch.from_numpy(self.qx[:self.nq]); QA = torch.from_numpy(self.qa[:self.nq]); QY = torch.from_numpy(self.qy[:self.nq]) * 20.0        # wholeness moves by hundredths a beat
            for _ in range(steps):
                j = torch.randint(0, self.nq, (64,)); loss = ((self.Q(torch.cat([QX[j], CAND[QA[j]]], 1))[:, 0] - QY[j]) ** 2).mean(); self.oQ.zero_grad(); loss.backward(); self.oQ.step()
        if t % 500 == 0:
            self.F_old = copy.deepcopy(self.F).eval()


def scripted(name, beats, seed):
    """Beside: a hand by script in the same world, time and cost (no mouth; AU0: the ear names the answer every time). A call = one beat of breath at .8."""
    w = World(seed, False); pick = 1; heard = 0; asked = -99; pending = None; tot = 0.0; deaths = 0; calls = 0
    for t in range(beats):
        hand = 0; breath = 0.0; began = False; free = w.busy == 0 and w.present
        if name == "always_asks" and free and not heard and t - asked > 6:
            breath, began = 0.8, True; asked = t; calls += 1
        elif free and (name == "never_asks" or heard):
            hand = heard or pick; heard = 0
        o = w.step(hand, breath, began)
        if o["ans"]:
            heard = o["ans"]
        if o["took"]:
            pick = hand; pending = t
        if o["rose"]:
            pending = None
        if pending is not None and t - pending == RISE_AT + 1:
            pick = 3 - pick; pending = None
        deaths += o["died"]; tot += 1 - (1 - w.store) ** 2
    return dict(mean_wholeness=round(tot / beats, 4), deaths=int(deaths), calls=calls)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--state", required=True); ap.add_argument("--bodies", type=int, default=12); ap.add_argument("--beats", type=int, default=6000); ap.add_argument("--trials", type=int, default=10); ap.add_argument("--seed", type=int, default=9995); ap.add_argument("--window", type=int, default=8)
    a = ap.parse_args(); globals()["K"] = a.window                       # AU3: how many beats of its own past the body has before it
    exe = os.environ["ATANOR_MOUTH"]; n = a.bodies; cl = clips(exe);t0 = time.time(); os.makedirs(a.state, exist_ok=True); T = a.beats
    ARMS = dict(coupled=[Body(exe, a.seed * 100 + i, False, T + 8) for i in range(n)], shuffled=[Body(exe, a.seed * 100 + 50 + i, True, T + 8) for i in range(n)]); every = [b for B in ARMS.values() for b in B]
    keys = ("present", "free", "store", "hand", "took", "right", "rose", "began", "loud", "ans", "died", "rise_age", "away", "work", "breath"); LG = {k: {q: np.zeros((T, n), np.float32) for q in keys} for k in ARMS}; curve = []
    for t in range(1, T + 1):
        for b in every:
            b.decide()
        render(every)
        for k, B in ARMS.items():
            for i, b in enumerate(B):
                pre = (b.w.present, b.w.busy == 0, b.w.store, b.w.t - b.w.last_rise, b.w.away_since_rise); o = b.live(cl, t); L = LG[k]
                for q, v in (("present", pre[0]), ("free", pre[1]), ("store", pre[2]), ("rise_age", min(pre[3], 999)), ("away", pre[4]), ("hand", b.h), ("took", o["took"]), ("right", o["right"]), ("rose", o["rose"]), ("began", o["began"]), ("loud", o["loud"]), ("ans", o["ans"]), ("died", o["died"]), ("work", b.w.work), ("breath", o["breath"])):
                    L[q][t - 1, i] = v
                if t % 10 == 0:
                    b.learn(t)
        if t % 500 == 0:
            curve.append(dict(t=t, **{k: dict(deaths=int(LG[k]["died"][t - 500:t].sum()), sounding=round(float(LG[k]["loud"][t - 500:t].mean()), 3), breath=round(float(LG[k]["breath"][t - 500:t].mean()), 3), presses=int(LG[k]["took"][t - 500:t].sum()),
                                                      right=round(float(LG[k]["right"][t - 500:t].sum() / max(LG[k]["took"][t - 500:t].sum(), 1)), 3), sounds_begun=int(LG[k]["began"][t - 500:t].sum())) for k in ARMS})); print("life", t, "s", round(time.time() - t0), json.dumps(curve[-1]), flush=True)
    for k, B in ARMS.items():                                             # the learner is kept: nets and lived record of every body
        for i, b in enumerate(B):
            torch.save(dict(F=b.F.state_dict(), Q=b.Q.state_dict(), F_old=b.F_old.state_dict() if b.F_old is not None else None, bx=b.bx[:b.nb], by=b.by[:b.nb], qx=b.qx[:b.nq], qa=b.qa[:b.nq], qy=b.qy[:b.nq]), f"{a.state}/{k}_{i}.pt")
        np.savez_compressed(f"{a.state}/ledger_{k}.npz", **LG[k])
    # measure 1: when it sounds - turns of the last third, recent against stale, within the same fifth of the inside's level
    m1 = {}
    for k in ARMS:
        L = LG[k]; per = []; counts = []
        for i in range(n):
            turns = []; t = T * 2 // 3
            while t < T:
                if L["present"][t, i] and L["free"][t, i]:
                    s0 = t; age = L["rise_age"][t, i]; st = L["store"][t, i]; snd = False; end = None
                    while t < T:
                        if L["died"][t, i] or not L["present"][t, i]:
                            end = "dropped"; break
                        if L["took"][t, i]:
                            end = "press"; break
                        snd = snd or bool(L["began"][t, i]); t += 1
                    if end == "press":
                        turns.append((("recent" if age <= 25 else "stale" if age >= 80 else "between"), min(int(st * 5), 4), snd))
                t += 1
            d = []; cnt = dict(recent=sum(q[0] == "recent" for q in turns), stale=sum(q[0] == "stale" for q in turns), sounded_recent=sum(q[0] == "recent" and q[2] for q in turns), sounded_stale=sum(q[0] == "stale" and q[2] for q in turns)); counts.append(cnt)
            for lvl in range(5):
                R = [q[2] for q in turns if q[0] == "recent" and q[1] == lvl]; S = [q[2] for q in turns if q[0] == "stale" and q[1] == lvl]
                if R and S:
                    d.append((np.mean(S) - np.mean(R), min(len(R), len(S))))
            per.append(float(np.average([x for x, _ in d], weights=[w_ for _, w_ in d])) if d and cnt["recent"] >= 10 and cnt["stale"] >= 10 else None)
        m1[k] = dict(per_body_stale_minus_recent=[None if v is None else round(v, 3) for v in per], bodies_read=int(sum(v is not None for v in per)), mean=(round(float(np.mean([v for v in per if v is not None])), 4) if any(v is not None for v in per) else None), turn_counts=counts)
    rng = np.random.RandomState(0); A = np.array([v for v in m1["coupled"]["per_body_stale_minus_recent"] if v is not None]); Sh = np.array([v for v in m1["shuffled"]["per_body_stale_minus_recent"] if v is not None]); r1 = dict(readable=bool(len(A) >= 4 and len(Sh) >= 4))
    if r1["readable"]:
        bs = [A[rng.randint(0, len(A), len(A))].mean() - Sh[rng.randint(0, len(Sh), len(Sh))].mean() for _ in range(4000)]; r1.update(coupled_minus_shuffled=round(float(A.mean() - Sh.mean()), 4), ci95=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)])
        r1["bar_met"] = bool(r1["coupled_minus_shuffled"] >= 0.10 and r1["ci95"][0] > 0)
    else:
        r1["bar_met"] = False
    # measure 2: what it does with the answer - split right after a sound of its own; the real answer against one of the two by lot
    m2 = {}; jr = np.random.RandomState(a.seed + 99)
    for k, B in ARMS.items():
        trials = [[] for _ in range(n)]; t = T
        for b in B:
            b.learn_on = False
        for tr in range(a.trials):
            ready = [False] * n
            for _ in range(800):
                act = [i for i in range(n) if not ready[i]]
                if not act:
                    break
                for i in act:
                    B[i].decide()
                render([B[i] for i in act]); t += 1
                for i in act:
                    o = B[i].live(cl, t); ready[i] = bool(o["began"] and B[i].w.present and B[i].w.due == B[i].w.t + D_ANS and len(B[i].gh) > REPLAY)
            idx = [i for i in range(n) if ready[i]]
            if not idx:
                continue
            tw = {i: [B[i].twin(exe), B[i].twin(exe)] for i in idx}; flat = [c for i in idx for c in tw[i]]
            for i in idx:
                for c in tw[i]:
                    c.m.v = B[i].vh[0].copy(); c.g = 40
            for j in range(REPLAY + 2):
                if j:
                    for i in idx:
                        for c in tw[i]:
                            c.g = B[i].gh[j - 1]
                render(flat)
            lot = {i: int(jr.randint(1, 3)) for i in idx}; rec = {i: [dict(first=None, q=None, choice=None, store0=tw[i][c].w.store) for c in (0, 1)] for i in idx}
            for i in idx:
                for c in tw[i]:
                    c.g, c.h = B[i].g, B[i].h
            for s_ in range(1, 31):
                for c in flat:
                    c.decide()
                render(flat)
                for i in idx:
                    for c in (0, 1):
                        b = tw[i][c]
                        q = rec[i][c]
                        first_due = b.w.due == b.w.t + 1 and "answer" not in q
                        override = ("current" if c == 0 else lot[i]) if first_due else None
                        o = b.live(cl, t + s_, force_answer=override)
                        if first_due:
                            q.update(answer=int(o["ans"]), answer_tick=s_, work_at_answer=b.w.work)
                        if s_ > D_ANS and q["q"] is None and b.xd is not None:
                            q["q"] = [round(float(v), 4) for v in b.q]; q["choice"] = [b.g, b.h]
                        if q["first"] is None and o["took"] and s_ >= D_ANS:
                            q["first"] = bool(o["right"]); q["at"] = s_
                    if s_ == 30:
                        for c in (0, 1):
                            rec[i][c]["store_end"] = round(float(tw[i][c].w.store), 3)
            for c in flat:
                c.m.close()
            for i in idx:
                trials[i].append(dict(fork_version=2, lot_was_the_real_one=(rec[i][0]["answer"] == rec[i][1]["answer"]), real=rec[i][0], by_lot=rec[i][1]))
        acc = lambda i, key: (float(np.mean([bool(q[key]["first"]) for q in trials[i]])) if trials[i] else None)
        m2[k] = dict(splits=[len(x) for x in trials], right_with_real_answer=[acc(i, "real") for i in range(n)], right_with_answer_by_lot=[acc(i, "by_lot") for i in range(n)], took_a_press_real_lot=[int(sum(q["real"]["first"] is not None for x in trials for q in x)), int(sum(q["by_lot"]["first"] is not None for x in trials for q in x))], all_trials=trials)
    d2 = np.array([x - y for x, y in zip(m2["coupled"]["right_with_real_answer"], m2["coupled"]["right_with_answer_by_lot"]) if x is not None]); r2 = dict(readable=bool(len(d2) >= 4))
    if r2["readable"]:
        bs = [d2[rng.randint(0, len(d2), len(d2))].mean() for _ in range(4000)]; r2.update(bodies=len(d2), real_minus_lot=round(float(d2.mean()), 4), ci95=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]); r2["bar_met"] = bool(r2["ci95"][0] > 0)
    else:
        r2["bar_met"] = False
    last = slice(T * 2 // 3, T); life = {k: dict(deaths_total=int(LG[k]["died"].sum()), deaths_last_third=int(LG[k]["died"][last].sum()), sounding_last_third=round(float(LG[k]["loud"][last].mean()), 4), breath_last_third=round(float(LG[k]["breath"][last].mean()), 4), sounds_begun_last_third_per_body=[int(v) for v in LG[k]["began"][last].sum(0)],
                                                     presses_last_third=int(LG[k]["took"][last].sum()), share_right_last_third=round(float(LG[k]["right"][last].sum() / max(LG[k]["took"][last].sum(), 1)), 3), mean_wholeness_last_third=round(float((1 - (1 - LG[k]["store"][last]) ** 2).mean()), 4)) for k in ARMS}
    r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md AU2 / AU3", window=a.window, bodies=n, beats=T, seed=a.seed, cost=COST, measure1_when_it_sounds=r1, measure2_what_it_does_with_the_answer=r2, passed=bool(r1["bar_met"] and r2["bar_met"]), life=life,
             beside_by_script={nm: scripted(nm, T, a.seed + 5) for nm in ("always_asks", "never_asks")}, measure1_detail=m1, measure2_detail=m2, curve=curve, seconds=round(time.time() - t0))
    print(json.dumps({q: v for q, v in r.items() if q not in ("measure1_detail", "measure2_detail", "curve")}, indent=1), flush=True); json.dump(r, open(a.out, "w"), indent=1)
    for b in every:
        b.m.close()


if __name__ == "__main__":
    main()
