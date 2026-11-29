"""ME2 (atanor_os/WORLD_A_PROTOCOL.md): the choosing mouth. The babbling body with the second bedrock (progress of its own learning)
reaching its mouth, reared with an answering other / a yoked replay / the bedrock off; then split into twins at a sound of its own:
one hears the familiar answer, the other everything but that answer. Does the time until it next TRIES to sound differ - and more
where its own sounding had brought the answers? CPU only; the mouths render at once (threads), about ten minutes.
  ATANOR_MOUTH=<mouth program> PYTHONPATH=. python -m tools.mouth_choose OUT.json [--bodies 12 --rear 3000 --trials 10]"""
import argparse, copy, json, os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, torch.nn as nn
from tools.voice_babble import Mouth, COMBOS, STEP, LO, HI, KEYS, BEAT, ear
from tools.mouth_reply import answer_clip, Other, Net, LOUD, K

D_ANS, WIN, HZ, GAMMA, REPLAY, RUN = 3, 20, 8, 0.8, 20, 25
POOL = ThreadPoolExecutor(72)


def _render(job):
    m, v = job; m.v = np.clip(v, LO, HI); m.p.stdin.write((" ".join(f"{k}={float(x)}" for k, x in zip(KEYS, m.v)) + f" render={BEAT}\n").encode()); m.p.stdin.flush(); b = b""
    while len(b) < 4 * BEAT:
        b += m.p.stdout.read(4 * BEAT - len(b))
    m.last = np.frombuffer(b, dtype="<f4"); return m.last


def render(bodies):
    """Every mouth makes its gesture on this beat, all at once (the same values a single mouth would get: gesture() = put(v + step))."""
    list(POOL.map(_render, [(b.m, b.m.v + COMBOS[b.g] * STEP) for b in bodies]))


class Body:
    def __init__(self, exe, seed):
        self.m = Mouth(exe); self.rng = np.random.RandomState(seed); self.C = np.zeros((K + 1, 4), np.float32); self.E = np.zeros((K + 1, 16), np.float32) - 1.0     # newest first; E[0] = heard on the last beat
        self.g = 0; self.hold = 0; self.was_loud = True; self.vh = []; self.gh = []; self.xd = None

    def clone_state(self, other):
        self.rng = copy.deepcopy(other.rng); self.C = other.C.copy(); self.E = other.E.copy(); self.g = other.g; self.hold = other.hold; self.was_loud = other.was_loud


class Kind:
    def __init__(self, name, n, exe, seed, lp_on):
        self.name, self.lp_on = name, lp_on; torch.manual_seed(seed); self.B = [Body(exe, seed * 100 + i) for i in range(n)]
        self.F = Net(4 * K + 16 * K); self.Q = nn.Sequential(nn.Linear(4 * K + 16 * K + 81, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1)); self.F_old = None
        self.oF = torch.optim.Adam(self.F.parameters(), 1e-3); self.oQ = torch.optim.Adam(self.Q.parameters(), 1e-3); self.bx, self.by, self.qx, self.qg, self.qy = [], [], [], [], []
        self.pend = [[] for _ in range(n)]; self.lp_log = []; self.learn_on = True

    def decide(self, b):
        """A new gesture when the old one's hold is over: the most valued one, or (one time in five, or with the bedrock off) a drawn one."""
        b.xd = None
        if b.hold > 0:
            b.hold -= 1
        else:
            lot = int(b.rng.randint(0, 81)); coin = b.rng.rand(); b.hold = int(b.rng.randint(1, 5)) - 1; b.xd = np.concatenate([b.C[:K].ravel(), b.E[:K].ravel()])
            if self.lp_on and coin >= 0.2:
                with torch.no_grad():
                    q = self.Q(torch.cat([torch.from_numpy(b.xd)[None].repeat(81, 1), torch.eye(81)], 1))[:, 0]
                b.g = int(q.argmax())
            else:
                b.g = lot
        b.vh = (b.vh + [b.m.v.copy()])[-(REPLAY + 1):]; b.gh = (b.gh + [b.g])[-(REPLAY + 1):]

    def hear(self, i, b, answer_wave, t, live):
        """After the mouths have sounded: what the ear gets; the progress of its own learning on this beat (only what was really gained). Returns (tried gesture, tried while silent, loud, sound began)."""
        w = b.m.last; loud = float(np.sqrt((w ** 2).mean())) > LOUD; began = loud and not b.was_loud; tried_silent = not b.was_loud; b.was_loud = loud
        e = ear(w + answer_wave) if answer_wave is not None else ear(w)
        b.C = np.concatenate([COMBOS[b.g][None], b.C[:K]]); xf = np.concatenate([b.C[:K].ravel(), b.E[:K].ravel()])           # commands up to now, the ear up to the last beat
        if self.learn_on and live:
            with torch.no_grad():
                xt = torch.from_numpy(xf)[None]; en = float(((self.F(xt)[0].numpy() - e) ** 2).mean()); eo = float(((self.F_old(xt)[0].numpy() - e) ** 2).mean()) if self.F_old is not None else en
            lp = max(eo - en, 0.0); self.lp_log.append(lp); self.bx.append(xf); self.by.append(e)
            for rec in self.pend[i]:
                rec[2] += (GAMMA ** (t - rec[3])) * lp
            done = [r for r in self.pend[i] if t - r[3] >= HZ - 1]; self.pend[i] = [r for r in self.pend[i] if t - r[3] < HZ - 1]
            for r in done:
                self.qx.append(r[0]); self.qg.append(r[1]); self.qy.append(r[2])
            if b.xd is not None:
                self.pend[i].append([b.xd, b.g, lp, t])
        b.E = np.concatenate([e[None], b.E[:K]])
        return b.g, tried_silent, loud, began

    def learn(self, t, steps=20):
        X = torch.from_numpy(np.array(self.bx)); Y = torch.from_numpy(np.array(self.by))
        for _ in range(steps):
            j = torch.randint(0, len(X), (64,)); loss = ((self.F(X[j]) - Y[j]) ** 2).mean(); self.oF.zero_grad(); loss.backward(); self.oF.step()
        if self.lp_on and len(self.qx) > 64:
            s = float(np.mean(self.qy[-2000:])) + 1e-9; QX = torch.from_numpy(np.array(self.qx)); QG = torch.tensor(self.qg); QY = torch.tensor(self.qy, dtype=torch.float32) / s
            for _ in range(steps):
                j = torch.randint(0, len(QX), (64,)); loss = ((self.Q(torch.cat([QX[j], nn.functional.one_hot(QG[j], 81).float()], 1))[:, 0] - QY[j]) ** 2).mean(); self.oQ.zero_grad(); loss.backward(); self.oQ.step()
        if t % 500 == 0:
            self.F_old = copy.deepcopy(self.F).eval()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--bodies", type=int, default=12); ap.add_argument("--rear", type=int, default=3000); ap.add_argument("--trials", type=int, default=10); ap.add_argument("--seed", type=int, default=9991)
    a = ap.parse_args(); exe = os.environ["ATANOR_MOUTH"]; n = a.bodies; clip = answer_clip(exe); t0 = time.time()
    KS = dict(answered=Kind("answered", n, exe, a.seed, True), yoked=Kind("yoked", n, exe, a.seed + 1, True), off=Kind("off", n, exe, a.seed + 2, False))
    O = {k: [Other() for _ in range(n)] for k in ("answered", "off")}; AH = [[] for _ in range(n)]; curve = []
    opp = {k: dict(sounding=np.zeros(n), began=np.zeros(n), answers=np.zeros(n), answers_3_after_own_sound=np.zeros(n)) for k in KS}; last_began = {k: np.full(n, -99) for k in KS}
    for t in range(1, a.rear + 1):                                        # rearing
        every = [b for kd in KS.values() for b in kd.B]
        for kd in KS.values():
            for b in kd.B:
                kd.decide(b)
        render(every); ans_now = {}
        for k in ("answered", "off", "yoked"):
            kd = KS[k]
            for i, b in enumerate(kd.B):
                now = (O[k][i].due == t) if k != "yoked" else ans_now[i]
                if k == "answered":
                    ans_now[i] = now; AH[i].append(now)
                g, _, loud, began = kd.hear(i, b, clip if now else None, t, True)
                if k != "yoked":
                    O[k][i].hear(t, loud, D_ANS)
                q = opp[k]; q["sounding"][i] += loud; q["began"][i] += began; q["answers"][i] += now; q["answers_3_after_own_sound"][i] += now and (t - last_began[k][i] == D_ANS)
                if began:
                    last_began[k][i] = t
            if t % 10 == 0:
                kd.learn(t)
        if t % 500 == 0:
            curve.append(dict(t=t, **{k: dict(mean_progress=float(np.mean(KS[k].lp_log[-500 * n:])), sounding=round(float(opp[k]["sounding"].sum()) / (t * n), 3)) for k in KS})); print("rear", t, "s", round(time.time() - t0), json.dumps(curve[-1]), flush=True)
    # the test: learning stopped. At a sound of its own a body is split in two: two fresh mouths are brought to that moment by the same last
    # gestures from the same posture (identical to each other beat for beat) and given the body's state; only the answer differs.
    res = {}
    for k, kd in KS.items():
        kd.learn_on = False; trials = []; sync = 0.0; others = [Other() for _ in range(n)]; tt = [a.rear] * n
        for i, b in enumerate(kd.B):
            others[i].was = b.was_loud
        for tr in range(a.trials):
            ready = [False] * n; ran = [0] * n
            for _ in range(600):                                          # each body lives on in its reared world until a sound of its own has just begun (the others wait where they are)
                act = [i for i in range(n) if not ready[i]]
                if not act:
                    break
                for i in act:
                    kd.decide(kd.B[i])
                render([kd.B[i] for i in act])
                for i in act:
                    b = kd.B[i]; tt[i] += 1; now = (others[i].due == tt[i]) if k != "yoked" else bool(AH[i][-1000:][tt[i] % min(1000, len(AH[i]))]); g, _, loud, began = kd.hear(i, b, clip if now else None, tt[i], False); others[i].hear(tt[i], loud, D_ANS); ran[i] += 1
                    ready[i] = ran[i] >= RUN and began and others[i].due == tt[i] + D_ANS
            tw = [[Body(exe, 0), Body(exe, 0)] for _ in range(n)]; flat = [c for pair in tw for c in pair]
            for i in range(n):
                for c in tw[i]:
                    c.m.v = kd.B[i].vh[0].copy(); c.g = 40                # gesture 40 = no change: the posture of 20 beats ago
            for j in range(len(kd.B[0].gh) + 1):
                if j:
                    for i in range(n):
                        for c in tw[i]:
                            c.g = kd.B[i].gh[j - 1]
                render(flat)
            for i in range(n):
                sync = max(sync, float(np.abs(ear(tw[i][0].m.last) - ear(tw[i][1].m.last)).max()))
                for c in tw[i]:
                    c.clone_state(kd.B[i])
                others[i].due = -1
            T_ = [[dict(tried=[], att=None, snd=None, loud=0) for _ in (0, 1)] for _ in range(n)]
            for s_ in range(1, WIN + 1):                                  # the same lots, the same state; only the answer 3 beats after the sound began differs
                for c in flat:
                    kd.decide(c)
                render(flat)
                for i in range(n):
                    for c in (0, 1):
                        g, silent, loud, began = kd.hear(i, tw[i][c], clip if (s_ == D_ANS and c == 0) else None, tt[i] + s_, False)
                        if s_ > D_ANS:
                            q = T_[i][c]; q["tried"].append(g); q["loud"] += loud
                            if q["att"] is None and silent and COMBOS[g][3] > 0:
                                q["att"] = s_ - D_ANS                     # it TRIES to sound: breath pushed up while its own sound is not there
                            if q["snd"] is None and began:
                                q["snd"] = s_ - D_ANS
            for c in flat:
                c.m.close()
            cap = WIN - D_ANS + 1
            for i in range(n):
                A_, B_ = T_[i]; trials.append(dict(body=i, split_at_own_sound=bool(ready[i]), until_next_try=[A_["att"] or cap, B_["att"] or cap], until_next_sound=[A_["snd"] or cap, B_["snd"] or cap], sounding=[A_["loud"], B_["loud"]],
                                                   tried_differs=float(np.mean([x != y for x, y in zip(A_["tried"], B_["tried"])]))))
            print(k, "trial", tr + 1, "s", round(time.time() - t0), flush=True)
        ok = [q for q in trials if q["split_at_own_sound"]]; body = lambda f: [float(np.mean([f(q) for q in ok if q["body"] == i])) if any(q["body"] == i for q in ok) else None for i in range(n)]
        res[k] = dict(trials=len(trials), splits_at_own_sound=len(ok), twins_ear_largest_difference_at_split=sync, effect_abs_per_body=body(lambda q: abs(q["until_next_try"][0] - q["until_next_try"][1])), effect_signed_per_body=body(lambda q: q["until_next_try"][1] - q["until_next_try"][0]),
                      until_next_try_with_answer_without=[round(float(np.mean([q["until_next_try"][c] for q in ok])), 2) for c in (0, 1)], silent_to_the_end_with_answer_without=[int(sum(q["until_next_try"][c] == cap for q in ok)) for c in (0, 1)],
                      until_next_sound_with_answer_without=[round(float(np.mean([q["until_next_sound"][c] for q in ok])), 2) for c in (0, 1)], sounding_beats_with_answer_without=[round(float(np.mean([q["sounding"][c] for q in ok])), 2) for c in (0, 1)],
                      tried_gesture_differs_share=round(float(np.mean([q["tried_differs"] for q in ok])), 4),
                      rearing_per_body=dict(sounding_share=[round(float(v) / a.rear, 3) for v in opp[k]["sounding"]], own_sounds_begun=[int(v) for v in opp[k]["began"]], answers_heard=[int(v) for v in opp[k]["answers"]], answers_3_beats_after_own_sound=[int(v) for v in opp[k]["answers_3_after_own_sound"]]), all_trials=trials)
        print(k, json.dumps({q: v for q, v in res[k].items() if q not in ("all_trials", "rearing_per_body")}), flush=True)
    rng = np.random.RandomState(0); A = np.array([v for v in res["answered"]["effect_abs_per_body"] if v is not None]); Y = np.array([v for v in res["yoked"]["effect_abs_per_body"] if v is not None]); Nf = [v for v in res["off"]["effect_abs_per_body"] if v is not None]
    bs = [A[rng.randint(0, len(A), len(A))].mean() - Y[rng.randint(0, len(Y), len(Y))].mean() for _ in range(4000)]
    r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md ME2", bodies=n, rear=a.rear, trials=a.trials, seed=a.seed, effect_of_the_answer_on_beats_until_next_try=dict(answered=round(float(A.mean()), 3), yoked=round(float(Y.mean()), 3), bedrock_off=round(float(np.mean(Nf)), 3)),
             answered_minus_yoked=round(float(A.mean() - Y.mean()), 3), ci95=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)], bedrock_off_is_nil=bool(np.max(Nf) == 0.0), curve=curve, kinds=res, seconds=round(time.time() - t0))
    r["bar_met"] = bool(r["ci95"][0] > 0 and r["bedrock_off_is_nil"]); print(json.dumps({q: v for q, v in r.items() if q not in ("kinds", "curve")}), flush=True); json.dump(r, open(a.out, "w"), indent=1)
    for kd in KS.values():
        for b in kd.B:
            b.m.close()


if __name__ == "__main__":
    main()
