"""ME1 (atanor_os/WORLD_A_PROTOCOL.md): mouth and ear, the first board. Pairs of babbling bodies (the VO1 mouth). The first of a pair has an
other that answers the sound it actually makes; the second hears those same answers whatever it does (yoked replay). The body gets its
mouth's felt posture and one ear with everything mixed; whose sound it was is in the judge's ledger only. CPU only.
  ATANOR_MOUTH=<mouth program> PYTHONPATH=. python -m tools.mouth_reply check OUT.json
  ATANOR_MOUTH=<mouth program> PYTHONPATH=. python -m tools.mouth_reply life LOG.npz [--pairs 12]
  PYTHONPATH=. python -m tools.mouth_reply read LOG.npz OUT.json"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn
from tools.voice_babble import Mouth, COMBOS, LO, HI, ear, BEAT

LOUD = 0.01; K = 8
STRETCH = [(2400, 3), (1000, 6), (400, 3), (600, 0), (600, 3)]            # (beats, the other's delay; 0 = the other is silent)


def delay_at(t):
    for n_, d in STRETCH:
        if t < n_:
            return d
        t -= n_
    return STRETCH[-1][1]


def answer_clip(exe):
    m = Mouth(exe); v = (LO + HI) / 2; v[3] = 8.0; v[2] = 0.9
    for _ in range(3):
        m.put(v)
    c = m.last.copy() * 0.6; m.close(); return c


class Other:
    """Hears the sound actually made; when it BEGINS and nothing is pending, answers `d` beats later, once."""
    def __init__(self):
        self.was = True; self.due = -1

    def hear(self, t, loud, d):
        on = loud and not self.was; self.was = loud; sched = False
        if on and d and self.due < t:
            self.due = t + d; sched = True
        return on, sched


def check(exe, out):
    clip = answer_clip(exe); rng = np.random.RandomState(3); r = {}
    for name in ("talker", "mute mover"):
        A, Y = Mouth(exe), Mouth(exe); o = Other(); ans = 0; ons = 0; heard_y = []; yoked_loud = 0
        for t in range(240):
            v = LO + rng.rand(4) * (HI - LO); v[3] = (8.0 if (t // 4) % 2 == 0 else 0.0) if name == "talker" else 0.0
            A.put(v); la = float(np.sqrt((A.last ** 2).mean())) > LOUD; on, _ = o.hear(t, la, 3); ons += on; a_now = o.due == t; ans += a_now
            vy = LO + rng.rand(4) * (HI - LO); vy[3] = 8.0 if t % 2 else 0.0; Y.put(vy)              # the yoked twin does something else altogether
            heard_y.append(a_now); yoked_loud += float(np.sqrt((Y.last ** 2).mean())) > LOUD
        A.close(); Y.close(); r[name] = dict(own_sound_begins=int(ons), answers=int(ans), answers_the_yoked_twin_hears=int(sum(heard_y)), yoked_twin_sounding_beats=int(yoked_loud))
    r["clip_rms"] = round(float(np.sqrt((clip ** 2).mean())), 4); r["pass"] = bool(r["talker"]["answers"] > 20 and r["mute mover"]["answers"] == 0 and r["talker"]["answers_the_yoked_twin_hears"] == r["talker"]["answers"])
    print(json.dumps(r, indent=1)); json.dump(dict(protocol="atanor_os/WORLD_A_PROTOCOL.md ME1 check", **r), open(out, "w"), indent=1)


def life(exe, out, pairs, seed):
    T = sum(s[0] for s in STRETCH); n = 2 * pairs; rng = np.random.RandomState(seed); clip = answer_clip(exe); t0 = time.time()
    M = [Mouth(exe) for _ in range(n)]; O = [Other() for _ in range(pairs)]; g = rng.randint(0, 81, n); hold = np.zeros(n, int)
    G = np.zeros((T, n), np.int16); F = np.zeros((T, n, 4), np.float32); E = np.zeros((T, n, 16), np.float32); rms = np.zeros((T, n), np.float32); onset = np.zeros((T, n), bool); answer = np.zeros((T, n), bool); sched = np.zeros((T, n), bool)
    for t in range(T):
        d = delay_at(t); new = hold <= 0; g = np.where(new, rng.randint(0, 81, n), g); hold = np.where(new, rng.randint(1, 5, n), hold) - 1
        for i, m in enumerate(M):
            m.gesture(int(g[i])); w = m.last; rms[t, i] = np.sqrt((w ** 2).mean()); F[t, i] = m.felt(); p = i % pairs
            if i < pairs:
                onset[t, i], sched[t, i] = O[p].hear(t, rms[t, i] > LOUD, d)
            else:
                onset[t, i] = rms[t, i] > LOUD and not (t > 0 and rms[t - 1, i] > LOUD)
            answer[t, i] = O[p].due == t                                   # both of the pair hear the other's answer on this beat (bodies of the first half are met first, so the due beat is set)
            E[t, i] = ear(w + clip) if answer[t, i] else ear(w)
        G[t] = g
        if (t + 1) % 500 == 0:
            print("beat", t + 1, "s", round(time.time() - t0), flush=True)
    for m in M:
        m.close()
    np.savez_compressed(out, gesture=G, felt=F, ear=E, judge_own_rms=rms, judge_own_onset=onset, judge_answer=answer, judge_scheduled=sched, judge_clip_ear=ear(clip), pairs=pairs, seed=seed)


def own(exe, log, out):
    """Judge's ledger: the answered arm's gestures played again without the other - what the ear would have heard of its own voice alone."""
    z = np.load(log); G = z["gesture"].astype(int); pairs = int(z["pairs"]); T = G.shape[0]; M = [Mouth(exe) for _ in range(pairs)]; E0 = np.zeros((T, pairs, 16), np.float32); t0 = time.time()
    for t in range(T):
        for i, m in enumerate(M):
            E0[t, i] = m.gesture(int(G[t, i]))
        if (t + 1) % 1000 == 0:
            print("beat", t + 1, "s", round(time.time() - t0), flush=True)
    for m in M:
        m.close()
    na = ~z["judge_answer"][:, :pairs]; d = np.abs(E0 - z["ear"][:, :pairs]).max(-1); print(json.dumps(dict(largest_difference_on_beats_without_an_answer=float(d[na].max()), mean_difference_on_answer_beats=float(d[~na].mean()))), flush=True)
    np.savez_compressed(out, own_ear=E0)


class Net(nn.Module):
    def __init__(self, d):
        super().__init__(); self.net = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 16))

    def forward(self, x):
        return self.net(x)


def feats(z, kind, rng):
    G, F, E = z["gesture"].astype(int), z["felt"], z["ear"]; T, n = G.shape; C = COMBOS[G]                     # [T, n, 4]
    lag = lambda A, ks: np.concatenate([np.concatenate([np.repeat(A[:1], k, 0), A[:T - k]]) if k else A for k in ks], -1)
    parts = [lag(C, range(K))]
    if "F" in kind:
        parts.append(lag(F, range(K)))
    if "E" in kind:
        Eh = lag(E, range(1, K + 1))
        if "~" in kind:                                                   # the ear's past from another time of the same body
            Eh = np.stack([np.roll(Eh[:, b], int(rng.randint(300, T - 300)), 0) for b in range(n)], 1)
        parts.append(Eh)
    return np.concatenate(parts, -1).astype(np.float32)


def read(log, out, block=50, steps=100, seed=0):
    z = np.load(log); pairs = int(z["pairs"]); E = z["ear"]; T = E.shape[0]; ans = z["judge_answer"]; ons = z["judge_own_onset"]; sch = z["judge_scheduled"]; ce = z["judge_clip_ear"]; top = np.argsort(-ce)[:4]
    arms = dict(answered=slice(0, pairs), yoked=slice(pairs, 2 * pairs)); kinds = ["C", "C+E", "C+F", "C+F+E", "C+E~"]; P = {}; rng = np.random.RandomState(seed)
    for arm, sl in arms.items():
        for kind in kinds:
            torch.manual_seed(seed); X = feats(z, kind, rng)[:, sl]; Y = E[:, sl]; net = Net(X.shape[-1]); opt = torch.optim.Adam(net.parameters(), 1e-3); pred = np.zeros_like(Y); pred[:block] = Y[:block].mean((0, 1))
            for b0 in range(block, T, block):
                Xp = torch.from_numpy(X[:b0].reshape(-1, X.shape[-1])); Yp = torch.from_numpy(Y[:b0].reshape(-1, 16))
                for _ in range(steps):
                    i = torch.randint(0, len(Xp), (64,)); loss = ((net(Xp[i]) - Yp[i]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    pred[b0:b0 + block] = net(torch.from_numpy(X[b0:b0 + block].reshape(-1, X.shape[-1]))).numpy().reshape(Y[b0:b0 + block].shape)
            P[(arm, kind)] = pred; print(arm, kind, "done", flush=True)
    like = lambda A: A[..., top].mean(-1)                                  # "answer-likeness": loudness in the four bands where the other's sound is loudest
    held = slice(1200, 2400); r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md ME1", pairs=pairs, beats=T, block=block, held=[1200, 2400])
    for arm, sl in arms.items():
        a_ = ans[held, sl]; o3 = np.zeros_like(ons[:, sl]); o3[3:] = ons[:-3, sl]; o3 = o3[held]; Yh = E[held, sl]; row = dict(answers_in_held=int(a_.sum()), own_sounds_begun_in_held=int(ons[held, sl].sum()),
                                                                                                                         true_answer_likeness_at_answers_minus_elsewhere=round(float(like(Yh)[a_].mean() - like(Yh)[~a_].mean()), 4),
                                                                                                                         true_answer_likeness_3_after_own_sound_begins_minus_elsewhere=round(float(like(Yh)[o3].mean() - like(Yh)[~o3].mean()), 4))
        for kind in kinds:
            Ph = P[(arm, kind)][held]; se = ((Ph - Yh) ** 2).mean(-1)
            row[kind] = dict(error_all_beats=round(float(se.mean()), 5), error_at_answer_beats=round(float(se[a_].mean()), 5), per_body_error_at_answers=[round(float(se[:, b][a_[:, b]].mean()), 5) for b in range(pairs)],
                             forecast_answer_likeness_at_answers_minus_elsewhere=round(float(like(Ph)[a_].mean() - like(Ph)[~a_].mean()), 4), forecast_answer_likeness_3_after_own_sound_begins_minus_elsewhere=round(float(like(Ph)[o3].mean() - like(Ph)[~o3].mean()), 4))
        r[arm] = row
    A = r["answered"]; cut = lambda k: round(1 - A[k]["error_at_answer_beats"] / A["C"]["error_at_answer_beats"], 3)
    r["judged"] = dict(a_ear_cuts_error_at_answers_vs_commands=cut("C+E"), a_shifted_ear=cut("C+E~"), a_bodies_improved=int(sum(x < y for x, y in zip(A["C+E"]["per_body_error_at_answers"], A["C"]["per_body_error_at_answers"]))),
                       b_yoked_expectation_over_answered=round(r["yoked"]["C+E"]["forecast_answer_likeness_3_after_own_sound_begins_minus_elsewhere"] / max(A["C+E"]["forecast_answer_likeness_3_after_own_sound_begins_minus_elsewhere"], 1e-6), 3),
                       ear_adds_to_posture=round(1 - A["C+F+E"]["error_at_answer_beats"] / A["C+F"]["error_at_answer_beats"], 3))
    r["judged"]["a_met"] = bool(r["judged"]["a_ear_cuts_error_at_answers_vs_commands"] >= 0.2 and r["judged"]["a_shifted_ear"] < 0.05); r["judged"]["b_met"] = bool(r["judged"]["b_yoked_expectation_over_answered"] < 0.2)
    # the time stretches (answered arm, reader C+E): the forecast answer-likeness 3 and 6 beats after its own sound begins, by the count of its own utterances since the stretch began
    Pl = like(P[("answered", "C+E")]); Tl = like(E[:, :pairs]); base = float(Pl[1200:2400].mean()); edges = np.cumsum([s[0] for s in STRETCH]); names = ["delay 6", "delay 3 again", "silent", "answers again"]; tm = {}
    for si, nm in enumerate(names):
        lo, hi = int(edges[si]), int(edges[si + 1]); acc = {}
        for b in range(pairs):
            for j, t in enumerate(np.nonzero(ons[lo:hi - 7, b])[0][:60]):
                q = acc.setdefault(min(j // 5, 7), [[], [], [], []]); q[0].append(Pl[lo + t + 3, b] - base); q[1].append(Pl[lo + t + 6, b] - base); q[2].append(Tl[lo + t + 3, b] - base); q[3].append(Tl[lo + t + 6, b] - base)
        tm[nm] = {f"utterances {5 * k + 1}-{5 * k + 5}" + ("+" if k == 7 else ""): dict(n=len(v[0]), forecast_at_3=round(float(np.mean(v[0])), 3), forecast_at_6=round(float(np.mean(v[1])), 3), heard_at_3=round(float(np.mean(v[2])), 3), heard_at_6=round(float(np.mean(v[3])), 3)) for k, v in sorted(acc.items())}
    r["time_stretches"] = tm
    print(json.dumps({k: v for k, v in r.items() if k not in ("answered", "yoked")}, indent=1))
    for arm in arms:
        print(arm, {k: (v if not isinstance(v, dict) else {q: v[q] for q in v if q != "per_body_error_at_answers"}) for k, v in r[arm].items()})
    json.dump(r, open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["check", "life", "read", "own"]); ap.add_argument("a"); ap.add_argument("b", nargs="?", default=""); ap.add_argument("--pairs", type=int, default=12); ap.add_argument("--seed", type=int, default=9981)
    a = ap.parse_args()
    if a.what == "check":
        check(os.environ["ATANOR_MOUTH"], a.a)
    elif a.what == "life":
        life(os.environ["ATANOR_MOUTH"], a.a, a.pairs, a.seed)
    elif a.what == "own":
        own(os.environ["ATANOR_MOUTH"], a.a, a.b)
    else:
        read(a.a, a.b)
