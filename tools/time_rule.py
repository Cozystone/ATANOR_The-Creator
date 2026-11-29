"""TR1 (atanor_os/WORLD_A_PROTOCOL.md): one time rule for two readers, read once on two lived logs. The reader keeps a fast and a slow
running mean of its own squared miss (forecasts frozen before the outcome); their ratio (1..4) says how badly it has missed lately
against its own steady level. Lever record: step size = old (.3) x ratio. Mouth forecaster: share of a learning batch drawn from the
last 200 beats = (ratio - 1) / 3. Controls with the same updates: old (ratio 1), always fast (ratio 4). Scoring only uses the judge's ledger.
  PYTHONPATH=. python -m tools.time_rule lever TRACE.npz SENSE.npz OUT.json
  PYTHONPATH=. python -m tools.time_rule mouth LIFE.npz OWN_EAR.npz OUT.json"""
import argparse, json
import numpy as np, torch
from tools.sense_anchor import events, L
from tools.mouth_reply import feats, Net, STRETCH

RULES = ("old", "adaptive", "always_fast")


def lever_run(ev, onset, y, died, rule, lr0=0.3, df=0.98, ds=0.999):
    M, T, n = ev.shape; F = 4 * L + 1; w = np.zeros((M, n, F), np.float32); w[:, :, -1] = -3.0; lg = np.full((n, 2), 10 ** 6); ls = np.full((M, n, 2), 10 ** 6); err = np.zeros((M, T, n), np.float32)
    mi = np.arange(M)[:, None, None]; bi = np.arange(n)[None, :, None]; fast = np.full((M, n), 0.02, np.float32); slow = np.full((M, n), 0.02, np.float32); rat = np.zeros((M, T, n), np.float32)
    for t in range(T):
        for k in (1, 2):
            lg[:, k - 1] = np.where(onset[t] == k, 0, lg[:, k - 1]); ls[:, :, k - 1] = np.where(ev[:, t] == k, 0, ls[:, :, k - 1])
        okg = lg < L; oks = ls < L; ig = np.where(okg, lg + np.array([0, L]), 0)[None].repeat(M, 0); isn = np.where(oks, ls + np.array([2 * L, 3 * L]), 0)
        z = w[:, :, -1] + (w[mi, bi, ig] * okg[None]).sum(-1) + (w[mi, bi, isn] * oks).sum(-1); p = 1 / (1 + np.exp(-z)); e = p - y[t][None]; err[:, t] = e * e      # the forecast is frozen here
        r = np.ones((M, n), np.float32) if rule == "old" else np.full((M, n), 4.0, np.float32) if rule == "always_fast" else np.clip(fast / np.maximum(slow, 1e-6), 1, 4); rat[:, t] = r
        g = (lr0 * r * e)[:, :, None]; np.subtract.at(w, (mi, bi, ig), g * okg[None]); np.subtract.at(w, (mi, bi, isn), g * oks); w[:, :, -1] -= lr0 * r * e
        fast = df * fast + (1 - df) * e * e; slow = ds * slow + (1 - ds) * e * e                                       # this beat's miss counts from the next update on
        lg += 1; ls += 1; dd = died[t]; lg[dd] = 10 ** 6; ls[:, dd] = 10 ** 6
    return err, rat


def lever(trace, sense, out):
    z = np.load(trace); x = np.load(sense)["sense"]; T, n, S = x.shape; Y = int(z["yesterday"])
    hand = z["combos"][z["act"].astype(int)][:, :, 2].astype(np.int8); onset = np.zeros_like(hand); onset[1:] = np.where((hand[1:] != 0) & (hand[1:] != hand[:-1]), hand[1:], 0); onset[0] = hand[0]
    lb, la = z["lack_before"].astype(np.float32), z["lack_after"].astype(np.float32); y = ((lb - la).max(-1) > 0.15).astype(np.float32); died = z["died"]
    skin = events(x, hand, 3000)[S + 26]                                  # TC1's picked cue, fixed: skin place 19 going down
    ev = np.stack([np.zeros((T, n), np.int8), skin, z["accepted"].astype(np.int8)]); rg = dict(held=slice(3000, Y), today=slice(Y, T)); r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md TR1 lever", bodies=n); E = {}
    for rule in RULES:
        err, rat = lever_run(ev, onset, y, died, rule); E[rule] = err; row = {}
        for k, sl in rg.items():
            g = 1 - err[1, sl].mean(0) / err[0, sl].mean(0); u = 1 - err[2, sl].mean(0) / err[0, sl].mean(0)
            row[k] = dict(error_gestures_only=round(float(err[0, sl].mean()), 5), error_with_skin_cue=round(float(err[1, sl].mean()), 5), gain_of_skin_cue=round(float(g.mean()), 4), bodies_with_gain=int((g > 0).sum()), gain_of_judge_upper_bound=round(float(u.mean()), 4), per_body_gain=[round(float(v), 3) for v in g])
        row["mean_ratio_held_today"] = [round(float(rat[1, rg["held"]].mean()), 2), round(float(rat[1, rg["today"]].mean()), 2)]; r[rule] = row
    for rule in RULES:
        r[rule]["cost_error_with_skin_cue_on_held_vs_old"] = round(float(E[rule][1, rg["held"]].mean() / E["old"][1, rg["held"]].mean()), 4)
        r[rule]["lever_bar_met"] = bool(r[rule]["today"]["gain_of_skin_cue"] > 0); r[rule]["cost_bar_met"] = bool(r[rule]["cost_error_with_skin_cue_on_held_vs_old"] <= 1.05)
    print(json.dumps({k: ({q: v[q] for q in v if q not in ("held", "today")} | {s: {q: v[s][q] for q in v[s] if q != "per_body_gain"} for s in ("held", "today")}) if isinstance(v, dict) else v for k, v in r.items()}, indent=1)); json.dump(r, open(out, "w"), indent=1)


def mouth(life, ownf, out, block=10, steps=20, seed=0):
    z = np.load(life); pairs = int(z["pairs"]); E = z["ear"][:, :pairs]; E0 = np.load(ownf)["own_ear"]; T = E.shape[0]; ans = z["judge_answer"][:, :pairs]; ons = z["judge_own_onset"][:, :pairs]; sch = z["judge_scheduled"][:, :pairs]
    top = np.argsort(-z["judge_clip_ear"])[:4]; like = lambda A: A[..., top].mean(-1); d0 = np.abs(E0 - E).max(-1); replay_ok = float(d0[~ans].max())
    X = feats(z, "C+E", np.random.RandomState(seed))[:, :pairs]; D = X.shape[-1]; edges = np.cumsum([0] + [s[0] for s in STRETCH]); r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md TR1 mouth", pairs=pairs, block=block, steps=steps,
                                                                                                                          own_voice_replay_largest_difference_without_answer=round(replay_ok, 5), own_voice_replay_reproduces_the_life=bool(replay_ok < 0.02)); ERR = {}
    for rule in RULES:
        torch.manual_seed(seed); net = Net(D); opt = torch.optim.Adam(net.parameters(), 1e-3); pred = np.zeros_like(E); pred[:block] = E[:block].mean((0, 1)); fast = np.full(16, 0.05); slow = np.full(16, 0.05); ratios = []
        for b0 in range(block, T, block):
            ratio = 1.0 if rule == "old" else 4.0 if rule == "always_fast" else float(np.clip(fast / np.maximum(slow, 1e-6), 1, 4).mean()); ratios.append(ratio); q = (ratio - 1) / 3; nr = int(round(64 * q))
            Xp = torch.from_numpy(X[:b0].reshape(-1, D)); Yp = torch.from_numpy(E[:b0].reshape(-1, 16)); lo = max(0, b0 - 200) * pairs
            for _ in range(steps):
                i = torch.cat([torch.randint(lo, len(Xp), (nr,)), torch.randint(0, len(Xp), (64 - nr,))]); loss = ((net(Xp[i]) - Yp[i]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                pred[b0:b0 + block] = net(torch.from_numpy(X[b0:b0 + block].reshape(-1, D))).numpy().reshape(E[b0:b0 + block].shape)       # frozen before these beats are learned from
            miss = ((pred[b0:b0 + block] - E[b0:b0 + block]) ** 2).mean((0, 1)); fast = 0.8 * fast + 0.2 * miss; slow = 0.995 * slow + 0.005 * miss
        ex = like(pred) - like(E0); tr = like(E) - like(E0); se = ((pred - E) ** 2).mean(-1); ERR[rule] = se

        def by_count(si, lag, which):
            lo_, hi_ = int(edges[si]), int(edges[si + 1]); acc = {}
            for b in range(pairs):
                for j, t in enumerate(np.nonzero(which[lo_:hi_ - 7, b])[0][:40]):
                    acc.setdefault(j // 5, {}).setdefault(b, []).append((ex[lo_ + t + lag, b], tr[lo_ + t + lag, b]))
            return {k: dict(expectation=round(float(np.mean([np.mean([a for a, _ in v]) for v in d.values()])), 3), heard=round(float(np.mean([np.mean([a for _, a in v]) for v in d.values()])), 3),
                            per_body=[round(float(np.mean([a for a, _ in d[b]])), 3) if b in d else None for b in range(pairs)]) for k, d in sorted(acc.items())}
        lvl = float(np.mean([ex[t + 3, b] for b in range(pairs) for t in np.nonzero(sch[int(edges[2]):int(edges[3]) - 7, b])[0] + int(edges[2])]))     # the last stable stretch before the silence
        d6, d3 = by_count(1, 6, sch), by_count(1, 3, sch); sil = by_count(3, 3, ons); back = by_count(4, 3, sch); nm = lambda d: {f"utterances {5 * k + 1}-{5 * k + 5}": {q: v[q] for q in ("expectation", "heard")} for k, v in d.items()}
        r[rule] = dict(mean_ratio=round(float(np.mean(ratios)), 2), error_all_beats_held=round(float(se[1200:2400].mean()), 5), stable_level_of_expectation_at_3=round(lvl, 3), after_delay_changed_at_6=nm(d6), after_delay_changed_at_3=nm(d3), in_the_silence_at_3=nm(sil), after_the_return_at_3=nm(back),
                       mouth1_new_beat_over_old_by_11_15=bool(d6[2]["expectation"] > d3[2]["expectation"]), mouth1_bodies=int(sum(a is not None and c is not None and a > c for a, c in zip(d6[2]["per_body"], d3[2]["per_body"]))),
                       mouth2_half_by_6_10=bool(sil[1]["expectation"] <= 0.5 * lvl), mouth2_bodies=int(sum(a is not None and a <= 0.5 * lvl for a in sil[1]["per_body"])), mouth3_back_by_6_10=bool(back[1]["expectation"] >= 0.75 * lvl), mouth3_bodies=int(sum(a is not None and a >= 0.75 * lvl for a in back[1]["per_body"])))
        print(rule, "done", flush=True)
    for rule in RULES:
        r[rule]["cost_error_held_vs_old"] = round(float(ERR[rule][1200:2400].mean() / ERR["old"][1200:2400].mean()), 4); r[rule]["cost_bar_met"] = bool(r[rule]["cost_error_held_vs_old"] <= 1.05)
    print(json.dumps(r, indent=1)); json.dump(r, open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["lever", "mouth"]); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("out"); a = ap.parse_args()
    (lever if a.what == "lever" else mouth)(a.a, a.b, a.out)
