"""TC1 reading (atanor_os/WORLD_A_PROTOCOL.md): which of its own senses would the body's record start from? On the log of one life only;
nothing here is connected to choice. Target at every beat of every body: does a rise of its own lacks happen now. Predictors learned
online per body from the past only, scored on the same beats: G (beats since each hand gesture last began), G+s (plus, for one
nameless sense and one direction of change, beats since it last changed that way while a hand gesture was made), G+s~ (the same with
the times of the changes shifted within the body's life). Every sense is treated alike; no place numbers, no `accepted`, no fault kinds
reach the learner. The sense is picked on beats before --pick and judged after.
  python -m tools.sense_anchor TRACE.npz SENSE.npz OUT.json"""
import argparse, json
import numpy as np

L = 40                                                                    # how far back a start is remembered (beats)


def events(x, hand, pick):
    """[2S, T, n] gesture tag (0 none) where sense s went up (first S rows) / down (last S) by more than half its usual change, while a hand gesture was made."""
    d = np.diff(x.astype(np.float32), axis=0, prepend=x[:1].astype(np.float32)); thr = np.maximum(0.5 * d[:pick].std((0, 1)), 1e-4)
    up = (d > thr).transpose(2, 0, 1); dn = (d < -thr).transpose(2, 0, 1)
    return (np.concatenate([up, dn]) * hand[None]).astype(np.int8)


def run(ev, onset, y, died, lr=0.3, keep=None):
    """ev [M, T, n] tags; onset [T, n] tags; y [T, n]. Returns squared error [M, T, n] summed into ranges later; here the per-beat error as float32 [M, T, n] (or the predictions of model `keep`)."""
    M, T, n = ev.shape; F = 4 * L + 1; w = np.zeros((M, n, F), np.float32); w[:, :, -1] = -3.0
    lg = np.full((n, 2), 10 ** 6); ls = np.full((M, n, 2), 10 ** 6); err = np.zeros((M, T, n), np.float32); P = np.zeros((T, n), np.float32) if keep is not None else None
    mi = np.arange(M)[:, None, None]; bi = np.arange(n)[None, :, None]
    for t in range(T):
        for k in (1, 2):
            lg[:, k - 1] = np.where(onset[t] == k, 0, lg[:, k - 1]); ls[:, :, k - 1] = np.where(ev[:, t] == k, 0, ls[:, :, k - 1])
        okg = lg < L; oks = ls < L                                           # lag 0 = it happens on this very beat
        ig = np.where(okg, lg + np.array([0, L]), 0)[None].repeat(M, 0); isn = np.where(oks, ls + np.array([2 * L, 3 * L]), 0)
        z = w[:, :, -1] + (w[mi, bi, ig] * okg[None]).sum(-1) + (w[mi, bi, isn] * oks).sum(-1); p = 1 / (1 + np.exp(-z)); e = p - y[t][None]
        err[:, t] = e * e
        if P is not None:
            P[t] = p[keep]
        g = (lr * e)[:, :, None]
        np.subtract.at(w, (mi, bi, ig), g * okg[None]); np.subtract.at(w, (mi, bi, isn), g * oks); w[:, :, -1] -= lr * e
        lg += 1; ls += 1; dd = died[t]
        lg[dd] = 10 ** 6; ls[:, dd] = 10 ** 6
    return err if P is None else (err, P)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("trace"); ap.add_argument("sense"); ap.add_argument("out"); ap.add_argument("--pick", type=int, default=3000); ap.add_argument("--chunk", type=int, default=34); a = ap.parse_args()
    z = np.load(a.trace); x = np.load(a.sense)["sense"]; T, n, S = x.shape; Y = int(z["yesterday"]); rng = np.random.default_rng(0)
    hand = z["combos"][z["act"].astype(int)][:, :, 2].astype(np.int8); onset = np.zeros_like(hand); onset[1:] = np.where((hand[1:] != 0) & (hand[1:] != hand[:-1]), hand[1:], 0); onset[0] = hand[0]
    lb, la = z["lack_before"].astype(np.float32), z["lack_after"].astype(np.float32); y = ((lb - la).max(-1) > 0.15).astype(np.float32); died = z["died"]
    agree = float((y.astype(bool) == z["rose"]).mean())
    ev = events(x, hand, a.pick); C = len(ev); sh = np.zeros_like(ev)
    for c in range(C):
        for b in range(n):
            sh[c, :, b] = np.roll(ev[c, :, b], int(rng.integers(200, T - 200)))
    none = np.zeros((1, T, n), np.int8); ub = (z["accepted"].astype(np.int8))[None]
    rg = dict(pick=slice(0, a.pick), held=slice(a.pick, Y), today=slice(Y, T))
    eG = run(none, onset, y, died)[0]; eU = run(ub, onset, y, died)[0]
    gain = lambda e, r: 1 - e[rg[r]].mean(0) / np.maximum(eG[rg[r]].mean(0), 1e-9)       # per body
    real = np.zeros((C, 3, n), np.float32); shuf = np.zeros((C, 3, n), np.float32)
    for i in range(0, C, a.chunk):
        er = run(ev[i:i + a.chunk], onset, y, died); es = run(sh[i:i + a.chunk], onset, y, died)
        for j, r in enumerate(rg):
            real[i:i + a.chunk, j] = np.stack([gain(e, r) for e in er]); shuf[i:i + a.chunk, j] = np.stack([gain(e, r) for e in es])
    name = lambda s: ("bedrock %d" % s if s < 3 else "channel-2 0" if s == 3 else "felt motion %d" % (s - 4) if s < 7 else "skin place %d" % (s - 7) if s < 27 else "head tilt" if s == 27 else "ear band %d" % (s - 28) if s < 44 else "picture patch %d" % (s - 44))
    lab = lambda c: f"{name(c % S)} going {'up' if c < S else 'down'}"
    order = np.argsort(-real[:, 0].mean(1)); best = int(order[0])
    row = lambda G_: {r: dict(gain_mean=round(float(G_[j].mean()), 4), bodies_improved=int((G_[j] > 0).sum())) for j, r in enumerate(rg)}
    often = (ev > 0).mean((1, 2))
    r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md TC1", bodies=n, beats=T, senses=S, candidates=C, target_base_rate=round(float(y.mean()), 4), own_lack_rise_agrees_with_judge_rise=round(agree, 4),
             squared_error_of_gestures_only={k: round(float(eG[v].mean()), 5) for k, v in rg.items()}, picked=dict(candidate=lab(best), share_of_beats_it_fires=round(float(often[best]), 4), real=row(real[best]), times_shifted=row(shuf[best])),
             judge_upper_bound_accepted=row(np.stack([gain(eU, k) for k in rg])), top_by_pick_gain=[dict(candidate=lab(int(c)), fires=round(float(often[c]), 4), real=row(real[c]), times_shifted=row(shuf[c])) for c in order[:8]],
             best_picture_or_motion_candidate=max(({"candidate": lab(int(c)), "pick_gain": round(float(real[c, 0].mean()), 4), "held_gain": round(float(real[c, 1].mean()), 4)} for c in range(C) if (c % S) >= 44 or 4 <= (c % S) < 7), key=lambda d: d["pick_gain"]))
    # how long a false expectation is kept: inside faults, the predicted chance of a rise 8 (yesterday) beats after the j-th give that nothing followed
    _, P = run(ev[best:best + 1], onset, y, died, keep=0); mode = z["judge_mode"].astype(int); acc = z["accepted"].astype(int); rose = z["rose"]; by = {}; normal = []
    for b in range(n):
        j = 0
        for t in range(1, Y - 9):
            if mode[t, b] == 0:
                j = 0
                if acc[t, b] and rose[t + 8, b]:
                    normal.append(P[t + 8, b])
            elif acc[t, b] and not rose[t + 8, b] and not died[t:t + 9, b].any():
                j += 1; by.setdefault(min(j, 10), []).append(P[t + 8, b])
    r["false_expectation_yesterday"] = dict(predicted_chance_8_beats_after_an_answered_give_in_normal_times=round(float(np.mean(normal)), 3) if normal else None,
                                            after_the_jth_unanswered_give_in_a_fault={str(k): [round(float(np.mean(v)), 3), len(v)] for k, v in sorted(by.items())})
    print(json.dumps(r, indent=1)); json.dump(dict(r, all_candidates=[dict(candidate=lab(c), fires=round(float(often[c]), 4), pick=round(float(real[c, 0].mean()), 4), held=round(float(real[c, 1].mean()), 4), today=round(float(real[c, 2].mean()), 4), shifted_held=round(float(shuf[c, 1].mean()), 4)) for c in range(C)]), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
