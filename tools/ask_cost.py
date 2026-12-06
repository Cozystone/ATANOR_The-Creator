"""AU1 (atanor_os/WORLD_A_PROTOCOL.md): is there a cost of sounding at which asking pays only when the body's knowledge is stale?
Scripted, no being, no mouth (AU0: the ear names the answer every time). Matched starts; hand at once against call-then-hand.
  python -m tools.ask_cost OUT.json"""
import json, sys
import numpy as np

BUSY, RISE_AT, FALL_AT, RISE, FALL, DRAIN, D_ANS, H, CALL = 16, 8, 14, 0.30, 0.10, 0.003, 3, 100, 0.8


def one(rng, store, age, ask, shuffled, c, *, score_whole=False):
    # the wiring's own clock: changes every 150-250 beats, at a random point of its interval when the hand result was got
    left = rng.randint(1, rng.randint(150, 251) + 1); work = 1; belief = 1; t_ = age
    while t_ >= left:
        t_ -= left; work = 3 - work; left = rng.randint(150, 251)
    left -= t_; busy = 0; rise_in = fall_in = -1; heard = 0; due = -1; since = 99; total = 0.0; pending = None; first_right = None
    for t in range(H):
        left -= 1
        if left <= 0:
            work = 3 - work; left = rng.randint(150, 251)
        hand = 0
        if ask and t == 0:
            store -= c * CALL; due = D_ANS
        elif ask and t <= D_ANS:
            pass
        elif busy == 0:
            hand = heard if heard else belief; heard = 0
        if t == due:
            heard = rng.randint(1, 3) if shuffled else work
        if hand:
            if first_right is None:
                first_right = hand == work
            busy = BUSY; belief = hand; pending = t
            if hand == work:
                rise_in = RISE_AT
            else:
                fall_in = FALL_AT
        elif busy:
            busy -= 1
        store -= DRAIN
        if rise_in == 0:
            store = min(1.0, store + RISE); pending = None
        if fall_in == 0:
            store -= FALL
        rise_in -= rise_in >= 0; fall_in -= fall_in >= 0
        if pending is not None and t - pending == RISE_AT and rise_in != -1 and False:
            pass
        if pending is not None and t - pending == RISE_AT + 1:      # the press brought no rise: shift
            belief = 3 - belief; pending = None
        store = max(store, 0.0); total += (1 - (1 - store) ** 2) if score_whole else store
    return total / H, bool(first_right)


def main():
    rng = np.random.RandomState(9994); N = 20000; r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md AU1", starts_a_cell=N, horizon=H, cells={})
    for c in (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30):
        for store in (0.4, 0.6, 0.8):
            row = {}
            for nm, age in (("recent", 17), ("stale", 100)):
                seeds = rng.randint(0, 2 ** 31 - 1, N); res = {}
                for pol, (ask, sh) in dict(hand_at_once=(False, False), ask_first=(True, False), ask_first_shuffled=(True, True)).items():
                    v = [one(np.random.RandomState(s), store, age, ask, sh, c) for s in seeds[:N]]
                    res[pol] = (float(np.mean([a for a, _ in v])), float(np.mean([b for _, b in v])), float(np.std([a for a, _ in v]) / np.sqrt(N)))
                row[nm] = dict(first_press_right_at_once=round(res["hand_at_once"][1], 3), first_press_right_asked=round(res["ask_first"][1], 3), gain_of_asking=round(res["ask_first"][0] - res["hand_at_once"][0], 4),
                               gain_of_asking_shuffled=round(res["ask_first_shuffled"][0] - res["hand_at_once"][0], 4), se=round(float(np.hypot(res["ask_first"][2], res["hand_at_once"][2])), 4))
            r["cells"][f"cost {c} store {store}"] = row; print(c, store, json.dumps(row), flush=True)
    ok = [c for c in (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30) if all(r["cells"][f"cost {c} store {s}"]["recent"]["gain_of_asking"] < 0 < r["cells"][f"cost {c} store {s}"]["stale"]["gain_of_asking"] and r["cells"][f"cost {c} store {s}"]["stale"]["gain_of_asking_shuffled"] <= 0 and r["cells"][f"cost {c} store {s}"]["recent"]["gain_of_asking_shuffled"] <= 0 for s in (0.4, 0.6, 0.8))]
    r["costs_with_the_reversal_at_every_store"] = ok; print("reversal at", ok); json.dump(r, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
