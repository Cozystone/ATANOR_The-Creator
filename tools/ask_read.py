"""AU2-R (atanor_os/WORLD_A_PROTOCOL.md): reading a kept AU2 / AU3 record. Can what the body was given, in its last W beats before a
choice of hand, hold "which hand last, and did I recover after it"? And does the kept valuer prefer the input that works, the mouth
gesture held and only the hand changed? No new life.
  PYTHONPATH=. python -m tools.ask_read STATE_DIR OUT.json [--k 8]"""
import argparse, json
import numpy as np, torch, torch.nn as nn

NC, NS = 7, 18


def beats(st, k):
    """Per beat: the command given and the senses got, rebuilt from the body's lived record (bx = [commands of k beats, newest first | senses of the k beats before])."""
    bx, by = st["bx"], st["by"]; return bx[:, :NC].copy(), by.copy()


def window(C, S, t, w):
    """What the body had before choosing at beat t: commands and senses of beats t-w .. t-1 (newest first), zero before the record begins."""
    out = np.zeros((w, NC + NS), np.float32)
    for j in range(w):
        if t - 1 - j >= 0:
            out[j, :NC] = C[t - 1 - j]; out[j, NC:] = S[t - 1 - j]
    return out.ravel()


def reader(Xtr, Ytr, Xte, Yte, classes, seed=0):
    torch.manual_seed(seed); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; f = lambda X: torch.from_numpy(((X - mu) / sd).astype(np.float32)); net = nn.Sequential(nn.Linear(Xtr.shape[1], 64), nn.ReLU(), nn.Linear(64, classes)); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    A, B = f(Xtr), torch.from_numpy(Ytr)
    for _ in range(1500):
        j = torch.randint(0, len(A), (128,)); loss = nn.functional.cross_entropy(net(A[j]), B[j]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return net(f(Xte)).argmax(1).numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("state"); ap.add_argument("out"); ap.add_argument("--k", type=int, default=8); ap.add_argument("--bodies", type=int, default=12); a = ap.parse_args(); r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md AU2-R", state=a.state, window_of_the_life=a.k)
    D = {w: dict(Xtr=[], Ytr=[], Xte=[], Yte=[]) for w in (8, 24, "level")}; taken = usable = 0; pref = []; from tools.ask_body import mlp, CAND
    for arm in ("coupled", "shuffled"):
        L = np.load(f"{a.state}/ledger_{arm}.npz"); T = L["took"].shape[0]
        for i in range(a.bodies):
            st = torch.load(f"{a.state}/{arm}_{i}.pt", weights_only=False); C, S = beats(st, a.k); assert len(C) == T; pr = np.nonzero(L["took"][:, i])[0]; taken += len(pr); ch = []
            for p0, p1 in zip(pr[:-1], pr[1:]):
                if L["died"][p0:p1, i].any():
                    continue
                ch.append((p1, int(L["hand"][p0, i]) - 1, int(L["rose"][p0:p1 + 1, i].any() and L["right"][p0, i]), int(L["right"][p1, i]), int(L["work"][p1, i]), int(L["hand"][p1, i])))
            usable += len(ch); cut = int(len(ch) * 2 / 3)
            for j, (t, hand, rec, _, _, _) in enumerate(ch):
                y = hand * 2 + rec
                for w in (8, 24):
                    D[w]["Xtr" if j < cut else "Xte"].append(window(C, S, t, w)); D[w]["Ytr" if j < cut else "Yte"].append(y)
                D["level"]["Xtr" if j < cut else "Xte"].append(np.array([S[t - 1, 16]], np.float32)); D["level"]["Ytr" if j < cut else "Yte"].append(y)
            # the kept valuer: the mouth gesture as chosen, only the hand changed
            Q = mlp(a.k * (NC + NS) + 84, 1); Q.load_state_dict(st["Q"]); Q.eval()
            for (t, hand, rec, right, work, h1) in ch[cut:]:
                xd = torch.from_numpy(window(C, S, t, a.k))[None]; mouth = C[t][:4]; gi = int(np.argmin(((np.array([[x, y, z, q] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) for q in (-1, 0, 1)], np.float32) - mouth) ** 2).sum(1)))
                with torch.no_grad():
                    q = Q(torch.cat([xd.repeat(3, 1), CAND[gi * 3:gi * 3 + 3]], 1))[:, 0].numpy()
                pref.append((float(q[work] - q[3 - work]), bool(L["right"][pr[np.searchsorted(pr, t) - 1], i]), float(q[0] - max(q[1], q[2]))))      # preference for the working input; was the earlier press right; resting over either
    r["taken_presses"] = int(taken); r["choices_read"] = int(usable); r["share_of_all_taken_presses_read"] = round(usable / max(taken, 1), 3)
    for w in (8, 24, "level"):
        Xtr, Ytr, Xte, Yte = (np.array(D[w][q]) for q in ("Xtr", "Ytr", "Xte", "Yte")); p = reader(Xtr, Ytr.astype(np.int64), Xte, Yte.astype(np.int64), 4); maj = float(np.bincount(Ytr, minlength=4).max() / len(Ytr))
        r[f"reader_{w}"] = dict(test_choices=int(len(Yte)), all_four_right=round(float((p == Yte).mean()), 3), hand_right=round(float(((p // 2) == (Yte // 2)).mean()), 3), recovery_right=round(float(((p % 2) == (Yte % 2)).mean()), 3), commonest_label_share=round(maj, 3))
    P = np.array([q[0] for q in pref]); R = np.array([q[1] for q in pref]); r["kept_valuer"] = dict(choices=int(len(P)), prefers_the_working_input=round(float((P > 0).mean()), 3), after_an_earlier_press_that_was_right=round(float((P[R] > 0).mean()), 3), after_one_that_was_wrong=round(float((P[~R] > 0).mean()), 3),
                                                                                                   mean_preference_gap=round(float(P.mean()), 4), typical_size_of_a_gap=round(float(np.abs(P).mean()), 4), prefers_resting_the_hand_over_either_input=round(float((np.array([q[2] for q in pref]) > 0).mean()), 3))
    print(json.dumps(r, indent=1)); json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
