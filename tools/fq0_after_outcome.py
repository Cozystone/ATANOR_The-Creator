"""FQ1-R (atanor_os/WORLD_A_PROTOCOL.md): the act AFTER the first check's outcome has reached the body, read from a per-beat trace of
tools/device_fault.py. A check is complete when its outcome is in: a press of the other input (outcome 8 beats later) or holding off
through the late answer's beat after a press of the old input. The body's view of two faults differs only by that outcome; so the use
of the outcome is the difference in what it does next between "answered" and "not answered" after the SAME check.
  python -m tools.fq0_after_outcome TRACE.npz OUT.json [--late 18]"""
import argparse, json
import numpy as np


def faults(z, late):
    acc = z["accepted"].astype(int); rose = z["rose"]; died = z["died"]; mode = z["judge_mode"].astype(int); work = z["judge_work"].astype(int); T, n = acc.shape; Y = int(z["yesterday"]); out = []
    for b in range(n):
        t = 1
        while t < T:
            if mode[t, b] != 0 and mode[t - 1, b] == 0:
                old = work[t - 1, b]; end = t
                while end < T and mode[end, b] != 0 and not died[end, b]:
                    end += 1
                P = [(u, acc[u, b]) for u in range(t, end) if acc[u, b]]; checks = []                       # accepted presses inside the fault
                for j, (u, k) in enumerate(P):
                    nx = P[j + 1][0] if j + 1 < len(P) else end
                    if k != old and u + 8 < end:
                        checks.append((u + 8, "switch", bool(rose[u + 8, b])))
                    elif k == old and nx - u > late and u + late < end:
                        checks.append((u + late, "wait", bool(rose[u + late, b])))
                checks.sort()
                if checks:
                    tc, kind, ans = checks[0]; later = [(u, k) for u, k in P if u > tc]; e = dict(body=b, day=int(t >= Y), t=t, fault="late" if mode[t, b] == 1 else "moved", first=kind, answered=ans, at=tc - t)
                    if later:
                        u, k = later[0]; nx = later[1][0] if len(later) > 1 else end
                        e.update(next_other=bool(k != old), next_held=bool(nx - u > late), next_in=u - tc)
                    out.append(e)
                t = end
            t += 1
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("trace"); ap.add_argument("out"); ap.add_argument("--late", type=int, default=18); a = ap.parse_args(); z = np.load(a.trace); E = faults(z, a.late); rng = np.random.default_rng(0); r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md FQ1-R", trace=a.trace, faults_with_a_completed_check=len(E))
    for day, name in ((0, "yesterday"), (1, "today"), (None, "both")):
        Q = [e for e in E if (day is None or e["day"] == day) and "next_other" in e]; tab = {}
        for first in ("switch", "wait"):
            for ans in (True, False):
                C = [e for e in Q if e["first"] == first and e["answered"] == ans]
                tab[f"{first} {'answered' if ans else 'not answered'}"] = dict(n=len(C), next_press_is_the_other_input=round(float(np.mean([e["next_other"] for e in C])), 3) if C else None, next_press_is_held=round(float(np.mean([e["next_held"] for e in C])), 3) if C else None,
                                                                             beats_to_next_press_median=float(np.median([e["next_in"] for e in C])) if C else None)

            def gap(S, key, sign):
                A = [e[key] for e in S if e["first"] == first and e["answered"]]; N = [e[key] for e in S if e["first"] == first and not e["answered"]]
                return None if not A or not N else sign * (np.mean(A) - np.mean(N))
            # the right use: after a switch, answered -> stay on the other / not answered -> go back and hold; after a wait, answered -> old and hold / not answered -> the other
            for key, sign in (("next_other", 1 if first == "switch" else -1), ("next_held", -1 if first == "switch" else 1)):
                g = gap(Q, key, sign); bodies = sorted(set(e["body"] for e in Q)); bs = []
                for _ in range(2000):
                    pick = rng.choice(bodies, len(bodies)); S = [e for b in pick for e in Q if e["body"] == b]; v = gap(S, key, sign)
                    if v is not None:
                        bs.append(v)
                tab[f"{first}: use of the outcome in {key} (right direction positive)"] = None if g is None else dict(diff=round(float(g), 3), ci95_over_bodies=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)])
        r[name] = tab
    print(json.dumps(r, indent=1)); json.dump(dict(r, events=E), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
