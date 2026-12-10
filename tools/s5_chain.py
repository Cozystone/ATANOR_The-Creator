"""S5 chain: when the S5-A3 runs are saved, judge gate G1' as registered and, only if it is met in both lineages, start the
registered S5-B growth (living by what it foretells) at once; then judge gate G2. Nothing here decides anything that was not
registered in atanor_os/OUTER_LOOP_THEORY.md beforehand. Verdicts are written to tools/results/s5/chain_verdict.json.
  PYTHONPATH=. python -m tools.s5_chain"""
import json, subprocess, sys, time
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results" / "s5"
A3 = [(28011, "a3c"), (28012, "a3c")]                                             # 2026-12-10: the S5-A3c beings (before: a3 2796x, a3b 2799x)


def last(tag, seed):
    return [json.loads(l) for l in open(OUT / f"{tag}_128_{seed}.jsonl")][-1]


def g1p(row):
    own = min(row[w]["g1"]["balanced"] for w in ("carry", "turns")); car = min(row["oracle_moved_diagnostic"][w]["g1"]["balanced"] for w in ("carry", "turns"))
    pic = all(row[w]["g1"]["pic_miss_turn"] < row[w]["g1"]["pic_copy_turn"] for w in ("carry", "turns"))
    return dict(own_balanced_min=own, carried_balanced_min=car, picture_ok=pic, met=bool(car >= .80 and own >= .70 and pic))


def g2(row):
    r = {w: dict(due=row[w]["due_per_life"], wrong=row[w]["wrong_per_life"], alive=row[w]["alive"]) for w in ("carry", "turns")}
    ok = all(v["due"] >= 1.0 and v["due"] / max(v["due"] + v["wrong"], 1e-9) >= .60 for v in r.values())
    return dict(rows=r, met=bool(ok))


if __name__ == "__main__":
    while not all((OUT / f"core_{t}_128_{s}.pt").exists() for s, t in A3):
        time.sleep(30)
    V = dict(a3={s: g1p(last(t, s)) for s, t in A3}); V["g1_prime_met"] = all(v["met"] for v in V["a3"].values())
    json.dump(V, open(OUT / "chain_verdict.json", "w"), indent=1); print(json.dumps(V), flush=True)
    if not V["g1_prime_met"]:
        print("G1' not met in both lineages: S5-B is NOT started (as registered)."); sys.exit(0)
    ps = [subprocess.Popen([sys.executable, "-m", "tools.s5_room_core", "--phase", "b", "--updates", "1500", "--hid", "128", "--seed", str(s + 10), "--n", "128", "--carried", ".25",
                            "--streams", "--err", ".5", "--read_carried", "--src", f"core_{t}_128_{s}.pt", "--tag", "b", "--log", "250"],
                           stdout=open(OUT / f"run_b_{s + 10}.out", "w"), stderr=subprocess.STDOUT) for s, t in A3]
    for p in ps:
        p.wait()
    V["b"] = {s + 10: g2(last("b", s + 10)) for s, t in A3}; V["g2_met"] = all(v["met"] for v in V["b"].values())
    json.dump(V, open(OUT / "chain_verdict.json", "w"), indent=1); print(json.dumps(V), flush=True)
