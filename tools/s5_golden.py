"""Golden regression test for the room core (S5): the same commands must give the same numbers before and after any rewiring.

  PYTHONPATH=. python tools/s5_golden.py --save     write the reference (only when a change of behaviour is intended, registered and said)
  PYTHONPATH=. python tools/s5_golden.py            run again and compare with the reference; exit code 1 on any difference

What is run (tiny: 10 updates of 32 lives - one whole cycle of jobs: Carry x3, Turns x4, Ask x3 - from a saved being, a few seconds each): growth under every switch the main line uses,
then the two logged reads each run ends with. Every number of the last logged row is compared (the row holds the growth losses, the
running statistics and the Carry / Turns reads), within TOL. A refactor must leave all of them equal; a registered fix changes some,
and then the reference is saved again in the same commit that says why.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tools" / "results" / "s5"
REF = ROOT / "tools" / "results" / "s5_golden.json"
SRC = "core_h_128_28102.pt"
BASE = "--phase b --hid 128 --n 32 --read_n 64 --updates 10 --log 10 --carried 0 --streams --near --boot --farsteps 8 --vary --seed 4242"
CASES = {                                             # name -> (extra flags, extra environment)
    "sampled":       ("--sample", {}),
    "argmax":        ("--sample --asis 1", {}),
    "lived_far":     ("--sample --asis 1 --lev 5 --lam 1", {}),
    "asks":          ("--sample --asis 1 --lev 5 --lam 1 --askshare .5 --asktold .5", {}),
    "false_told":    ("--sample --asis 1 --lev 5 --lam 1 --wrongtold .3 --harm .1", {}),
    "slow_jobs":     ("--sample --asis 1 --lev 5 --slow .99 --jobs carry,turns", {}),
    "act_cost":      ("--sample --asis 1 --lev 5 --lam 1 --askshare .5", {"S5_ACTCOST": "1"}),
    "ask_only":      ("--sample --asis 1 --lev 5 --lam 1 --askshare .5 --asktold .5 --only ask", {}),
    "plain_far":     ("--sample --asis 1 --lev 5 --farsteps 0", {}),
    "carried_a":     ("--phase a --carried .5 --err .5 --mix .2 --split --sample", {}),           # the paths where the world moves its body (phase a)
    "slow_leads":    ("--sample --asis 1 --lev 5 --slow .99 --slowacts", {}),
}
TOL = 1e-6


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{pre}{k}."))
        elif isinstance(v, (int, float)) and k not in ("minutes", "gpu_mb"):
            out[pre + k] = float(v)
    return out


def run(name):
    extra, env = CASES[name]
    tag = f"golden_{name}"
    cmd = [sys.executable, "-m", "tools.s5_room_core", *BASE.split(), *extra.split(), "--src", SRC, "--tag", tag]
    e = dict(os.environ, PYTHONPATH=str(ROOT), **env)
    e.pop("S5_ACTCOST", None) if "S5_ACTCOST" not in env else None
    p = subprocess.run(cmd, cwd=ROOT, env=e, capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"{name}: the run failed\n{p.stderr[-2000:]}")
    log = OUT / f"{tag}_128_4242.jsonl"
    rows = [json.loads(l) for l in open(log, encoding="utf-8") if '"train"' in l]
    import torch
    out = flat(rows[-1])
    for f in sorted(OUT.glob(f"core_{tag}*.pt")):       # every weight of the being it leaves (and of its slow copy), as two sums
        sd = torch.load(f, map_location="cpu"); out[f"weights.{f.stem.split('_')[2]}.sum"] = float(sum(v.double().sum() for v in sd.values())); out[f"weights.{f.stem.split('_')[2]}.abs"] = float(sum(v.double().abs().sum() for v in sd.values()))
    for f in OUT.glob(f"*{tag}*"):                    # the reference lives in one file; the tiny beings are not kept
        f.unlink()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--save", action="store_true"); ap.add_argument("--only", default="")
    a = ap.parse_args()
    names = [n for n in CASES if not a.only or n in a.only.split(",")]
    got = {n: run(n) for n in names}
    if a.save:
        ref = json.load(open(REF, encoding="utf-8")) if REF.exists() and a.only else {}
        ref.update(got); json.dump(ref, open(REF, "w", encoding="utf-8"), indent=1, sort_keys=True)
        print(f"reference saved: {len(got)} cases, {sum(len(v) for v in got.values())} numbers -> {REF.relative_to(ROOT)}")
        raise SystemExit(0)
    ref = json.load(open(REF, encoding="utf-8")); bad = 0
    for n in names:
        keys = sorted(set(ref.get(n, {})) | set(got[n]))
        diff = [(k, ref.get(n, {}).get(k), got[n].get(k)) for k in keys
                if ref.get(n, {}).get(k) is None or got[n].get(k) is None or abs(ref[n][k] - got[n][k]) > TOL * max(1., abs(ref[n][k]))]
        print(f"{'SAME' if not diff else 'DIFFERENT'} {n}: {len(keys) - len(diff)} of {len(keys)} numbers equal")
        for k, r, g in diff[:12]:
            print(f"    {k}: reference {r} now {g}")
        bad += bool(diff)
    raise SystemExit(1 if bad else 0)
