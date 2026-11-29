"""EM1-U reading (atanor_os/WORLD_A_PROTOCOL.md): where the first event was settled and then pushed out of the slot, putting it back at the
moment choice asks - does the second press change, and is it more often right? Split by whether recovery came after the first press.
  python -m tools.em_upper_read OUT.json"""
import glob, json, os, sys
import numpy as np

rows = []; tot = 0; per = {}
for f in sorted(glob.glob("tools/results/em1u_*.json")):
    if f.endswith("_read.json"):
        continue
    d = json.load(open(f)); nm = os.path.basename(f)[5:-5]; per[nm] = dict(problems=0, displaced=0, restored=0)
    for form, T in d["tests"]["6000"].items():
        tot += len(T)
        for x in T:
            per[nm]["problems"] += 1; per[nm]["displaced"] += int(x["displaced"])
            if x["displaced"] and x["restored"] and x["restored"]["restored_reads"]:
                per[nm]["restored"] += 1; rows.append(dict(being=nm, form=form, came=x["came"], own_right=x["own_right"], **x["restored"]))
out = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md EM1-U", problems_at_6000=tot, per_being=per)
for came, k in ((True, "recovery_came"), (False, "recovery_missed"), (None, "all")):
    R = [r for r in rows if came is None or r["came"] == came]
    out[k] = dict(n=len(R), lived_right=round(float(np.mean([r["own_right"] for r in R])), 3) if R else None, restored_right=round(float(np.mean([bool(r["next_right"]) for r in R])), 3) if R else None,
                  ranking_changed=int(sum(bool(r["ranking_changed"]) for r in R)), wrong_to_right=int(sum((not r["own_right"]) and bool(r["next_right"]) for r in R)), right_to_wrong=int(sum(r["own_right"] and r["next_right"] is False for r in R)))
out["cases"] = rows
print(json.dumps({k: v for k, v in out.items() if k != "cases"}, indent=1)); json.dump(out, open(sys.argv[1], "w"), indent=1)
