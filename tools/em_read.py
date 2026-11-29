"""EM1 reading (atanor_os/WORLD_A_PROTOCOL.md): per independent being, at each checkpoint and test form, the second press right with the
being's OWN last event and with an event from another time (SHUFFLED); the two judgments on each life's own-relation form; old tool
(9501, 9601, 9502) and new apart as well as together.
  python -m tools.em_read DIR OUT.json"""
import glob, json, sys
import numpy as np

OLD = {"object_9501", "side_9601", "object_9502"}; rng = np.random.RandomState(0)


def ci(v):
    v = np.array(v, float)
    if len(v) < 2:
        return None
    bs = [v[rng.randint(0, len(v), len(v))].mean() for _ in range(4000)]
    return dict(mean=round(float(v.mean()), 3), ci95=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)], beings=len(v))


def main():
    d, out = sys.argv[1], sys.argv[2]; B = []
    for f in sorted(glob.glob(d + "/*.json")):
        r = json.load(open(f)); r["name"] = f.replace("\\", "/").split("/")[-1][:-5]; B.append(r)
    res = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md EM1", beings=[b["name"] for b in B], aligned_presses_off=sum(b["presses_where_the_seen_arrangement_was_not_the_one_taken"] for b in B))
    cks = sorted(B[0]["tests"], key=int)
    for subset, keep in (("all", lambda b: True), ("new_tool", lambda b: b["name"] not in OLD), ("old_tool", lambda b: b["name"] in OLD)):
        S = [b for b in B if keep(b)]; row = {}
        for ck in cks:
            for life in ("object", "side"):
                L = [b for b in S if b["life"] == life]
                for form in ("object", "side"):
                    own = [np.mean([x["own_right"] for x in b["tests"][ck][form]]) for b in L if b["tests"][ck][form]]
                    sh = [np.mean([x["shuffled_right"] for x in b["tests"][ck][form]]) for b in L if b["tests"][ck][form]]
                    after_r = [np.mean([x["own_right"] for x in b["tests"][ck][form] if x["first_right"]]) for b in L if any(x["first_right"] for x in b["tests"][ck][form])]
                    after_w = [np.mean([x["own_right"] for x in b["tests"][ck][form] if not x["first_right"]]) for b in L if any(not x["first_right"] for x in b["tests"][ck][form])]
                    row[f"{ck} | {life} life | {form}-test"] = dict(own=ci(own), shuffled=ci(sh), own_minus_shuffled=ci(np.array(own) - np.array(sh)) if len(own) == len(sh) else None, own_after_first_right=ci(after_r), own_after_first_wrong=ci(after_w))
        res[subset] = row
    res["life_last_third_right"] = {b["name"]: b["right_in_life_last_third"] for b in B}
    json.dump(res, open(out, "w"), indent=1)
    for subset in ("all", "new_tool", "old_tool"):
        print("==", subset)
        for k, v in res[subset].items():
            if (k.split(" | ")[1].split()[0] == k.split(" | ")[2].split("-")[0]):      # own-relation form only in the print
                f = lambda c: None if c is None else (c["mean"], c["ci95"], c["beings"])
                print(" ", k, "own", f(v["own"]), "shuffled", f(v["shuffled"]), "own-shuf", f(v["own_minus_shuffled"]), "after right / wrong", f(v["own_after_first_right"]), f(v["own_after_first_wrong"]))


if __name__ == "__main__":
    main()
