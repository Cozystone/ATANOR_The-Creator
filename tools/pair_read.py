"""HL1 reading (atanor_os/WORLD_A_PROTOCOL.md): the unit is the independently grown being. Second choice at things never shown, by the life
lived (object / side), the test form, the first outcome and whether the sides were exchanged; the double split with its interval over
beings; the growth over checkpoints; the lives themselves.
  python -m tools.pair_read DIR OUT.json [--control FILE_object FILE_side]"""
import glob, json, sys
import numpy as np

rng = np.random.RandomState(0)


def rate(T, key="second_right", **cond):
    S = [t for t in T if all(t[k] == v for k, v in cond.items())]
    return (float(np.mean([t[key] for t in S])), len(S)) if S else (None, 0)


def beings(d):
    out = {"object": [], "side": []}
    for f in sorted(glob.glob(d + "/*.json")):
        r = json.load(open(f)); out[r["life"]].append(r)
    return out


def from_control(f):
    r = json.load(open(f)); return [dict(l, life=r["life"]) for l in r["learners"]]


def diff(a, b):
    a, b = np.array([v for v in a if v is not None]), np.array([v for v in b if v is not None])
    if len(a) < 2 or len(b) < 2:
        return None
    bs = [a[rng.randint(0, len(a), len(a))].mean() - b[rng.randint(0, len(b), len(b))].mean() for _ in range(4000)]
    return dict(difference=round(float(a.mean() - b.mean()), 3), ci95=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)], beings=[len(a), len(b)])


def table(B):
    r = {}; cks = sorted(B["object"][0]["tests"], key=int) if B["object"] else []
    for ck in cks:
        row = {}
        for form in ("object", "side"):
            for life in ("object", "side"):
                per = [rate(b["tests"][ck][form])[0] for b in B[life]]; ok = [v for v in per if v is not None]
                cell = dict(second_right=round(float(np.mean(ok)), 3) if ok else None, per_being=[None if v is None else round(v, 2) for v in per], problems_read=int(sum(len(b["tests"][ck][form]) for b in B[life])))
                for nm, cond in (("after_first_right", dict(first_right=True)), ("after_first_wrong", dict(first_right=False)), ("exchanged", dict(exchanged=True)), ("kept", dict(exchanged=False))):
                    v = [rate(b["tests"][ck][form], **cond)[0] for b in B[life]]; v = [x for x in v if x is not None]; cell[nm] = round(float(np.mean(v)), 3) if v else None
                for nm, key in (("took_same_thing_again", "second_same_thing"), ("took_same_side_again", "second_same_hand")):
                    for o in (True, False):
                        v = [rate(b["tests"][ck][form], key, first_right=o)[0] for b in B[life]]; v = [x for x in v if x is not None]; cell[f"{nm}_after_first_{'right' if o else 'wrong'}"] = round(float(np.mean(v)), 3) if v else None
                v3 = [np.mean([t["third_right"] for t in b["tests"][ck][form] if t["third_right"] is not None]) for b in B[life] if any(t["third_right"] is not None for t in b["tests"][ck][form])]; cell["third_right"] = round(float(np.mean(v3)), 3) if v3 else None
                row[f"{form}-test | {life} life"] = cell
            row[f"{form}-test: own-relation life minus the other life"] = diff(*[[rate(b["tests"][ck][form])[0] for b in B[l]] for l in ((form, "side" if form == "object" else "object"))])
        row["problems_completed_in_life_mean"] = {life: round(float(np.mean([b["problems_completed_by_checkpoint"][ck] for b in B[life]])), 1) for life in B if B[life]}
        row["choices_made_in_life_mean"] = {life: round(float(np.mean([b["choices_by_checkpoint"][ck] for b in B[life]])), 1) for life in B if B[life]}
        r[f"checkpoint {ck}"] = row
    last, first = cks[-1], cks[0]
    r["against_itself_at_the_start"] = {f"{form}-test | {life} life": (lambda a, b: None if not a else dict(gain=round(float(np.mean(a) - np.mean(b)), 3), beings_better=int(sum(x > y for x, y in zip(a, b))), beings=len(a)))(
        [rate(b["tests"][last][form])[0] for b in B[life] if rate(b["tests"][last][form])[0] is not None and rate(b["tests"][first][form])[0] is not None], [rate(b["tests"][first][form])[0] for b in B[life] if rate(b["tests"][last][form])[0] is not None and rate(b["tests"][first][form])[0] is not None]) for form in ("object", "side") for life in ("object", "side")}
    r["in_the_life_itself"] = {life: dict(right_last_third=round(float(np.mean([b["right_in_life_last_third"] for b in B[life] if b["right_in_life_last_third"] is not None])), 3), per_being=[b["right_in_life_last_third"] for b in B[life]],
                                          right_by_choice_within_a_problem={k: round(float(np.mean([b["right_in_life_by_choice_within_problem"][k] for b in B[life] if b["right_in_life_by_choice_within_problem"][k] is not None])), 3) for k in "012345"}) for life in B if B[life]}
    return r


def main():
    d, out = sys.argv[1], sys.argv[2]; B = beings(d); r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md HL1", beings={k: len(v) for k, v in B.items()}, being=table(B))
    if "--control" in sys.argv:
        i = sys.argv.index("--control"); C = {"object": from_control(sys.argv[i + 1]), "side": from_control(sys.argv[i + 2])}; r["recurrent_control"] = table(C)
    json.dump(r, open(out, "w"), indent=1)
    for who in ("being", "recurrent_control"):
        if who not in r:
            continue
        T = r[who]; print("==", who)
        for ck in [k for k in T if k.startswith("checkpoint")]:
            print(ck, "problems", T[ck]["problems_completed_in_life_mean"], "choices", T[ck]["choices_made_in_life_mean"])
            for k, v in T[ck].items():
                if "|" in k:
                    print("   ", k, "second", v["second_right"], "| after right", v["after_first_right"], "after wrong", v["after_first_wrong"], "| exchanged", v["exchanged"], "kept", v["kept"], "| same thing r/w", v["took_same_thing_again_after_first_right"], v["took_same_thing_again_after_first_wrong"], "| same side r/w", v["took_same_side_again_after_first_right"], v["took_same_side_again_after_first_wrong"], "| third", v["third_right"], "| n", v["problems_read"])
                elif "minus" in k:
                    print("   ", k, v)
        print("against itself:", T["against_itself_at_the_start"]); print("life:", T["in_the_life_itself"])


if __name__ == "__main__":
    main()
