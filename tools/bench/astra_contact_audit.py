"""Offline room diagnostics developed by Astra (OpenAI Codex).

Use python tools/bench/astra_contact_audit.py recording.pt on trusted CPU
tensor dictionaries. Each row represents one assigned life. All arrays are
[life, beat], unless specified. Object codes are 0 absent, 1 old, 2 new,
3 harmful. They are scorer metadata and never enter the agent.

Paired mode takes stable, changed (contact codes), r_stable, r_changed
(feelings), live_stable, live_changed (boolean before each action).
Inputs must come from matched histories with the same placement draws.
The first unequal feeling is an observable event, not proof of learning.
The next window excludes that event and retains short lives.

Prediction mode takes z (contacts), near (predictions [life, beat, 5],
hand at index 4). Optional item records reachable kinds, including those
passed over. Alternative predictions must use the same recorded path.
Counts cannot establish what a modified agent would actually choose.

Development note 2026-12-15. In two local fixed-history recordings the
positive hand forecasts on second harmful contacts were 19/20 and 13/14.
A partial offline state-release bypass check returned 1/20 on the first
recording, with positive food forecasts unchanged in count (58/64).
The second bypass check and live behavior remain unverified. These are
observations from local artifacts, not results reproduced by the fixture.
No private weights, recordings or experimental core are distributed here.
"""
import argparse
import json

import torch


def first(mask):
    return mask.long().argmax(1), mask.any(1)


def codes(x):
    if x.ndim != 2 or not x.shape[1] or not torch.isin(x, torch.arange(4)).all():
        raise ValueError("expected a nonempty time axis and codes 0..3")


def paired(stable, changed, r_stable, r_changed, live_stable, live_changed,
           start=64, window=48):
    codes(stable)
    codes(changed)
    if any(x.shape != stable.shape for x in
           (changed, r_stable, r_changed, live_stable, live_changed)):
        raise ValueError("unmatched shapes")
    if not 0 <= start < stable.size(1) or window < 1:
        raise ValueError("invalid interval")
    for obj, live, r in ((stable, live_stable, r_stable),
                         (changed, live_changed, r_changed)):
        if live.dtype != torch.bool or (obj[~live] != 0).any():
            raise ValueError("invalid live mask or contact after death")
        if (live[:, 1:] & ~live[:, :-1]).any() or not torch.isfinite(r).all():
            raise ValueError("resurrection or nonfinite feeling")
    time = torch.arange(stable.size(1))
    diff = live_stable & live_changed & (r_stable != r_changed)
    tick, seen = first(diff)
    prefix = ~seen[:, None] | (time <= tick[:, None])
    if (seen & (tick < start)).any() or any(
            (a[prefix] != b[prefix]).any() for a, b in
            ((stable, changed), (live_stable, live_changed))):
        raise ValueError("histories diverge before the outcome")
    span = seen[:, None] & (time > tick[:, None]) & (time <= tick[:, None] + window)
    result = dict(assigned=len(stable), evidence=int(seen.sum()))
    choices = []
    for name, obj in (("stable", stable), ("changed", changed)):
        idx, hit = first(span & (obj > 0))
        choice = obj[torch.arange(len(obj)), idx].long() * hit
        choices.append(choice)
        result[name] = torch.bincount(choice[seen], minlength=4).tolist()
    result["joint"] = int(((choices[0] == 1) & (choices[1] == 2)).sum())
    return result


def predictions(z, near, item=None, start=64):
    codes(z)
    if not 0 <= start < z.size(1) or near.shape != (*z.shape, 5):
        raise ValueError("invalid start or prediction shape")
    if not torch.isfinite(near).all():
        raise ValueError("nonfinite prediction")
    if item is not None:
        codes(item)
        if item.shape != z.shape or ((z > 0) & (item != z)).any():
            raise ValueError("inconsistent reachability")
    result = dict(assigned=len(z))
    for j, name in enumerate(("old", "new", "harm"), 1):
        hit = z[:, start:] == j
        previous = hit.long().cumsum(1) - hit.long()
        counts = dict(first=int(hit.any(1).sum()))
        for key, obj in (("repeat", z), ("opportunity", item)):
            if obj is None:
                continue
            idx, found = first((obj[:, start:] == j) & (previous > 0))
            rows = torch.where(found)[0]
            hand = near[rows, start + idx[rows], 4]
            counts[key] = dict(n=len(rows), positive=int((hand > 0).sum()))
        result[name] = counts
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording")
    parser.add_argument("--start", type=int, default=64)
    args = parser.parse_args()
    data = torch.load(args.recording, map_location="cpu", weights_only=True)
    if "near" in data:
        report = predictions(data["z"], data["near"], data.get("item"), args.start)
    else:
        report = paired(**data, start=args.start)
    print(json.dumps(report, indent=2))
