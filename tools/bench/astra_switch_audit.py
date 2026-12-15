"""Explore C, equal weight per assigned life. Developed and checked by Astra (OpenAI Codex).

Run from repository root with python tools/bench/astra_switch_audit.py
Optional positional arguments are local Explore C state_dict checkpoints.
"""
import argparse
import json

import torch


def audit(log):
    """Count the first live contact at or after the scheduled change.

    New denotes a contact with kind 1 even if feeding happens to fail.
    A pre-switch death is retained in the no-contact bucket.
    """
    thing, sw = log["thing"], log["sw"]
    assigned = sw < 10**6
    time = torch.arange(thing.shape[1], device=thing.device)
    post = (time >= sw[:, None]) & log["alive"] & (thing >= 0)
    contacted = assigned & post.any(1)
    first = thing.gather(1, post.long().argmax(1, keepdim=True)).squeeze(1)
    counts = {name: int((contacted & (first == i)).sum())
              for i, name in enumerate(("old", "new", "harm"))}
    n, reached = int(assigned.sum()), int(contacted.sum())
    if sum(counts.values()) != reached:
        raise ValueError("unknown contact kind")
    return dict(assigned=n, **counts, no_contact=n-reached,
                new_per_assigned=counts["new"]/n if n else None,
                new_per_contact=counts["new"]/reached if reached else None)


def check():
    log = dict(thing=torch.tensor([[0, 1, 0], [1, -1, 1], [1, 0, 1],
                                   [-1, -1, 2], [1, 1, 1]]),
               sw=torch.tensor([1, 1, 1, 1, 10**6]),
               alive=torch.ones(5, 3, dtype=torch.bool))
    log["alive"][1, 2] = False
    assert audit(log) == dict(assigned=4, old=1, new=1, harm=1, no_contact=1,
                              new_per_assigned=.25, new_per_contact=1/3)
    log["alive"].zero_()
    assert audit(log)["new_per_contact"] is None
    log["sw"].fill_(10**6)
    assert audit(log)["new_per_assigned"] is None


if __name__ == "__main__":
    import explore_c as world
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*")
    parser.add_argument("--distance", type=int, default=2)
    parser.add_argument("--near-only", action="store_true", help="For near-only checkpoints")
    args = parser.parse_args()
    check()
    torch.set_num_threads(2)
    with torch.no_grad():
        for path in [None] + args.models:
            g = torch.Generator(device=world.DEV).manual_seed(4242)
            if path is None:
                agent = dict(policy=world.Script(8192, 2, g))
            else:
                net = world.Net(use_far=not args.near_only).to(world.DEV)
                net.load_state_dict(torch.load(path, map_location=world.DEV, weights_only=True))
                agent = dict(net=net.eval())
            result = audit(world.live(8192, g, args.distance, **agent))
            print(json.dumps(dict(source=path or "script", **result)))
