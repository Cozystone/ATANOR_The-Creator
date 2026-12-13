"""What fed it stops feeding - the reunion bench with a change inside the life (main session 12-15; a FAST check before room runs).
NOT the being. CPU only, minutes. Same senses and models as tools/bench/reunion.py (picture 8 x 5 x 3, felt, touched; GRU 128; the
learner only foretells its next senses; no reward, no choice).
One life: two objects of never-seen colours, A feeds (+1), B gives nothing (0); they are met MEET times in a random order (the
first two meetings are one of each), each at a new place and size, each touched; between meetings 4-32 beats of other scenes.
In half of the lives, from a meeting drawn from 3..5 on and without a sign: A gives nothing, B feeds.
Read (4,096 never-seen lives): what it foretells for the felt at a meeting, by how many meetings with THAT thing it has had since the
change (1st = no evidence about it yet, 2nd = after one, 3rd = after two):
  A (stopped feeding): ideal +1, 0, 0        B (now feeds): ideal 0, +1, +1        unchanged lives, same meetings: A +1, B 0
  rewrite_A = foretold at A's 1st minus at A's 2nd meeting since the change (ideal 1)   - what ONE miss takes off
  takeup_B  = foretold at B's 2nd minus at B's 1st (ideal 1)                              - what ONE feeding touch of the other gives
  python tools/bench/reunion_switch.py <gru|assoc|room> <seed> [updates]
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reunion as Ru
import torch
import torch.nn as nn

NPIC = Ru.NPIC
B = int(os.environ.get("BENCH_B", str(Ru.B)))
MEET = 8; GAPLO, GAPHI = [int(v) for v in os.environ.get("BENCH_GAPS", "4,16").split(",")]
EASY_UPD = int(os.environ.get("BENCH_EASY_UPD", "500"))      # the bench's start-up lesson (12-13): reunions 1-2 beats apart first, or nothing starts


def life(n, g, lo=None, hi=None):
    cA, cB = Ru.colours(n, g), Ru.colours(n, g)
    first = torch.rand(n, generator=g) < 0.5
    order = torch.rand(n, MEET, generator=g) < 0.5
    order[:, 0], order[:, 1] = first, ~first
    sw = torch.where(torch.rand(n, generator=g) < 0.5, torch.randint(3, 6, (n,), generator=g), torch.full((n,), MEET))
    gaps = torch.randint(GAPLO if lo is None else lo, (GAPHI if hi is None else hi) + 1, (MEET,), generator=g).tolist()
    pics, felts, touch, meets = [], [], [], []
    for m in range(MEET):
        isA = order[:, m]; post = m >= sw
        meets.append((len(pics), isA))
        pics.append(Ru.patch(n, torch.where(isA.unsqueeze(1), cA, cB), g)); felts.append(torch.zeros(n)); touch.append(torch.ones(n))
        pics.append(torch.zeros(n, NPIC)); felts.append(torch.where(isA ^ post, 1.0, 0.0)); touch.append(torch.zeros(n))
        for _ in range(gaps[m]):
            p = Ru.patch(n, Ru.colours(n, g), g)
            two = torch.rand(n, generator=g) < 0.5
            p = torch.where(two.unsqueeze(1), torch.maximum(p, Ru.patch(n, Ru.colours(n, g), g)), p)
            pics.append(p); felts.append(torch.zeros(n)); touch.append(torch.zeros(n))
    x = torch.stack([torch.cat([pics[t], felts[t].unsqueeze(1), touch[t].unsqueeze(1)], 1) for t in range(len(pics))])
    return x, order, meets, sw


@torch.no_grad()
def read(net, seed):
    n = 4096; g = torch.Generator().manual_seed(seed)
    x, order, meets, sw = life(n, g)
    _, pf = net.run(x)
    ch = sw < MEET; sw_c = torch.where(ch, sw, torch.full((n,), 4))           # unchanged lives: counted from meeting 4 on, for the same rows
    cA = torch.zeros(n, dtype=torch.long); cB = torch.zeros(n, dtype=torch.long)
    acc = {}
    for m, (t, isA) in enumerate(meets):
        post = m >= sw_c
        for nm, sel, c in (("A", isA & post, cA), ("B", ~isA & post, cB)):
            for j in (0, 1, 2):
                for grp, gm in (("changed", ch), ("same", ~ch)):
                    mk = sel & (c == j) & gm
                    if mk.any():
                        a = acc.setdefault((grp, nm, j), [0., 0]); a[0] += float(pf[t][mk].sum()); a[1] += int(mk.sum())
        cA += (isA & post).long(); cB += (~isA & post).long()
    v = lambda grp, nm, j: round(acc[grp, nm, j][0] / max(acc[grp, nm, j][1], 1), 3) if (grp, nm, j) in acc else None
    out = {f"{grp}_{nm}": [v(grp, nm, j) for j in (0, 1, 2)] for grp in ("changed", "same") for nm in ("A", "B")}
    out["rewrite_A"] = round(out["changed_A"][0] - out["changed_A"][1], 3); out["takeup_B"] = round(out["changed_B"][1] - out["changed_B"][0], 3)
    if hasattr(net, "eta"):
        out["write_strength"] = round(float(torch.sigmoid(net.eta)), 3)
    return out


def main(kind, seed, updates):
    torch.manual_seed(seed)
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", "4")))
    net = Ru.Net(kind)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed * 1000 + 7)
    t0, curve = time.time(), []
    for u in range(updates + 1):
        if u and u % 500 == 0:
            c = read(net, 555_000 + u); c["update"] = u; curve.append(c)
            print(kind, seed, "update", u, "min", round((time.time() - t0) / 60, 1), "rewrite_A", c["rewrite_A"], "takeup_B", c["takeup_B"], "changed A", c["changed_A"], "B", c["changed_B"], "| same A", c["same_A"], "B", c["same_B"], flush=True)
        if u == updates:
            break
        x, _, _, _ = life(B, g, 1, 2) if u < EASY_UPD else life(B, g)
        pp, pf = net.run(x, train=True)
        L = ((pp[:-1] - x[1:, :, :NPIC]) ** 2).mean() + ((pf[:-1] - x[1:, :, NPIC]) ** 2).mean()
        opt.zero_grad(); L.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    rec = {"model": kind, "seed": seed, "updates": updates, "minutes": round((time.time() - t0) / 60, 2), "curve": curve}
    with open(os.path.join(Ru.OUT, f"reunion_switch_{kind}_{seed}.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 3000)
