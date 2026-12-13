"""Met often - the reunion bench with reunions made frequent (main session's request 12-12, to tell dilution from inability). NOT the being.

Same senses and models as tools/bench/reunion.py (picture 8 x 5 x 3, felt, touched; GRU 128; only foretelling of the next senses).
One life: two objects of never-seen colours, A feeds (+1) and B harms (-1); they are met 8 times in a random order (the first two
meetings are one of each), each at a new place and size, each touched; between meetings 4-32 beats of other scenes. So 6 reunions a
life (the room's T0-4B: about 4.3).
Read (2,048 lives, never-seen colours):
  D4     (foretold at a reunion with A - foretold at a reunion with B) / 2   (the true difference is 2) - ideal 1
  D4_first   the same on the first reunion with each (one past meeting to go on)
  wiped  D4 with its past erased just before each reunion
  python tools/bench/reunion_many.py <gru|assoc> <seed> [updates]
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reunion as Ru
import torch
import torch.nn as nn
import torch.nn.functional as F

NPIC = Ru.NPIC
B = int(os.environ.get("BENCH_B", str(Ru.B)))
MEET = int(os.environ.get("BENCH_MEET", "8"))
GAPLO, GAPHI = [int(v) for v in os.environ.get("BENCH_GAPS", "4,32").split(",")]   # 12-13 start-up study: 6 meetings, 4-16, batch 128


EASY_UPD = int(os.environ.get("BENCH_EASY_UPD", "0"))                 # 12-13: easy stage first - reunions 1-2 beats apart
EASY_LO, EASY_HI = [int(v) for v in os.environ.get("BENCH_EASY_GAPS", "1,2").split(",")]


def life(n, g, lo=None, hi=None):
    cA, cB = Ru.colours(n, g), Ru.colours(n, g)
    first = torch.rand(n, generator=g) < 0.5
    order = torch.rand(n, MEET, generator=g) < 0.5                    # True = A
    order[:, 0], order[:, 1] = first, ~first
    lo = GAPLO if lo is None else lo
    hi = GAPHI if hi is None else hi
    gaps = torch.randint(lo, hi + 1, (MEET,), generator=g).tolist()
    pics, felts, touch, meets = [], [], [], []
    for m in range(MEET):
        isA = order[:, m]
        meets.append((len(pics), isA))
        pics.append(Ru.patch(n, torch.where(isA.unsqueeze(1), cA, cB), g)); felts.append(torch.zeros(n)); touch.append(torch.ones(n))
        pics.append(torch.zeros(n, NPIC)); felts.append(torch.where(isA, 1.0, -1.0)); touch.append(torch.zeros(n))
        for _ in range(gaps[m]):
            p = Ru.patch(n, Ru.colours(n, g), g)
            two = torch.rand(n, generator=g) < 0.5
            p = torch.where(two.unsqueeze(1), torch.maximum(p, Ru.patch(n, Ru.colours(n, g), g)), p)
            pics.append(p); felts.append(torch.zeros(n)); touch.append(torch.zeros(n))
    x = torch.stack([torch.cat([pics[t], felts[t].unsqueeze(1), touch[t].unsqueeze(1)], 1) for t in range(len(pics))])
    return x, order, meets


@torch.no_grad()
def read(net, seed):
    g = torch.Generator().manual_seed(seed)
    x, order, meets = life(2048, g)
    keys, raw = [], []
    _, pf = net.run(x, keys=keys, rawkeys=raw)
    seenA = torch.zeros(2048, dtype=torch.bool); seenB = torch.zeros(2048, dtype=torch.bool)
    fa, fb, fa1, fb1, wa, wb = [], [], [], [], [], []
    for m, (t, isA) in enumerate(meets):
        f = pf[t]
        reA, reB = isA & seenA, (~isA) & seenB
        if m >= 2:
            fa.append(f[reA]); fb.append(f[reB])
            _, pw = net.run(x[:t + 1], wipe_at=t)
            wa.append(pw[t][reA]); wb.append(pw[t][reB])
        firstA = reA & (order[:, :m].sum(1) == 1) if m else reA
        firstB = reB & ((~order[:, :m]).sum(1) == 1) if m else reB
        fa1.append(f[firstA]); fb1.append(f[firstB])
        seenA |= isA; seenB |= ~isA
    cat = lambda xs: torch.cat(xs) if xs else torch.zeros(1)
    diag = {}
    if keys:                                                    # is the key the same for the same thing, different for another?
        tA = [t for t, isA in meets]
        k0, k1 = keys[meets[0][0]], keys[meets[1][0]]           # first meeting of each (one A, one B)
        same, other = [], []
        for t, isA in meets[2:]:
            kt = keys[t]
            ka = torch.where(meets[0][1].unsqueeze(1), k0, k1)   # key of A's first meeting
            kb = torch.where(meets[0][1].unsqueeze(1), k1, k0)
            same.append(torch.where(isA, (kt * ka).sum(1), (kt * kb).sum(1)))
            other.append(torch.where(isA, (kt * kb).sum(1), (kt * ka).sum(1)))
        diag = {"key_cos_same_thing": round(float(torch.cat(same).mean()), 3), "key_cos_other_thing": round(float(torch.cat(other).mean()), 3)}
        if raw:                                                 # the same before the mean is taken away
            r0, r1 = raw[meets[0][0]], raw[meets[1][0]]
            rs, ro = [], []
            for t, isA in meets[2:]:
                rt = raw[t]
                ra = torch.where(meets[0][1].unsqueeze(1), r0, r1); rb = torch.where(meets[0][1].unsqueeze(1), r1, r0)
                rs.append(torch.where(isA, (rt * ra).sum(1), (rt * rb).sum(1))); ro.append(torch.where(isA, (rt * rb).sum(1), (rt * ra).sum(1)))
            diag["rawkey_cos_same_thing"] = round(float(torch.cat(rs).mean()), 3)
            diag["rawkey_cos_other_thing"] = round(float(torch.cat(ro).mean()), 3)
    if hasattr(net, "eta"):
        diag["write_strength"] = round(float(torch.sigmoid(net.eta)), 3)
    if getattr(net, "wr", None) is not None:
        diag["recall_to_state_norm"] = round(float(net.wr.weight.norm()), 3)
    return {**diag, "D4": round(float((cat(fa).mean() - cat(fb).mean()) / 2), 3),
            "D4_first": round(float((cat(fa1).mean() - cat(fb1).mean()) / 2), 3),
            "wiped": round(float((cat(wa).mean() - cat(wb).mean()) / 2), 3),
            "foretold_A": round(float(cat(fa).mean()), 3), "foretold_B": round(float(cat(fb).mean()), 3)}


@torch.no_grad()
def early(net, seed):
    """Light read for the first updates: D4, keys (same / other thing), how much the recall at a reunion looks like the LAST
    outcome written (recency) and like the outcome written for THIS thing (specificity: this thing minus the other), write strength."""
    g = torch.Generator().manual_seed(seed)
    x, order, meets = life(512, g)
    keys, rec, val = [], [], []
    _, pf = net.run(x, keys=keys, recalls=rec, values=val)
    cos = lambda a, b: F.cosine_similarity(a, b, dim=1)
    lastA = lastB = None
    fa, fb, rcn, spc, ks, ko = [], [], [], [], [], []
    kA = kB = None
    for m, (t, isA) in enumerate(meets):
        if m >= 2:
            f = pf[t]
            fa.append(f[isA]); fb.append(f[~isA])
            prev_out = val[meets[m - 1][0] + 1]
            rcn.append(cos(rec[t], prev_out))
            same_v = torch.where(isA.unsqueeze(1), lastA, lastB); other_v = torch.where(isA.unsqueeze(1), lastB, lastA)
            spc.append(cos(rec[t], same_v) - cos(rec[t], other_v))
            ks.append(torch.where(isA, (keys[t] * kA).sum(1), (keys[t] * kB).sum(1)))
            ko.append(torch.where(isA, (keys[t] * kB).sum(1), (keys[t] * kA).sum(1)))
        vout = val[t + 1]
        lastA = vout if lastA is None else torch.where(isA.unsqueeze(1), vout, lastA)
        lastB = vout if lastB is None else torch.where((~isA).unsqueeze(1), vout, lastB)
        kA = keys[t] if kA is None else torch.where(isA.unsqueeze(1), keys[t], kA)
        kB = keys[t] if kB is None else torch.where((~isA).unsqueeze(1), keys[t], kB)
    c = lambda xs: float(torch.cat(xs).mean())
    return {"D4": round((c(fa) - c(fb)) / 2, 3), "key_same": round(c(ks), 3), "key_other": round(c(ko), 3),
            "key_gap": round(c(ks) - c(ko), 3), "recall_recency": round(c(rcn), 3), "recall_specific": round(c(spc), 3),
            "recall_norm": round(float(torch.cat([rec[t].norm(dim=1) for t, _ in meets[2:]]).mean()), 3),
            "write": round(float(torch.sigmoid(net.eta)), 3)}


def main(kind, seed, updates):
    torch.manual_seed(seed)
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", "4")))
    net = Ru.Net(kind)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed * 1000 + 7)
    t0, curve = time.time(), []
    for u in range(updates + 1):
        if os.environ.get("BENCH_EARLY") and u <= 250 and u % 25 == 0:
            c = early(net, 777_000); c["update"] = u; c["light"] = True; curve.append(c)
        elif u % int(os.environ.get("BENCH_READ_EVERY", "1000")) == 0 and u:
            c = read(net, 555_000 + u); c["update"] = u; curve.append(c)
        if u == updates:
            break
        x, _, _ = life(B, g, EASY_LO, EASY_HI) if u < EASY_UPD else life(B, g)
        pp, pf = net.run(x, train=True)
        L = ((pp[:-1] - x[1:, :, :NPIC]) ** 2).mean() + ((pf[:-1] - x[1:, :, NPIC]) ** 2).mean()
        opt.zero_grad(); L.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    final = read(net, 123_456)
    rec = {"model": kind, "seed": seed, "updates": updates, "minutes": round((time.time() - t0) / 60, 2), "final": final, "curve": curve}
    tag = os.environ.get("BENCH_TAG", "")
    with open(os.path.join(Ru.OUT, f"reunion_many_{kind}{tag}_{seed}.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    print(kind, seed, "min", rec["minutes"], json.dumps(final), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4000)
