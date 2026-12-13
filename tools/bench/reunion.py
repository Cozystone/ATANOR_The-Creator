"""Met once, used when met again - a side benchmark (main session's request 12-12, Astra's suggestion). NOT the being. CPU only.

A stream of pictures only (an 8 x 5 grid, 3 colour channels; no numbers that name things), its felt change, and whether it touched.
One life: an object A of a never-seen colour appears at a random place (size 1 or 2) and is touched -> its body changes by s1 = +1 or -1
-> GAP beats of other scenes (one or two patches of new random colours, not touched) -> A, or a never-seen B, appears at an independent
place and size and is touched -> the body changes (A: s1 again; B: +1 or -1 at random). The learner only foretells its next senses
(picture and felt, two streams weighted alike); no reward, no choice. Read: what it foretells for the felt change at the moment of the
second touch.
Models, all one GRU cell of 128 units:
  gru     plain
  fast    + the present fast share: a copy on the felt foretelling learns within the life from its own felt miss (normalised delta
          rule, step set by surprise as in the room), no gradient through it
  assoc   + a small differentiable associative memory: key k = normalise(Wk [x, h]) (32), recall r = M k (16) fed into the cell, write
          M <- M + eta (v - M k) k^T with v = Wv [x, h] and eta learnt, gradient flowing through the writes of the life
Reads at gaps 1 / 8 / 32 / 64 / 128 (2,048 lives each, never-seen colours):
  disc     (foretold | A, s1=+1 - foretold | A, s1=-1) / 2   - ideal 1: follows what that thing did the first time, flips if it flipped
  wiped    the same with its past erased just before the second meeting (state, fast copy and memory set to zero) - must be about 0
  confuse  the same split for B (a new thing) by what A had done - ideal 0: does not lend A's outcome to a different thing
  level    mean foretold for B - the room's being foretold about +.3 for every kind
The felt foretelling is read from the state alone (Linear(state)), so the slow side can tell things apart through its state.
Added 12-13 (main session: the room's wiring differs in two places), associative variants:
  room      recall added to the state, h = cell(x, h + Wr r), Wr starting at zero; written with the PREVIOUS beat's key:
            M += s(eta) (Wv[x_t, h_t] - M k_{t-1}) k_{t-1}^T (in the room the outcome comes the beat after the thing, when it is gone);
            key k_t = normalise(Wk[x_t, h_{t-1}])
  roompic   room, the key from the picture only
  roomwr    room, Wr with an ordinary starting value
  (assoc = the bench wiring: recall into the cell's input, written with the present key)
  inprev    recall into the cell's input, written with the previous beat's key   (12-13, to split the two differences)
  statecur  recall added to the state (Wr from zero), written with the present key
  assocmean   assoc, the key's common part taken away: k = normalise(z - m), z = Wk[x_t, h_{t-1}], m a slow running mean of z
              (no gradient; like adapting to what is always there). 12-13, main session's candidate for seeds that never start.
  assocmeanv  assocmean, and the value the same way (v - its slow running mean)
  The bench's timing already matches the room: the thing is seen and touched on beat t, its outcome comes on beat t+1, when the
  picture is empty.
  python tools/bench/reunion.py <gru|fast|assoc> <seed> [updates]
"""
import json, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
import torch.nn as nn
import torch.nn.functional as F

GW, GH, C, H, B = 8, 5, 3, 128, 256
NPIC = GW * GH * C
GAPS = [1, 8, 32, 64, 128]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


YY = torch.arange(GH).view(1, GH, 1)
XX = torch.arange(GW).view(1, 1, GW)


def patch(n, colour, g, size=None):
    sz = (torch.randint(1, 3, (n,), generator=g) if size is None else size).view(n, 1, 1)
    y = torch.randint(0, GH - 1, (n,), generator=g).view(n, 1, 1)
    x = torch.randint(0, GW - 1, (n,), generator=g).view(n, 1, 1)
    mask = ((YY >= y) & (YY < y + sz) & (XX >= x) & (XX < x + sz)).float().unsqueeze(3)    # (n, GH, GW, 1)
    return (mask * colour.view(n, 1, 1, C)).reshape(n, -1)


def colours(n, g):
    return 0.2 + 0.8 * torch.rand(n, C, generator=g)


def life(n, gap, g, same=None):
    """Returns per-beat inputs (pic, felt, touched), the felt that follows each beat, and the second-meeting facts."""
    cA, cB = colours(n, g), colours(n, g)
    s1 = torch.randint(0, 2, (n,), generator=g).float() * 2 - 1
    isA = (torch.rand(n, generator=g) < 0.5) if same is None else torch.full((n,), bool(same))
    sB = torch.randint(0, 2, (n,), generator=g).float() * 2 - 1
    s2 = torch.where(isA, s1, sB)
    pics, felts, touch = [], [], []
    pics.append(patch(n, cA, g)); felts.append(torch.zeros(n)); touch.append(torch.ones(n))          # first touch
    pics.append(torch.zeros(n, NPIC)); felts.append(s1); touch.append(torch.zeros(n))                 # its body changes
    for _ in range(gap):                                                                              # other scenes
        p = patch(n, colours(n, g), g)
        two = torch.rand(n, generator=g) < 0.5
        p = torch.where(two.unsqueeze(1), torch.maximum(p, patch(n, colours(n, g), g)), p)
        pics.append(p); felts.append(torch.zeros(n)); touch.append(torch.zeros(n))
    second = torch.where(isA.unsqueeze(1), cA, cB)
    pics.append(patch(n, second, g)); felts.append(torch.zeros(n)); touch.append(torch.ones(n))      # second meeting, touched
    pics.append(torch.zeros(n, NPIC)); felts.append(s2); touch.append(torch.zeros(n))
    T = len(pics)
    x = torch.stack([torch.cat([pics[t], felts[t].unsqueeze(1), touch[t].unsqueeze(1)], 1) for t in range(T)])   # (T, n, NPIC+2)
    return x, s1, isA, T - 2


class Net(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.K, self.V = 32, 16
        self.recall_in = kind in ("assoc", "inprev", "assocmean", "assocmeanv")
        self.write_prev = kind.startswith("room") or kind == "inprev"
        nin = NPIC + 2 + (self.V if self.recall_in else 0)
        self.cell = nn.GRUCell(nin, H)
        if kind.startswith("room") or kind in ("inprev", "statecur"):
            self.wk = nn.Linear(NPIC if kind == "roompic" else NPIC + 2 + H, self.K)
            self.wv = nn.Linear(NPIC + 2 + H, self.V)
            self.eta = nn.Parameter(torch.tensor(0.0))
            self.wr = nn.Linear(self.V, H, bias=False)
            if kind != "roomwr":
                nn.init.zeros_(self.wr.weight)
            if kind == "inprev":
                self.wr = None
        self.pic = nn.Linear(H, NPIC)
        self.felt = nn.Linear(H, 1)
        if kind in ("assoc", "assocmean", "assocmeanv"):
            self.wk = nn.Linear(NPIC + 2 + H, self.K)
            self.wv = nn.Linear(NPIC + 2 + H, self.V)
            self.eta = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("mbar", torch.tensor(0.3))
        self.register_buffer("zbar", torch.zeros(self.K))
        self.register_buffer("vbar", torch.zeros(self.V))

    def run(self, x, wipe_at=None, train=False, keys=None, rawkeys=None, recalls=None, values=None):
        T, n = x.shape[0], x.shape[1]
        h = torch.zeros(n, H)
        kprev = torch.zeros(n, self.K)
        Fw = torch.zeros(n, H)
        M = torch.zeros(n, self.V, self.K)
        preds_pic, preds_felt = [], []
        for t in range(T):
            if wipe_at is not None and t == wipe_at:
                h, Fw, M = torch.zeros_like(h), torch.zeros_like(Fw), torch.zeros_like(M)
            xt = x[t]
            if self.kind.startswith("room") or self.kind in ("inprev", "statecur"):
                kin = xt[:, :NPIC] if self.kind == "roompic" else torch.cat([xt, h], 1)
                k = F.normalize(self.wk(kin), dim=1)
                r = torch.einsum("nvk,nk->nv", M, k)
                h = self.cell(torch.cat([xt, r], 1), h) if self.recall_in else self.cell(xt, h + self.wr(r))
                v = self.wv(torch.cat([xt, h], 1))
                kw = kprev if self.write_prev else k
                M = M + torch.sigmoid(self.eta) * torch.einsum("nv,nk->nvk", v - torch.einsum("nvk,nk->nv", M, kw), kw)
                kprev = k
                if keys is not None:
                    keys.append(k.detach())
            elif self.kind in ("assoc", "assocmean", "assocmeanv"):
                z = self.wk(torch.cat([xt, h], 1))
                if self.kind != "assoc":
                    if train:
                        self.zbar.mul_(0.999).add_(0.001 * z.detach().mean(0))
                    k = F.normalize(z - self.zbar, dim=1)
                else:
                    k = F.normalize(z, dim=1)
                if keys is not None:
                    keys.append(k.detach())
                    if rawkeys is not None:
                        rawkeys.append(F.normalize(z, dim=1).detach())
                r = torch.einsum("nvk,nk->nv", M, k)
                h = self.cell(torch.cat([xt, r], 1), h)
                v = self.wv(torch.cat([xt, h], 1))
                if recalls is not None:
                    recalls.append(r.detach()); values.append(v.detach())
                if self.kind == "assocmeanv":
                    if train:
                        self.vbar.mul_(0.999).add_(0.001 * v.detach().mean(0))
                    v = v - self.vbar
                M = M + torch.sigmoid(self.eta) * torch.einsum("nv,nk->nvk", v - torch.einsum("nvk,nk->nv", M, k), k)
            else:
                h = self.cell(xt, h)
            f = self.felt(h).squeeze(1)
            if self.kind == "fast":
                f = f + (Fw * h).sum(1)
            preds_pic.append(self.pic(h)); preds_felt.append(f)
            if self.kind == "fast" and t + 1 < T:                    # learn its own felt miss once the next felt is in
                with torch.no_grad():
                    err = x[t + 1, :, NPIC] - f
                    eta = err.abs() / (err.abs() + self.mbar)
                    if train:
                        self.mbar.mul_(0.999).add_(0.001 * err.abs().mean())
                    Fw = Fw + (eta * err / ((h * h).sum(1) + 1)).unsqueeze(1) * h.detach()
        return torch.stack(preds_pic), torch.stack(preds_felt)


@torch.no_grad()
def read(net, seed):
    res = {}
    for gap in GAPS:
        g = torch.Generator().manual_seed(seed + gap)
        x, s1, isA, tr = life(2048, gap, g)
        _, pf = net.run(x)
        _, pw = net.run(x, wipe_at=tr)
        fA, fB, wA = pf[tr][isA], pf[tr][~isA], pw[tr][isA]
        sA, sB = s1[isA], s1[~isA]
        res[str(gap)] = {"disc": round(float((fA[sA > 0].mean() - fA[sA < 0].mean()) / 2), 3),
                         "wiped": round(float((wA[sA > 0].mean() - wA[sA < 0].mean()) / 2), 3),
                         "confuse": round(float((fB[sB > 0].mean() - fB[sB < 0].mean()) / 2), 3),
                         "level": round(float(fB.mean()), 3)}
    return res


def main(kind, seed, updates):
    torch.manual_seed(seed)
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", "4")))
    net = Net(kind)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed * 1000 + 7)
    t0, curve = time.time(), []
    for u in range(updates + 1):
        if u % 1000 == 0 and u:
            c = read(net, 555_000 + u); c["update"] = u; curve.append(c)
        if u == updates:
            break
        gap = GAPS[int(torch.randint(0, len(GAPS), (1,), generator=g))]
        x, _, _, _ = life(B, gap, g)
        pp, pf = net.run(x, train=True)
        L = ((pp[:-1] - x[1:, :, :NPIC]) ** 2).mean() + ((pf[:-1] - x[1:, :, NPIC]) ** 2).mean()   # two streams alike
        opt.zero_grad(); L.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    final = read(net, 123_456)
    rec = {"model": kind, "seed": seed, "updates": updates, "minutes": round((time.time() - t0) / 60, 2), "final": final, "curve": curve}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"reunion_{kind}_{seed}.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    print(kind, seed, "min", rec["minutes"], json.dumps(final), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4000)
