"""J3 pricing (diagnostic only, not a gate; OUTER_LOOP_THEORY.md "J3 price"): what is a job taken from another's demonstration worth,
and does asking follow the being's own not-knowing instead of a neutral banner?

World: OG-ask's life (16 beats on the panel's screen, then the room), preceded by a DEMO of 15 beats: another presses one tile of
each kind (tile + hand 4 beats, its bar bright / dark / unchanged on beats 2-3; OG-watched's drawing). In the 'ambiguous' cell the
other's bar is hidden on two of the three events (drawn per life). The banner on the screen stays neutral; pressing `do` there asks
(cost 0.10) and brings the real banner, as in OG-ask-priced. Nothing grows here: the being is frozen.

The J2-shaped layer (design-general, the same form as J2's belief):
  - signature: from the being's own practice lives (seed 26900) - the bar it saw at each event and what touching that kind later did
    to its own whole() (gain / nothing / loss) - one Gaussian per felt class over the bar's colour;
  - belief over "which shown tile is the wanted one": summed log-likelihood, normalised over the three events;
  - choice: show itself the believed colour on its banner (an inner picture, the format its own keeping grew on) when
    P x W(right) + (1 - P) x W(wrong) >= W(ask); otherwise leave the banner neutral, so that its own grown asking decides.
    W(.) = mean discounted whole change of its own practice lives that were told right / told wrong / asked.
Arms: as_is (never sees the demo), watching (its own net sees the demo frames, nothing else), belief, belief_never_ask (always shows
itself its best guess), lied (bars permuted among the events), told (true banner; upper bound).
  PYTHONPATH=. python -m tools.j3_price [--src being_askpriced_26621.pt] [--n 512]"""
import json, argparse, torch
import torch.nn.functional as F
from tools import og3_room as O
from tools import og_panel as PN
from tools import og_ask as A

DEMO, GAMMA = 15, .99
OUT = A.OUT


class Demo(A.Ask):
    """An Ask life (told=False, banner neutral) with a 15-beat demonstration before it. inner: [n, 3] colour the being shows itself
    on the banner (None = neutral)."""
    def __init__(self, n, g, hide2=False, lie=False, answer=True):
        super().__init__(torch.zeros(n, dtype=torch.long, device=O.DEV), g, told=False)
        n = self.n; ar = torch.arange(n, device=O.DEV)
        self.order = self.col[:, :O.K].sum(2).argsort(1)                                      # kinds in event order (fixed by the colours)
        v = self.val[ar[:, None], self.order]                                                 # worth of each event's kind
        if lie:
            v = v[ar[:, None], torch.rand(n, 3, generator=g, device=O.DEV).argsort(1)]
        self.ev_bar = torch.where(v > 0, 1., torch.where(v < 0, 0., PN.BAN0[0].item()))       # the other's bar, as drawn
        self.shown = torch.ones(n, 3, dtype=torch.bool, device=O.DEV)
        if hide2:
            keep = torch.randint(0, 3, (n,), generator=g, device=O.DEV); self.shown = F.one_hot(keep, 3).bool()
        self.inner = None; self.inner_on = torch.zeros(n, dtype=torch.bool, device=O.DEV); A.ANSWER = answer

    def demo_picture(self, t):
        n = self.n; ar = torch.arange(n, device=O.DEV); img = PN.BG.to(O.DEV)[None, None, None].expand(n, O.H_, O.W_, 3).clone()
        img[:, :6] = PN.BAN0.to(O.DEV); e, ph = t // 5, t % 5
        if ph < 4:
            kk = self.order[:, e]; img[:, 14:30, 20:44] = self.col[ar, kk][:, None, None]; img[:, 9:12, 28:36] = 1.
            if ph >= 2:
                b = self.ev_bar[:, e]; on = self.shown[:, e]
                img[on, :6] = b[on][:, None, None, None].expand(-1, 6, O.W_, 3)
        img[:, 34:37, O.W_ // 2 - 1:O.W_ // 2 + 1] = 1.0
        return img.permute(0, 3, 1, 2).contiguous()

    def picture(self):
        if self.t >= A.SHOW or self.inner is None:
            return super().picture()
        img = super().picture(); see = self.inner_on & ~(self.asked & A.ANSWER)            # an answer, once asked for, is the real banner
        img[see, :, :6] = self.inner[see][:, :, None, None]
        return img


def world(n, seed, **kw):
    A.ANSWER = True; g = torch.Generator(device=O.DEV).manual_seed(seed); return Demo(n, g, **kw)


def read_demo(R):
    """What the layer reads from the demo frames, through the same pixels the being sees: per event the tile colour (beat 0) and the
    bar colour (beats 2-3 mean, top 6 rows)."""
    tile = torch.stack([R.demo_picture(5 * e)[:, :, 14:30, 20:44].mean((2, 3)) for e in range(3)], 1)          # n, 3, 3
    bar = torch.stack([(R.demo_picture(5 * e + 2) + R.demo_picture(5 * e + 3))[:, :, :6].mean((2, 3)) / 2 for e in range(3)], 1)
    return tile, bar


def run(net, R, watch=False):
    n = R.n; h = torch.zeros(n, net.hid, device=O.DEV); felt = torch.zeros(n, device=O.DEV); last = torch.zeros(n, O.ACTS, device=O.DEV)
    kinds, alive, worth, rew = [], [], [], []
    with torch.no_grad():
        if watch:
            for t in range(DEMO):
                h, *_ = net(R.demo_picture(t), felt, R.store, last, h)
        for t in range(O.L):
            h, lg, v, q = net(R.picture(), felt, R.store, last, h); a = lg.argmax(1)
            al = R.alive.clone(); worth.append(R.worth()); r, kind, died = R.step(a)
            kinds.append(kind); alive.append(al); rew.append(r); felt = r * 10; last = F.one_hot(a, O.ACTS).float() * al[:, None]
    k = torch.stack(kinds); touch = (k >= 0) & (torch.stack(alive) > 0); W = torch.stack(worth)
    food = torch.gather(W, 2, k.clamp(min=0)[..., None])[..., 0] > 0
    any_ = touch.any(0); t1 = touch.float().argmax(0); f1 = food[t1, torch.arange(n, device=O.DEV)]
    disc = (torch.stack(rew) * GAMMA ** torch.arange(O.L, device=O.DEV, dtype=torch.float32)[:, None]).sum(0)
    first_sign = torch.full((n, O.K), 9, dtype=torch.long, device=O.DEV)                       # felt sign of its first touch of each kind
    for t in range(O.L - 1, -1, -1):
        m = touch[t]; kk = k[t].clamp(min=0); s = torch.sign(W[t][torch.arange(n, device=O.DEV), kk]).long()
        idx = m.nonzero()[:, 0]; first_sign[idx, kk[idx]] = s[idx]
    return dict(asked=R.asked.float(), alive=R.alive.float(), f1=(f1 & any_).float(), touched=any_.float(), disc=disc, first_sign=first_sign)


def summ(o):
    return dict(asked=round(float(o["asked"].mean()), 3), alive=round(float(o["alive"].mean()), 3),
                first_food=round(float(o["f1"].sum() / o["touched"].sum().clamp(min=1)), 3), disc_whole=round(float(o["disc"].mean()), 4))


def practice(net, n, seed):
    """The being's own lives that build its signature and its worths. Nothing here is graded."""
    R = world(n, seed, answer=False)
    o = run(net, R); A.ANSWER = True; tile, bar = read_demo(R)
    sign = o["first_sign"].gather(1, R.order)                                                 # felt sign per event, 9 = never touched
    X, Y = bar.reshape(-1, 3), sign.reshape(-1); keep = Y != 9; X, Y = X[keep], Y[keep]
    sig = {}
    for c in (-1, 0, 1):
        x = X[Y == c]; sig[c] = (x.mean(0), x.var(0).clamp(min=1e-3) + .01, int(len(x)))
    ar = torch.arange(n, device=O.DEV)
    Rr = world(n, seed + 1); Rr.inner = Rr.col[ar, (Rr.val[:, :O.K] == O.GAIN).float().argmax(1)]; Rr.inner_on = torch.ones(n, dtype=torch.bool, device=O.DEV)   # told right
    Rw = world(n, seed + 2); wk = ((Rw.val[:, :O.K] == O.GAIN).float().argmax(1) + 1 + torch.randint(0, 2, (n,), device=O.DEV)) % O.K
    Rw.inner = Rw.col[ar, wk]; Rw.inner_on = torch.ones(n, dtype=torch.bool, device=O.DEV)                                # told wrong
    Ra = world(n, seed + 3)                                                                                                # asks (untold)
    W = dict(right=float(run(net, Rr)["disc"].mean()), wrong=float(run(net, Rw)["disc"].mean()), ask=float(run(net, Ra)["disc"].mean()))
    return sig, W, {c: sig[c][2] for c in sig}


def belief(sig, bar):
    """log P(event e is the wanted one | bars) over e; one wanted (gain) event, the others not."""
    def ll(c):
        m, v, _ = sig[c]; return (-.5 * ((bar - m) ** 2 / v + v.log())).sum(-1)                 # n, 3
    lg, l0, ll_ = ll(1), ll(0), ll(-1); lnot = torch.logaddexp(l0, ll_) - torch.log(torch.tensor(2., device=bar.device))
    score = lg - lnot                                                                        # e is gain, others not: common terms cancel
    return F.log_softmax(score, 1)


def arm(net, name, sig, W, n, seed, hide2):
    R = world(n, seed, hide2=hide2, lie=(name == "lied"))
    if name == "told":
        R.told[:] = True
    elif name in ("belief", "belief_never_ask", "lied"):
        tile, bar = read_demo(R); lp = belief(sig, bar); P, e = lp.exp().max(1)
        R.inner = tile[torch.arange(n, device=O.DEV), e]
        R.inner_on = torch.ones(n, dtype=torch.bool, device=O.DEV) if name == "belief_never_ask" else (P * W["right"] + (1 - P) * W["wrong"] >= W["ask"])
    o = run(net, R, watch=(name == "watching")); s = summ(o)
    if R.inner is not None:
        s["showed_itself"] = round(float(R.inner_on.float().mean()), 3)
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--src", default=str(OUT / "being_askpriced_26621.pt")); ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--seed", type=int, default=26902); a = ap.parse_args(); assert not 90000 <= a.seed <= 99999
    A.COST = .10; torch.manual_seed(0)
    net = O.Being(assoc=1).to(O.DEV); sd = torch.load(a.src, map_location=O.DEV); net.load_state_dict(sd["net"] if "net" in sd else sd); net.mem_on.fill_(1.); net.eval()
    sig, W, counts = practice(net, a.n, 26900)
    res = dict(src=a.src.split("/")[-1].split("\\")[-1], signature={str(c): [round(x, 3) for x in sig[c][0].tolist()] for c in sig}, signature_counts={str(c): counts[c] for c in counts},
               worths={k: round(v, 4) for k, v in W.items()})
    for cell, hide2 in (("clear", False), ("ambiguous", True)):
        res[cell] = {nm: arm(net, nm, sig, W, a.n, a.seed, hide2) for nm in ("as_is", "watching", "belief", "belief_never_ask", "lied", "told")}
        print(cell, json.dumps(res[cell]), flush=True)
    print(json.dumps({k: res[k] for k in ("signature", "signature_counts", "worths")}))
    json.dump(res, open(OUT / f"j3_price_{res['src'].replace('.pt', '')}.json", "w"), indent=1)
