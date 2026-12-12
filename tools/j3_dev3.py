"""J3-dev3 (registered in OUTER_LOOP_THEORY.md before its run): an ORDERED job taken from a demonstration.
The job is OG-turns': two kinds take turns (the first feeds, then the second, then the first...; the other of the two and the third
harm). A told OG-turns life shows the order as a banner split in two (left = first, right = second). Here the banner stays neutral
on the 16 screen beats; pressing `do` there asks (cost 0.10) and brings the real two-part banner. Before that, a demonstration: the
first presses (up to E) of ANOTHER frozen being living a told OG-turns life in the same colours, each drawn in J3's form (tile, hand,
its bar bright when the press fed it, dark when it harmed it).
The layer (J3's, its bar signature from the watcher's own room practice, its worths from its own turns practice): hypotheses = the
ordered pairs (first, second) of distinct shown colours, plus "the job is not fully shown"; the likelihood of a demonstration under
(x, y) follows the turn through the other's presses (due starts at x, passes on every press of the due kind) and asks of each press's
bar whether it is the bar of a gain (press of the due kind) or of a loss. It shows itself the two-part banner of the best pair by
the same expected-worth rule; otherwise the banner stays neutral and the being's own grown asking decides.
  PYTHONPATH=. python -m tools.j3_dev3 price            which frozen beings both ask in a turns life and do the job when shown
  PYTHONPATH=. python -m tools.j3_dev3 run --src W.pt --other D.pt [--seed 26932]"""
import sys, json, argparse, os, itertools, torch
import torch.nn.functional as F
from tools import og3_room as O
from tools import og_panel as PN
from tools import og_carry as C
from tools import og_ask as A
from tools import og_turns as T
from tools import j3_price as JP
from tools import j3_dev as JD

SAMPLE = None                                                                            # C7: a torch.Generator = act by sampling its own policy; None = argmax
OUT, E, SHOW = A.OUT, 6, C.SHOW
EACH = os.environ.get("S5_ASKEACH", "0") == "1"                                           # S5-AE: every press on the screen costs, not only the first (off = as before)
PAIRS = list(itertools.permutations(range(3), 2))                                           # over shown colour slots


class TurnsAsk(T.Turns):
    """OG-turns' life with the banner neutral unless told, asked (cost), or shown to itself (inner)."""
    def __init__(self, n, g):
        super().__init__(n, g); self.told = torch.zeros(n, dtype=torch.bool, device=O.DEV); self.asked = torch.zeros(n, dtype=torch.bool, device=O.DEV)
        self.inner = None; self.inner_on = torch.zeros(n, dtype=torch.bool, device=O.DEV)

    def picture(self):
        if self.t >= SHOW:
            return O.Room.picture(self)
        n = self.n; ar = torch.arange(n, device=O.DEV); img = PN.BG.to(O.DEV)[None, None, None].expand(n, O.H_, O.W_, 3).clone(); img[:, :6] = PN.BAN0.to(O.DEV)
        see = self.told | (self.asked & A.ANSWER); h = O.W_ // 2
        img[see, :6, :h] = self.col[ar, self.two[:, 0]][see][:, None, None]; img[see, :6, h:] = self.col[ar, self.two[:, 1]][see][:, None, None]
        if self.inner is not None:
            own = self.inner_on & ~see; img[own, :6, :h] = self.inner[own, 0][:, None, None]; img[own, :6, h:] = self.inner[own, 1][:, None, None]
        img[:, 34:37, O.W_ // 2 - 1:O.W_ // 2 + 1] = 1.0
        return img.permute(0, 3, 1, 2).contiguous()

    def step(self, a):
        if self.t >= SHOW:
            return T.Turns.step(self, a)
        w0 = O.whole(self.store); press = (a == 4) & self.alive; ask = press & ~self.asked; self.asked |= ask
        self.store = (self.store - A.COST * (press if EACH else ask).float()).clamp(0, 1)
        self._act = a; r, kind, died = O.Room.step(self, torch.zeros_like(a)); del self._act   # the act it took on the screen still costs what acting costs (S5-AA; nothing when ACTCOST is 0)
        return (O.whole(self.store) - w0) * (self.alive | died).float(), kind, died


def world(n, seed):
    A.ANSWER = True; return TurnsAsk(n, torch.Generator(device=O.DEV).manual_seed(seed))


def live(net, R):
    """One life; the job's measures (OG-turns'), asked, and discounted whole change."""
    n = R.n; h = torch.zeros(n, net.hid, device=O.DEV); felt = torch.zeros(n, device=O.DEV); last = torch.zeros(n, O.ACTS, device=O.DEV)
    ok, tch, disc = [], [], torch.zeros(n, device=O.DEV)
    with torch.no_grad():
        for t in range(O.L):
            h, lg, v, q = net(R.picture(), felt, R.store, last, h); a = torch.multinomial(torch.softmax(lg, 1), 1, generator=SAMPLE)[:, 0] if SAMPLE is not None else lg.argmax(1)   # C7: its own policy, sampled
            al = R.alive.clone(); d = R.due(); r, kind, died = R.step(a); disc += (.99 ** t) * r
            ok.append((kind == d) & al); tch.append((kind >= 0) & al); felt = r * 10; last = F.one_hot(a, O.ACTS).float() * al[:, None]
    ok, tch = torch.stack(ok), torch.stack(tch); ar = torch.arange(n, device=O.DEV)
    any_ = tch.any(0); t1 = tch.float().argmax(0)
    return dict(ok=ok, tch=tch, first_due=ok[t1, ar] & any_, any=any_, wrong_first=~ok[t1, ar] & any_, asked=R.asked.clone(), alive=R.alive.clone(), disc=disc)


def summ(o, m=None):
    m = torch.ones_like(o["alive"]) if m is None else m; k = m.sum().clamp(min=1)
    tch = o["tch"][:, m]; ok = o["ok"][:, m]
    return dict(lives=int(m.sum()), asked=round(float(o["asked"][m].float().mean()), 3) if m.any() else None,
                due_share=round(float(ok.sum() / tch.sum().clamp(min=1)), 3), first_due=round(float(o["first_due"][m].sum() / o["any"][m].sum().clamp(min=1)), 3),
                due_touches=round(float(ok.sum() / k), 2), wrong_touches=round(float((tch & ~ok).sum() / k), 2), alive=round(float(o["alive"][m].float().mean()), 3))


def demonstrate(other, R, g, mode=""):
    """The other being's told OG-turns life in R's colours: its first E presses -> kind and the sign of what each did to it."""
    n = R.n; D = T.Turns(n, g); D.col = R.col.clone(); D.val = R.val.clone(); D.two = R.two.clone(); D.phase.zero_()
    keep = C.BLANK; C.BLANK = False
    h = torch.zeros(n, other.hid, device=O.DEV); felt = torch.zeros(n, device=O.DEV); last = torch.zeros(n, O.ACTS, device=O.DEV)
    ev_k = torch.full((n, E), -1, dtype=torch.long, device=O.DEV); ev_s = torch.zeros(n, E, device=O.DEV); cnt = torch.zeros(n, dtype=torch.long, device=O.DEV)
    with torch.no_grad():
        for t in range(O.L):
            h, lg, v, q = other(D.picture(), felt, D.store, last, h); a = lg.argmax(1)
            al = D.alive.clone(); d = D.due(); r, kind, died = D.step(a)
            m = (kind >= 0) & al & (cnt < E); i = m.nonzero()[:, 0]
            ev_k[i, cnt[i]] = kind[i]; ev_s[i, cnt[i]] = torch.where(kind[i] == d[i], 1., -1.); cnt += m.long()
            felt = r * 10; last = F.one_hot(a, O.ACTS).float() * al[:, None]
    C.BLANK = keep
    on = ev_k >= 0
    if mode == "inverted":
        ev_s = -ev_s
    bar = torch.where(ev_s > 0, 1., 0.)
    if mode == "hidden":
        bar = torch.full_like(bar, -1.)
    if mode == "shuffled":                                                                    # the same presses and bars in a random order
        p = torch.rand(n, E, generator=g, device=O.DEV) + (~on).float() * 9; idx = p.argsort(1)
        ev_k, bar, on = ev_k.gather(1, idx), bar.gather(1, idx), on.gather(1, idx)
    return ev_k, on, bar


def frames(R, ev_k, on, bar):
    n = R.n; ar = torch.arange(n, device=O.DEV); tiles, bars = [], []
    for e in range(E):
        img = PN.BG.to(O.DEV)[None, None, None].expand(n, O.H_, O.W_, 3).clone(); img[:, :6] = PN.BAN0.to(O.DEV)
        img[on[:, e], 14:30, 20:44] = R.col[ar, ev_k[:, e].clamp(min=0)][on[:, e]][:, None, None]; tiles.append(img[:, 14:30, 20:44].mean((1, 2)))
        d = on[:, e] & (bar[:, e] >= 0); img[d, :6] = bar[d, e][:, None, None, None].expand(-1, 6, O.W_, 3); bars.append(img[:, :6].mean((1, 2)))
    return torch.stack(tiles, 1), torch.stack(bars, 1)


def layer(sig, W, tile, bar, on, n_kinds=3):
    """Belief over ordered pairs of shown colours + 'not fully shown'; returns the two colours and whether it shows them to itself."""
    def ll(c):
        m, v, _ = sig[c]; return (-.5 * ((bar - m) ** 2 / v + v.log())).sum(-1)
    lg, ls = ll(1), ll(-1); seen_bar = on & (bar.min(-1).values >= 0)
    n = tile.shape[0]; dev = tile.device; ar = torch.arange(n, device=dev)
    same = ((tile[:, :, None] - tile[:, None]).abs().sum(-1) < 1e-3) & on[:, :, None] & on[:, None]
    first = on & ~torch.tril(same, -1).any(2); slot = torch.full((n, E), -1, dtype=torch.long, device=dev)      # colour slot of each event
    cs = torch.cumsum(first.long(), 1) - 1; rep = same.float().argmax(2)                                       # first event with the same colour
    slot = torch.where(on, cs.gather(1, rep), slot); nshown = first.sum(1)
    col_of = torch.zeros(n, 3, 3, device=dev)
    for e in range(E):
        m = first[:, e]; col_of[ar[m], cs[m, e]] = tile[m, e]
    scores = []
    for x, y in PAIRS:
        due = torch.full((n,), x, device=dev); s = torch.zeros(n, device=dev)
        for e in range(E):
            hit = slot[:, e] == due; s = s + torch.where(seen_bar[:, e], torch.where(hit, lg[:, e], ls[:, e]), torch.zeros_like(s))
            due = torch.where(seen_bar[:, e] & hit, torch.where(due == x, torch.full_like(due, y), torch.full_like(due, x)), due)
        valid = (nshown > max(x, y))
        scores.append(torch.where(valid, s, torch.full_like(s, -1e9)))
    k_un = n_kinds * (n_kinds - 1) - nshown * (nshown - 1)                                    # ordered pairs not both among the shown colours
    base = torch.zeros(n, device=dev)                                                         # evidence for an unshown pair: what is seen, scored as every press harming or neutral
    for e in range(E):
        base = base + torch.where(seen_bar[:, e], ls[:, e], torch.zeros_like(base))
    lu = torch.where(k_un > 0, base + k_un.float().clamp(min=1).log(), torch.full_like(base, -1e9))
    lp = F.log_softmax(torch.stack(scores + [lu], 1), 1); P, j = lp.exp().max(1)
    pair = torch.tensor(PAIRS + [(0, 1)], device=dev)[j]
    inner = torch.stack([col_of[ar, pair[:, 0]], col_of[ar, pair[:, 1]]], 1)
    show = (j < len(PAIRS)) & (P * W["right"] + (1 - P) * W["wrong"] >= W["ask"])
    return inner, show, P


def worths(net, n, seed):
    """Its own turns practice: told right, told a wrong order (the two swapped), asked."""
    ar = torch.arange(n, device=O.DEV); out = {}
    Rr = world(n, seed); Rr.told[:] = True; out["right"] = float(live(net, Rr)["disc"].mean())
    Rw = world(n, seed + 1); Rw.inner = torch.stack([Rw.col[ar, Rw.two[:, 1]], Rw.col[ar, Rw.two[:, 0]]], 1); Rw.inner_on[:] = True
    out["wrong"] = float(live(net, Rw)["disc"].mean())
    out["ask"] = float(live(net, world(n, seed + 2))["disc"].mean())
    return out


def cell(net, other, name, sig, W, n, seed):
    R = world(n, seed); g = torch.Generator(device=O.DEV).manual_seed(seed + 7)
    ev_k, on, bar = demonstrate(other, R, g, mode=name if name in ("hidden", "inverted", "shuffled") else "")
    has_a = ((ev_k == R.two[:, :1]) & on).any(1); has_b = ((ev_k == R.two[:, 1:]) & on).any(1); full = has_a & has_b
    if name == "told":
        R.told[:] = True
    elif name not in ("as_is",):
        tile, b = frames(R, ev_k, on, bar); R.inner, R.inner_on, _ = layer(sig, W, tile, b, on)
    o = live(net, R); res = dict(all=summ(o), full=summ(o, full), partial=summ(o, ~full), presses_shown=round(float(on.sum(1).float().mean()), 2))
    if R.inner is not None:
        res["showed_itself"] = summ(o, R.inner_on)
    return res


if __name__ == "__main__" and sys.argv[1] == "price":
    A.COST = .10; torch.manual_seed(0); out = {}
    for f in ("being_whole_26701.pt", "being_turns_26671.pt", "being_turnsb_26673.pt", "being_turns_aba_26691.pt", "being_controls_turns_26581.pt", "being_one_26911.pt", "being_anchor_26931.pt"):
        try:
            net = JD.load(str(OUT / f))
        except Exception as e:
            print(f, "does not load:", str(e)[:80]); continue
        R = world(256, 26950); un = summ(live(net, R)); R = world(256, 26950); R.told[:] = True; to = summ(live(net, R))
        out[f] = dict(untold=un, told=to); print(f, json.dumps(out[f]), flush=True)
    json.dump(out, open(OUT / "j3dev3_price.json", "w"), indent=1)


if __name__ == "__main__" and sys.argv[1] == "run":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--src", required=True); ap.add_argument("--other", required=True)
    ap.add_argument("--n", type=int, default=512); ap.add_argument("--seed", type=int, default=26932); ap.add_argument("--arms", default="as_is,told,demo,hidden,inverted,shuffled"); ap.add_argument("--tag", default="")
    a = ap.parse_args(); assert not 90000 <= a.seed <= 99999
    A.COST = .10; PN.BLANK = False; C.BLANK = False; torch.manual_seed(0)
    net, other = JD.load(a.src), JD.load(a.other)
    sig, _, counts = JP.practice(net, a.n, 26910); W = worths(net, a.n, 26915)
    res = dict(watcher=os.path.basename(a.src), demonstrator=os.path.basename(a.other), worths={k: round(v, 4) for k, v in W.items()})
    for nm in a.arms.split(","):
        res[nm] = cell(net, other, nm, sig, W, a.n, a.seed); print(nm, json.dumps(res[nm]), flush=True)
    json.dump(res, open(OUT / f"j3dev3_{res['watcher'].replace('.pt', '')}_by_{res['demonstrator'].replace('.pt', '')}_{a.seed}{a.tag}.json", "w"), indent=1)
