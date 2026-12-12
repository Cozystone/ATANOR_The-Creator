"""Core bench C0 (registered in OUTER_LOOP_THEORY.md before any run; founder 2026-12-08: «핵 자체에 집중해 ... 인간 뇌처럼 사고하는
구조라면 줄을 수 있지 않니»). The thinking core without a body: no picture, no eye, no room - a stream of numbers.
What ledger D wrote into layers by hand for J3 is here left entirely to the core and to whole():
  no hypothesis space, no rule of the job, no reading at fixed places, no belief painted in, no number of kinds, no rule for asking.
A life (48 beats). K kinds (3-5, drawn a life), each a random colour (3 numbers, new every life). A hidden ordered pair (x, y):
pressing the due kind feeds and passes the turn to the other; any other press harms. The store drains every beat.
  beats 0-5  : it WATCHES another's six presses - the pressed kind's colour and whether that press fed (+1) or harmed (-1) the other
               (the other presses the due kind 85% of the time). Modes: shown / hidden (outcomes not visible) / shuffled (order
               scrambled) / none.
  beats 6-47 : kinds come by one a beat (colour). Acts: pass, press, ask. Asking (once, cost .10) brings the two colours of the job
               in order, from then on. A told life has them from beat 0.
Reward: the change of whole(store) only. Core: one GRU cell of `hid` units. Arms: plain actor-critic on that reward (C0, C0b with
--mem); + foretelling its next input beside it (--foretell: C0c / C0d); no learnt policy - the act is drawn by the feeling it
foretells for each act (--imagine: C0e), at a sharpness set by its own running miss (--precision: C0f). In the --imagine arms
the policy and value heads are unused.
  PYTHONPATH=. python -m tools.core_c0 --hid 64 [--updates 4000] [--seed 27301]"""
import math, argparse, json, time, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path

import os
DEV = os.environ.get("C0_DEV", "cuda" if torch.cuda.is_available() else "cpu")
T, E, GAIN, HARM, DRAIN, COST = 48, 6, .12, .12, .012, .10
OUT = Path(__file__).resolve().parent / "results" / "core_c0"; OUT.mkdir(parents=True, exist_ok=True)
whole = lambda s: 1 - (1 - s) ** 2
FORETELL = 0.
IMAGINE = False
PRECISION = False
COLMODE = "plain"
MASKED = False
ADAPT = False
LONG = 0.
BOTH = False
FARDET = False
ONE = False
SURP = 0.
KEEP = 0.                                                                         # C17: two speeds in the same weights - a slow self trails the fast one (decay KEEP); the fast self must keep what the slow self's state holds readable
SLOW = None
SIGNS = False                                                                     # C18: the banner does not show the two colours themselves but a fixed arbitrary sign for each colour family (a word it has to learn)
HOLD = False                                                                      # C18: four ordered sign pairs are never given while it grows
PROTO5 = torch.tensor([[.9, .1, .1], [.1, .9, .1], [.1, .1, .9], [.9, .9, .1], [.6, .1, .9]])   # five colour families (kind k is always of family k, with a little spread)
SIGN5 = torch.tensor([[.2, .8, .5], [.7, .3, .9], [.9, .6, .2], [.1, .4, .1], [.5, .9, .8]])    # their signs: fixed, arbitrary, unrelated to the colours
HELD = ((0, 1), (1, 2), (2, 3), (3, 4))                                           # held-out ordered pairs (each sign still met in both places in other pairs; no reversed pair is held)
BLINK = 0.                                                                        # C14: its senses blank for 1-3 beats now and then (channels 0:15; its body - felt, store, last act - is always felt); it still foretells the real next input
AHEAD = 0                                                                         # C12: it foretells what it will feel over the next AHEAD beats from its state and its act now (shapes its state)


def adapt(x, st):
    """C3: the eye adapts (a property of the sensor, nothing of the task). Every colour that arrives this life - whichever line it
    comes on - adds to one running mean (per colour channel) and one running spread; each colour is then reported relative to them."""
    cols = x[:, [1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13]].view(-1, 4, 3); on = torch.stack([x[:, 0], (x[:, 5:8].abs().sum(1) > 0).float(), x[:, 14], x[:, 14]], 1)[..., None]
    if "n" not in st:
        st["n"] = torch.zeros(x.shape[0], 1, device=x.device); st["s"] = torch.zeros(x.shape[0], 3, device=x.device); st["q"] = torch.zeros(x.shape[0], 1, device=x.device); st["b"] = torch.zeros(x.shape[0], device=x.device)
    new = on.clone()
    if ADAPT == "arrive":                                                               # a standing sight (the banner) counts once, when it arrives - else it would pull the mean onto the job's own colours
        new[:, 2:] = (x[:, 14] * (1 - st["b"]))[:, None, None]; st["b"] = torch.maximum(st["b"], x[:, 14])
    st["n"] = st["n"] + new.sum(1); st["s"] = st["s"] + (cols * new).sum(1); mu = st["s"] / st["n"].clamp(min=1); st["q"] = st["q"] + ((cols ** 2) * new).sum((1, 2))[:, None]
    var = (st["q"] / st["n"].clamp(min=1) - (mu ** 2).sum(1, keepdim=True)) / 3; sd = var.clamp(min=1e-6).sqrt()
    c = (.5 + .289 * (cols - mu[:, None]) / sd[:, None]) * on; x = x.clone(); x[:, [1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13]] = c.reshape(-1, 12); return x


class Life:
    def __init__(s, n, g, mode="shown", told=None, colmode=None):
        s.n, s.g, s.t = n, g, 0; ar = torch.arange(n, device=DEV); s.ar = ar
        s.K = torch.randint(3, 6, (n,), generator=g, device=DEV); s.col = torch.rand(n, 5, 3, generator=g, device=DEV)
        cm = COLMODE if colmode is None else colmode
        if cm == "varied":                                                              # C1: every life has its own family of colours (its own offset and spread)
            s.col = (torch.rand(n, 1, 1, generator=g, device=DEV) * 4 - 2) + (torch.rand(n, 1, 1, generator=g, device=DEV) * 1.7 + .3) * s.col
        elif cm == "far":                                                               # read only: colours where it has never lived
            s.col = s.col + 8.
        elif cm == "alike":                                                             # read only: the life's kinds are all near one another
            s.col = torch.rand(n, 1, 3, generator=g, device=DEV) * .8 + .2 * s.col
        elif cm == "clus":                                                              # read only: two tight clumps far apart (a whole-life spread cannot bring out what is inside a clump)
            s.col = torch.rand(n, 2, 3, generator=g, device=DEV)[:, [0, 1, 0, 1, 0]] + .15 * s.col
        p = torch.rand(n, 5, generator=g, device=DEV) + (torch.arange(5, device=DEV)[None] >= s.K[:, None]).float() * 9; o = p.argsort(1); s.two = o[:, :2]   # x, y among the life's kinds
        if SIGNS:
            s.col = PROTO5.to(DEV)[None] + .08 * torch.randn(n, 5, 3, generator=g, device=DEV)
        if HOLD:                                                                        # a held-out pair is turned round (its reverse is never held), before the other's presses are drawn
            hm = torch.zeros(n, dtype=torch.bool, device=DEV)
            for hx, hy in HELD:
                hm |= (s.two[:, 0] == hx) & (s.two[:, 1] == hy)
            if HOLD == "redraw":                                                        # C18b: a held-out pair is drawn again (not turned round), so its reverse is met no more often than any other pair
                for _ in range(6):
                    if not hm.any():
                        break
                    p2 = torch.rand(n, 5, generator=g, device=DEV) + (torch.arange(5, device=DEV)[None] >= s.K[:, None]).float() * 9; s.two = torch.where(hm[:, None], p2.argsort(1)[:, :2], s.two)
                    hm = torch.zeros(n, dtype=torch.bool, device=DEV)
                    for hx, hy in HELD:
                        hm |= (s.two[:, 0] == hx) & (s.two[:, 1] == hy)
            s.two = torch.where(hm[:, None], s.two.flip(1), s.two)
        s.phase = torch.zeros(n, dtype=torch.long, device=DEV); s.store = torch.full((n,), .5, device=DEV); s.asked = torch.zeros(n, dtype=torch.bool, device=DEV)
        s.told = torch.zeros(n, dtype=torch.bool, device=DEV) if told is None else told.clone(); s.mode = mode; s.deaf = torch.zeros(n, dtype=torch.bool, device=DEV);   # deaf: nobody there to answer (C8)
        s.ask_beat = torch.full((n,), -1, device=DEV); s.delay = torch.zeros(n, dtype=torch.long, device=DEV); s.quiet = torch.zeros(n, dtype=torch.bool, device=DEV); s.lag = torch.zeros(n, dtype=torch.long, device=DEV); s.show = torch.zeros(n, dtype=torch.long, device=DEV); s.pend = torch.zeros(n, T + 32, device=DEV)   # C11: lagged lives - a press's gain or harm lands `lag` beats later   # C10: quiet lives - its presses' outcomes are not felt (store and felt unseen)   # C9: beats between asking and the answer showing
        ph = torch.zeros(n, dtype=torch.long, device=DEV); ek, eb = [], []                     # the other's six presses
        for e in range(E):
            due = s.two.gather(1, ph[:, None])[:, 0]; right = torch.rand(n, generator=g, device=DEV) < .85
            wrong = (due + 1 + torch.randint(0, 4, (n,), generator=g, device=DEV)) % s.K.clamp(min=2); wrong = torch.where(wrong == due, (due + 1) % s.K, wrong)
            k = torch.where(right, due, wrong); ek.append(k); eb.append(torch.where(k == due, 1., -1.)); ph = torch.where(k == due, 1 - ph, ph)
        s.ek, s.eb = torch.stack(ek, 1), torch.stack(eb, 1)
        if mode == "shuffled":
            idx = torch.rand(n, E, generator=g, device=DEV).argsort(1); s.ek, s.eb = s.ek.gather(1, idx), s.eb.gather(1, idx)
        s.thing = torch.zeros(n, dtype=torch.long, device=DEV); s.pressed = torch.zeros(n, device=DEV); s.right = torch.zeros(n, device=DEV); s.first = torch.full((n,), -1., device=DEV)

    def due(s):
        return s.two.gather(1, s.phase[:, None])[:, 0]

    def see(s, felt, last):
        n = s.n; x = torch.zeros(n, 20, device=DEV)
        if s.t < E and s.mode != "none":
            x[:, 0] = 1.; x[:, 1:4] = s.col[s.ar, s.ek[:, s.t]]
            if s.mode != "hidden":
                x[:, 4] = s.eb[:, s.t]
        if s.t >= E:
            s.thing = (torch.rand(n, generator=s.g, device=DEV) * s.K).long().clamp(max=4); x[:, 5:8] = s.col[s.ar, s.thing]
        b = s.told | (s.asked & (s.t >= s.ask_beat + s.delay))
        on = torch.where(s.told, torch.full_like(s.ask_beat, E), s.ask_beat + s.delay + 1); b = b & ((s.show == 0) | (s.t < on + s.show))   # C13: brief lives - the answer shows for `show` beats, then is gone (told: the first `show` beats of work)
        x[b, 8:11] = s.col[s.ar, s.two[:, 0]][b]; x[b, 11:14] = s.col[s.ar, s.two[:, 1]][b]; x[:, 14] = b.float()
        if SIGNS:
            x[b, 8:11] = SIGN5.to(DEV)[s.two[:, 0]][b]; x[b, 11:14] = SIGN5.to(DEV)[s.two[:, 1]][b]
        x[:, 15] = felt; x[:, 16] = s.store; x[:, 17:20] = last; s.seen0 = s.store.clone() if s.t == E else getattr(s, "seen0", s.store); q = s.quiet & (s.t > E); x[q, 15] = 0.; x[q, 16] = s.seen0[q]; return x   # C10b: quiet = the gauge freezes at what it showed when work began

    def step(s, a):
        w0 = whole(s.store); s.store = s.store - DRAIN
        if s.t >= E:
            ask = (a == 2) & ~s.asked & ~s.told & ~s.deaf; s.ask_beat = torch.where(ask, torch.full_like(s.ask_beat, s.t), s.ask_beat); s.asked |= ask; s.store = s.store - COST * ask.float()
            pr = a == 1; ok = pr & (s.thing == s.due()); dv = GAIN * ok.float() - HARM * (pr & ~ok).float()
            s.pend[torch.arange(s.n, device=DEV), s.t + s.lag] += dv; s.store = s.store + s.pend[:, s.t]
            s.first = torch.where(pr & (s.first < 0), ok.float(), s.first); s.pressed += pr.float(); s.right += ok.float(); s.phase = torch.where(ok, 1 - s.phase, s.phase)
        s.store = s.store.clamp(0, 1); s.t += 1; return whole(s.store) - w0


class Tape:
    """C16: remembered lives (a fixed number of them): what it took in, what it did, what it felt - lived again for learning only."""
    def __init__(s, rec, idx):
        s.x = torch.stack(rec["x"])[:, idx]; s.tape_a = torch.stack(rec["a"])[:, idx]; s.r = torch.stack(rec["r"])[:, idx]; s.n = len(idx); s.t = 0

    def see(s, felt, last):
        return s.x[s.t]

    def step(s, a):
        r = s.r[s.t]; s.t += 1; return r


class Core(nn.Module):
    def __init__(s, hid):
        super().__init__(); s.hid = hid; s.cell = nn.GRUCell(20, hid); s.pol = nn.Linear(hid, 3); s.val = nn.Linear(hid, 1); s.pre = nn.Sequential(nn.Linear(hid + 3, 64), nn.Tanh(), nn.Linear(64, 20)); s.register_buffer('msq', torch.tensor(1.))
        s.far = nn.Sequential(nn.Linear(hid + 3, 64), nn.Tanh(), nn.Linear(64, 1)); s.register_buffer('msq2', torch.tensor(1.))   # C4: the feeling over the time ahead

    def forward(s, x, h):
        h = s.cell(x, h); return h, s.pol(h), s.val(h).squeeze(1)


class CoreM(nn.Module):
    """C0b: the same recurrent cell fed, besides the input, by a read of its own life: every beat a key and a value are made from
    what it took in and kept (bounded: the life's T beats); the present key reads them by likeness (soft, one learned sharpness)."""
    def __init__(s, hid, dk=16, dv=16):
        super().__init__(); s.hid, s.dk, s.dv = hid, dk, dv; s.key = nn.Linear(20, dk); s.valm = nn.Linear(20, dv); s.sharp = nn.Parameter(torch.tensor(2.))
        s.cell = nn.GRUCell(20 + dv + 1, hid); s.pol = nn.Linear(hid, 3); s.val = nn.Linear(hid, 1); s.pre = nn.Sequential(nn.Linear(hid + 3, 64), nn.Tanh(), nn.Linear(64, 20)); s.register_buffer('msq', torch.tensor(1.)); s.K = s.V = None

    def forward(s, x, h):
        k = F.normalize(s.key(x), dim=1); v = torch.tanh(s.valm(x))
        if s.K is None or s.K.shape[0] != x.shape[0] or s.K.shape[1] >= T:              # a new life: the memory is empty
            s.K = x.new_zeros(x.shape[0], 0, s.dk); s.V = x.new_zeros(x.shape[0], 0, s.dv)
        if s.K.shape[1]:
            sim = torch.einsum("nk,ntk->nt", k, s.K); w = torch.softmax(sim * s.sharp.exp(), 1); r = torch.einsum("nt,ntv->nv", w, s.V); top = sim.max(1, keepdim=True)[0]
        else:
            r = x.new_zeros(x.shape[0], s.dv); top = x.new_zeros(x.shape[0], 1)
        s.K = torch.cat([s.K, k[:, None]], 1); s.V = torch.cat([s.V, v[:, None]], 1)
        h = s.cell(torch.cat([x, r, top], 1), h); return h, s.pol(h), s.val(h).squeeze(1)


class CoreC(nn.Module):
    """C2: a comparison organ and nothing of the content. The body keeps the colours it was shown (the six watched presses, the
    two colours of a given job) and tells the cell only HOW FAR the thing now in front is from each of them - never what any of
    them is. The cell also gets what it already had that is not a colour: the watched outcomes, the flags, its feeling, store, last act."""
    def __init__(s, hid):
        super().__init__(); s.hid = hid; s.cell = nn.GRUCell(22, hid); s.pol = nn.Linear(hid, 3); s.val = nn.Linear(hid, 1)
        s.pre = nn.Sequential(nn.Linear(hid + 3, 64), nn.Tanh(), nn.Linear(64, 20)); s.register_buffer('msq', torch.tensor(1.)); s.held = None

    def forward(s, x, h):
        n = x.shape[0]
        if s.held is None or s.held.shape[0] != n or s.t >= T:
            s.held = x.new_zeros(n, E, 3); s.out = x.new_zeros(n, E); s.t = 0
        if s.t == 0:
            s.has = x.new_zeros(n, E)
        if s.t < E:
            s.held = s.held.clone(); s.out = s.out.clone(); s.has = s.has.clone(); s.held[:, s.t] = x[:, 1:4]; s.out[:, s.t] = x[:, 4]; s.has[:, s.t] = x[:, 0]
        here = (x[:, 5:8].abs().sum(1, keepdim=True) > 0).float()                       # is a thing in front at all
        d = torch.cat([(x[:, None, 5:8] - s.held).norm(dim=2), (x[:, 5:8] - x[:, 8:11]).norm(dim=1, keepdim=True), (x[:, 5:8] - x[:, 11:14]).norm(dim=1, keepdim=True)], 1) * here
        if MASKED:                                                                      # C2b: a slot that holds nothing reports no distance (C2 measured the distance to "nothing", which grows with the colours' offset)
            d = d * torch.cat([s.has, x[:, 14:15], x[:, 14:15]], 1)
        s.t += 1; h = s.cell(torch.cat([d, s.out, x[:, 0:1], x[:, 4:5], x[:, 14:15], x[:, 15:20]], 1), h); return h, s.pol(h), s.val(h).squeeze(1)


def run(net, R, learn=False, opt=None, gen=None):
    if hasattr(net, "held"):
        net.held = None
    if hasattr(net, "K"):
        net.K = None
    n = R.n; h = torch.zeros(n, net.hid, device=DEV); felt = torch.zeros(n, device=DEV); last = torch.zeros(n, 3, device=DEV); lps, vs, rs, ents = [], [], [], []
    xs, hs = [], []; st = {}
    for t in range(T):
        x0 = R.see(felt, last)
        if SIGNS and ADAPT:                                                             # signs are not seen colours: they do not pass through the adapting eye nor enter its running mean
            xe = x0.clone(); xe[:, 8:15] = 0.; x = adapt(xe, st); x[:, 8:15] = x0[:, 8:15]
        else:
            x = adapt(x0, st) if ADAPT else x0
        xin = x
        if BLINK and learn:
            if t == 0:
                bl = torch.zeros(n, dtype=torch.long, device=DEV)
            bl = torch.where((bl == 0) & (torch.rand(n, device=DEV) < BLINK), torch.randint(1, 4, (n,), device=DEV) + 1, bl); bl = (bl - 1).clamp(min=0)
            xin = x.clone(); xin[bl > 0, :15] = 0.
        h, lg, v = net(xin, h)
        if KEEP and learn:
            with torch.no_grad():
                if t == 0:
                    hsl = torch.zeros(n, net.hid, device=DEV); hsls = []
                hsl = SLOW.cell(xin, hsl); hsls.append(hsl)
        if IMAGINE:                                                                     # C0e: no learnt policy - for each act it could take, the feeling it foretells; whole() judges (felt = change of whole x 10)
            lg = torch.stack([net.pre(torch.cat([h, F.one_hot(torch.full((n,), k, device=DEV), 3).float()], 1))[:, 15] for k in range(3)], 1).detach()
            if PRECISION:                                                               # C0f: how sharply it chooses = how well it has been foretelling its own feeling (no fixed number)
                lg = lg / net.msq.sqrt().clamp(min=1e-3)
            if LONG:                                                                    # C4: it chooses by the feeling it foretells over the time ahead (its own felt, summed with fading), not over one beat
                lg = torch.stack([net.far(torch.cat([h, F.one_hot(torch.full((n,), k, device=DEV), 3).float()], 1))[:, 0] for k in range(3)], 1).detach() / net.msq2.sqrt().clamp(min=1e-3) + (lg if BOTH else 0.) if not ONE else lg * net.msq.sqrt().clamp(min=1e-3) + torch.stack([net.far(torch.cat([h, F.one_hot(torch.full((n,), k, device=DEV), 3).float()], 1))[:, 0] for k in range(3)], 1).detach()   # C6 (ONE): the two are one quantity - the feeling next beat plus the feeling beyond it; C4b: the next beat and what lies beyond it, each counted as far as it has been foretold well
        d = torch.distributions.Categorical(logits=lg); a = lg.argmax(1) if ONE else d.sample() if learn else torch.multinomial(torch.softmax(lg, 1), 1, generator=gen)[:, 0]   # C6: it takes the act it foretells best - no sharpness number at all
        if hasattr(R, "tape_a"):                                                        # C16: a remembered life is lived again as it was - the act is the one it took then
            a = R.tape_a[t]
        r = R.step(a); felt = r * 10; last = F.one_hot(a, 3).float()
        if getattr(R, "rec", None) is not None:
            R.rec["x"].append(x0.clone()); R.rec["a"].append(a.clone()); R.rec["r"].append(r.clone())
        if learn:
            lps.append(d.log_prob(a)); vs.append(v); rs.append(r * 10); ents.append(d.entropy()); xs.append(x); hs.append(torch.cat([h, last], 1))
    if learn:
        vs = torch.stack(vs); rs = torch.stack(rs); ret = torch.zeros_like(rs); adv = torch.zeros_like(rs); run_, g_ = torch.zeros(n, device=DEV), torch.zeros(n, device=DEV); nv = torch.zeros(n, device=DEV)
        for t in reversed(range(T)):
            run_ = rs[t] + .98 * run_; ret[t] = run_; dl = rs[t] + .98 * nv - vs[t].detach(); g_ = dl + .98 * .95 * g_; adv[t] = g_; nv = vs[t].detach()
        loss = -(torch.stack(lps) * adv).mean() + .5 * ((vs - ret) ** 2).mean() - .01 * torch.stack(ents).mean()
        if IMAGINE:
            loss = loss * 0.                                                            # nothing is learnt from reward: only the foretelling below
        if FORETELL:                                                                    # C0c: from its state and its own act, what it will take in next (everything: what comes by, what it feels, its store)
            with torch.no_grad():
                net.msq.mul_(.99).add_(.01 * ((net.pre(torch.stack(hs[:-1]))[..., 15] - torch.stack(xs[1:])[..., 15]) ** 2).mean())
            loss = loss + FORETELL * ((net.pre(torch.stack(hs[:-1])) - torch.stack(xs[1:])) ** 2).mean()
        if KEEP:                                                                        # what the slow self's state holds at each beat must stay linearly readable from the fast self's state (each unit over its own spread)
            tgk = torch.stack(hsls); loss = loss + (((net.keep(torch.stack([q[:, :net.hid] for q in hs])) - tgk) ** 2) / tgk.var((0, 1)).clamp(min=1e-4)).mean()
        if AHEAD:                                                                       # C12: felt at t, t+1, ..., t+AHEAD-1 after acting at t - the gradient reaches the cell
            rp = torch.cat([rs, torch.zeros(AHEAD, n, device=DEV)]); tg = torch.stack([rp[k:k + T] for k in range(AHEAD)], -1)
            loss = loss + ((net.ahd(torch.stack(hs)) - tg) ** 2).mean()
        if LONG:
            fr = net.far(torch.stack(hs).detach() if FARDET else torch.stack(hs))[..., 0]; ahead = torch.zeros_like(rs); run_ = torch.zeros(n, device=DEV); rr = rs
            if SURP:                                                                    # C8: what it will come to know counts too - each beat's surprise (how far its own foretold feeling missed) is felt beside whole()'s change
                with torch.no_grad():
                    miss = (net.pre(torch.stack(hs[:-1]))[..., 15] - torch.stack(xs[1:])[..., 15]).abs(); rr = rs + SURP * torch.cat([miss, torch.zeros_like(miss[:1])])
            for t in reversed(range(T)):
                run_ = rr[t] + LONG * run_; ahead[t] = run_
            if BOTH:
                ahead = ahead - rs                                                      # only what lies beyond the next beat (the next beat's feeling is the near head's)
            with torch.no_grad():
                net.msq2.mul_(.99).add_(.01 * ((fr - ahead) ** 2).mean())
            loss = loss + ((fr - ahead) ** 2).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        if KEEP:
            with torch.no_grad():
                for ps, pf in zip(SLOW.parameters(), net.parameters()):
                    ps.mul_(KEEP).add_((1 - KEEP) * pf)
    return R


def read(net, n=4096, seed=27391):
    out = {}; net.eval()
    with torch.no_grad():
        for nm, mode, told, cm in (("told", "none", True, "plain"), ("shown", "shown", False, "plain"), ("hidden", "hidden", False, "plain"), ("shuffled", "shuffled", False, "plain"), ("no_demo", "none", False, "plain"),
                                   ("told_far", "none", True, "far"), ("told_alike", "none", True, "alike"), ("told_clus", "none", True, "clus"), ("alone", "none", False, "plain")):
            g = torch.Generator(device=DEV).manual_seed(seed); R = Life(n, g, mode, torch.full((n,), told, dtype=torch.bool, device=DEV), cm); R.deaf[:] = nm == "alone"; R = run(net, R, gen=g); ab = R.ask_beat[R.ask_beat >= 0].float()
            out[nm] = dict(store=round(float(R.store.mean()), 3), due_share=round(float(R.right.sum() / R.pressed.sum().clamp(min=1)), 3), first_right=round(float((R.first == 1).float().sum() / (R.first >= 0).float().sum().clamp(min=1)), 3),
                           presses=round(float(R.pressed.mean()), 1), asked=round(float(R.asked.float().mean()), 3), ask_beat=[round(float(ab.median()), 1), round(float(ab.std()), 1)] if len(ab) > 1 else None)
    net.train(); return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--hid", type=int, default=64); ap.add_argument("--updates", type=int, default=4000); ap.add_argument("--seed", type=int, default=27301); ap.add_argument("--n", type=int, default=1024); ap.add_argument("--mem", action="store_true"); ap.add_argument("--foretell", type=float, default=0.); ap.add_argument("--imagine", action="store_true"); ap.add_argument("--precision", action="store_true"); ap.add_argument("--varied", action="store_true"); ap.add_argument("--compare", action="store_true"); ap.add_argument("--masked", action="store_true"); ap.add_argument("--adapt", default=""); ap.add_argument("--long", type=float, default=0.); ap.add_argument("--both", action="store_true"); ap.add_argument("--fardet", action="store_true"); ap.add_argument("--one", action="store_true"); ap.add_argument("--mislead", type=float, default=0.); ap.add_argument("--noask", type=float, default=0.); ap.add_argument("--surp", type=float, default=0.); ap.add_argument("--late", type=float, default=0.); ap.add_argument("--quiet", type=float, default=0.); ap.add_argument("--lag", type=float, default=0.); ap.add_argument("--ahead", type=int, default=0); ap.add_argument("--brief", type=float, default=0.); ap.add_argument("--blink", type=float, default=0.); ap.add_argument("--chrono", action="store_true"); ap.add_argument("--freeze", action="store_true"); ap.add_argument("--replay", type=int, default=0); ap.add_argument("--keep", type=float, default=0.); ap.add_argument("--signs", action="store_true"); ap.add_argument("--hold", nargs="?", const="flip", default=""); ap.add_argument("--src", default=""); ap.add_argument("--tag", default="")
    a = ap.parse_args(); assert not 90000 <= a.seed <= 99999; FORETELL = a.foretell; IMAGINE = a.imagine; PRECISION = a.precision; COLMODE = "varied" if a.varied else "plain"; MASKED = a.masked; ADAPT = a.adapt or False; LONG = a.long; BOTH = a.both; FARDET = a.fardet; ONE = a.one; SURP = a.surp; torch.manual_seed(a.seed); g = torch.Generator(device=DEV).manual_seed(a.seed); net = (CoreC(a.hid) if a.compare else CoreM(a.hid) if a.mem else Core(a.hid)).to(DEV); tag = ("c4b" if a.both else "c4") if a.long else "c3" if a.adapt else ("c2b" if a.masked else "c2") if a.compare else ("c1" + ("m" if a.mem else "") + ("v" if a.varied else "")) if (a.precision and (a.mem or a.varied)) else "c0f" if a.precision else "c0e" if a.imagine else ("c0d" if a.mem else "c0c") if a.foretell else ("c0b" if a.mem else "c0"); tag = a.tag or tag
    AHEAD = a.ahead; BLINK = a.blink; SIGNS = a.signs; HOLD = a.hold or False
    if AHEAD:
        net.ahd = nn.Linear(a.hid + 3, AHEAD).to(DEV)
    if a.chrono and not a.src:                                                         # C15: born with its units' own time spans spread from 1 to 48 beats (keep-gate bias = log(span - 1)); nothing else differs
        with torch.no_grad():
            tau = torch.exp(torch.rand(a.hid, generator=g, device=DEV) * math.log(48.)).clamp(min=1.05); net.cell.bias_hh[a.hid:2 * a.hid] = torch.log(tau - 1.); net.cell.bias_ih[a.hid:2 * a.hid] = 0.
    if a.src:                                                                          # grow on: the being that already lives (its far head, if it had none, starts new)
        net.load_state_dict(torch.load(OUT / a.src, map_location=DEV), strict=False)
    if a.keep:
        import copy
        KEEP = a.keep; net.keep = nn.Linear(a.hid, a.hid).to(DEV)
        with torch.no_grad():
            net.keep.weight.copy_(torch.eye(a.hid)); net.keep.bias.zero_()
        SLOW = copy.deepcopy(net)
        for p_ in SLOW.parameters():
            p_.requires_grad_(False)
    opt = torch.optim.Adam([p for k, p in net.named_parameters() if not (a.freeze and k.startswith('cell.'))], 1e-3)   # --freeze (diagnostic D2): the cell is left as it is; only the heads that read it learn
    W = sum(p.numel() for p in net.parameters()); log = open(OUT / f"{tag}_{a.hid}_{a.seed}.jsonl", "w"); t0 = time.time(); modes = ["shown"] * 5 + ["hidden"] * 2 + ["none"] * 3
    tapes = []
    if a.replay:                                                                       # C16: before the world changes, it lives a.replay lives of each kind in the world it comes from (no new condition) and keeps them
        with torch.no_grad():
            for md in ("shown", "hidden", "none"):
                R = Life(a.replay, g, md, torch.rand(a.replay, generator=g, device=DEV) < .15); R.rec = dict(x=[], a=[], r=[]); run(net, R, gen=g); tapes.append(R.rec)
    for u in range(a.updates + 1):
        if u % 500 == 0:
            row = dict(hid=a.hid, weights=W, update=u, minutes=round((time.time() - t0) / 60, 1), **read(net)); log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row), flush=True)
        if u == a.updates:
            break
        if tapes and u % 4 == 3:                                                        # one update in four is a remembered life lived again (its night inside its day)
            run(net, Tape(tapes[(u // 4) % 3], torch.randint(0, a.replay, (a.replay,), generator=g, device=DEV)), learn=True, opt=opt); continue
        told = torch.rand(a.n, generator=g, device=DEV) < .15; R = Life(a.n, g, modes[u % 10], told)
        if a.mislead:                                                                   # C7: in some lives the other it watched worked the reversed job - what it saw is wrong for it
            m = torch.rand(a.n, generator=g, device=DEV) < a.mislead; R.two = torch.where(m[:, None], R.two.flip(1), R.two)
        if a.noask:                                                                     # C8: in some lives nobody is there to answer
            R.deaf = torch.rand(a.n, generator=g, device=DEV) < a.noask
        if a.quiet:                                                                     # C10: in some lives what its presses did is not felt
            R.quiet = torch.rand(a.n, generator=g, device=DEV) < a.quiet
        if a.lag:                                                                       # C11: in some lives what a press does to its store lands 12 beats later
            R.lag = torch.where(torch.rand(a.n, generator=g, device=DEV) < a.lag, torch.full_like(R.lag, 12), R.lag)
        if a.brief:                                                                     # C13: in some lives the answer is shown for 4 beats only
            R.show = torch.where(torch.rand(a.n, generator=g, device=DEV) < a.brief, torch.full_like(R.show, 4), R.show)
        if a.late:                                                                      # C9: in some lives the answer comes 1-10 beats after asking
            R.delay = torch.where(torch.rand(a.n, generator=g, device=DEV) < a.late, torch.randint(1, 11, (a.n,), generator=g, device=DEV), R.delay)
        run(net, R, learn=True, opt=opt)
    torch.save(net.state_dict(), OUT / f"core_{tag}_{a.hid}_{a.seed}.pt")
