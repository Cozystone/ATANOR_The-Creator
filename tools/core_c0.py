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
Reward: the change of whole(store) only. Core: one GRU cell of `hid` units, a policy and a value read from it; actor-critic.
  PYTHONPATH=. python -m tools.core_c0 --hid 64 [--updates 4000] [--seed 27301]"""
import argparse, json, time, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path

import os
DEV = os.environ.get("C0_DEV", "cuda" if torch.cuda.is_available() else "cpu")
T, E, GAIN, HARM, DRAIN, COST = 48, 6, .12, .12, .012, .10
OUT = Path(__file__).resolve().parent / "results" / "core_c0"; OUT.mkdir(parents=True, exist_ok=True)
whole = lambda s: 1 - (1 - s) ** 2
FORETELL = 0.
IMAGINE = False
PRECISION = False


class Life:
    def __init__(s, n, g, mode="shown", told=None):
        s.n, s.g, s.t = n, g, 0; ar = torch.arange(n, device=DEV); s.ar = ar
        s.K = torch.randint(3, 6, (n,), generator=g, device=DEV); s.col = torch.rand(n, 5, 3, generator=g, device=DEV)
        p = torch.rand(n, 5, generator=g, device=DEV) + (torch.arange(5, device=DEV)[None] >= s.K[:, None]).float() * 9; o = p.argsort(1); s.two = o[:, :2]   # x, y among the life's kinds
        s.phase = torch.zeros(n, dtype=torch.long, device=DEV); s.store = torch.full((n,), .5, device=DEV); s.asked = torch.zeros(n, dtype=torch.bool, device=DEV)
        s.told = torch.zeros(n, dtype=torch.bool, device=DEV) if told is None else told.clone(); s.mode = mode; s.ask_beat = torch.full((n,), -1, device=DEV)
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
        b = s.told | s.asked
        x[b, 8:11] = s.col[s.ar, s.two[:, 0]][b]; x[b, 11:14] = s.col[s.ar, s.two[:, 1]][b]; x[:, 14] = b.float()
        x[:, 15] = felt; x[:, 16] = s.store; x[:, 17:20] = last; return x

    def step(s, a):
        w0 = whole(s.store); s.store = s.store - DRAIN
        if s.t >= E:
            ask = (a == 2) & ~s.asked & ~s.told; s.ask_beat = torch.where(ask, torch.full_like(s.ask_beat, s.t), s.ask_beat); s.asked |= ask; s.store = s.store - COST * ask.float()
            pr = a == 1; ok = pr & (s.thing == s.due()); s.store = s.store + GAIN * ok.float() - HARM * (pr & ~ok).float()
            s.first = torch.where(pr & (s.first < 0), ok.float(), s.first); s.pressed += pr.float(); s.right += ok.float(); s.phase = torch.where(ok, 1 - s.phase, s.phase)
        s.store = s.store.clamp(0, 1); s.t += 1; return whole(s.store) - w0


class Core(nn.Module):
    def __init__(s, hid):
        super().__init__(); s.hid = hid; s.cell = nn.GRUCell(20, hid); s.pol = nn.Linear(hid, 3); s.val = nn.Linear(hid, 1); s.pre = nn.Sequential(nn.Linear(hid + 3, 64), nn.Tanh(), nn.Linear(64, 20)); s.register_buffer('msq', torch.tensor(1.))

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


def run(net, R, learn=False, opt=None, gen=None):
    if hasattr(net, "K"):
        net.K = None
    n = R.n; h = torch.zeros(n, net.hid, device=DEV); felt = torch.zeros(n, device=DEV); last = torch.zeros(n, 3, device=DEV); lps, vs, rs, ents = [], [], [], []
    xs, hs = [], []
    for t in range(T):
        x = R.see(felt, last); h, lg, v = net(x, h)
        if IMAGINE:                                                                     # C0e: no learnt policy - for each act it could take, the feeling it foretells; whole() judges (felt = change of whole x 10)
            lg = torch.stack([net.pre(torch.cat([h, F.one_hot(torch.full((n,), k, device=DEV), 3).float()], 1))[:, 15] for k in range(3)], 1).detach()
            if PRECISION:                                                               # C0f: how sharply it chooses = how well it has been foretelling its own feeling (no fixed number)
                lg = lg / net.msq.sqrt().clamp(min=1e-3)
        d = torch.distributions.Categorical(logits=lg); a = d.sample() if learn else torch.multinomial(torch.softmax(lg, 1), 1, generator=gen)[:, 0]
        r = R.step(a); felt = r * 10; last = F.one_hot(a, 3).float()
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
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
    return R


def read(net, n=4096, seed=27391):
    out = {}; net.eval()
    with torch.no_grad():
        for nm, mode, told in (("told", "none", True), ("shown", "shown", False), ("hidden", "hidden", False), ("shuffled", "shuffled", False), ("no_demo", "none", False)):
            g = torch.Generator(device=DEV).manual_seed(seed); R = run(net, Life(n, g, mode, torch.full((n,), told, dtype=torch.bool, device=DEV)), gen=g); ab = R.ask_beat[R.ask_beat >= 0].float()
            out[nm] = dict(store=round(float(R.store.mean()), 3), due_share=round(float(R.right.sum() / R.pressed.sum().clamp(min=1)), 3), first_right=round(float((R.first == 1).float().sum() / (R.first >= 0).float().sum().clamp(min=1)), 3),
                           presses=round(float(R.pressed.mean()), 1), asked=round(float(R.asked.float().mean()), 3), ask_beat=[round(float(ab.median()), 1), round(float(ab.std()), 1)] if len(ab) > 1 else None)
    net.train(); return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--hid", type=int, default=64); ap.add_argument("--updates", type=int, default=4000); ap.add_argument("--seed", type=int, default=27301); ap.add_argument("--n", type=int, default=1024); ap.add_argument("--mem", action="store_true"); ap.add_argument("--foretell", type=float, default=0.); ap.add_argument("--imagine", action="store_true"); ap.add_argument("--precision", action="store_true")
    a = ap.parse_args(); assert not 90000 <= a.seed <= 99999; FORETELL = a.foretell; IMAGINE = a.imagine; PRECISION = a.precision; torch.manual_seed(a.seed); g = torch.Generator(device=DEV).manual_seed(a.seed); net = (CoreM(a.hid) if a.mem else Core(a.hid)).to(DEV); tag = "c0f" if a.precision else "c0e" if a.imagine else ("c0d" if a.mem else "c0c") if a.foretell else ("c0b" if a.mem else "c0"); opt = torch.optim.Adam(net.parameters(), 1e-3)
    W = sum(p.numel() for p in net.parameters()); log = open(OUT / f"{tag}_{a.hid}_{a.seed}.jsonl", "w"); t0 = time.time(); modes = ["shown"] * 5 + ["hidden"] * 2 + ["none"] * 3
    for u in range(a.updates + 1):
        if u % 500 == 0:
            row = dict(hid=a.hid, weights=W, update=u, minutes=round((time.time() - t0) / 60, 1), **read(net)); log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row), flush=True)
        if u == a.updates:
            break
        told = torch.rand(a.n, generator=g, device=DEV) < .15; run(net, Life(a.n, g, modes[u % 10], told), learn=True, opt=opt)
    torch.save(net.state_dict(), OUT / f"core_{tag}_{a.hid}_{a.seed}.pt")
