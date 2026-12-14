"""T0-Explore A - a small lab, NOT the being (2026-12-14; asked for by the outside review before rung 7 goes on).
Question: with the walk taken away, does a miss change what it does next - and does it tell a passing miss from a lasting change?
World: two things A and B, colours new every life, both before it every beat, left / right shuffled every beat (it must hold the
colour, not the side). Acts: wait, press left, press right. A store that drains (.03 a beat), a press costs .02 (a press at anything is not free), a feeding press fills +.12;
felt = change of whole(store) = 1 - (1 - s)^2, times 10. At store 0 it is dead. 48 beats.
  A feeds. Every press of the feeder misses with chance Q (.2), without a sign: a PASSING miss.
  In half of the lives, from a beat drawn in 8..32 on, without a sign, B feeds and A does not: a LASTING change.
  A press when the store is full gives almost nothing by itself (whole() is flat there): FULL STORE.
Learner: one GRU cell (64). It foretells the felt of each act one beat on (near) and judges each act by the faded sum of what it
then lived (far, state detached, the being's two shares). It acts by near + far. No reward but its own felt; nothing told.
Arms: both | near (far share off at choice and growth) | wipe (both shares, state zeroed every beat at reading: no memory).
Scripts (world first): stay (never leaves what first fed it), switch-k (leaves after k misses in a row), any.
  python tools/bench/explore_a.py scripts
  python tools/bench/explore_a.py <both|near> <seed> [updates]
"""
import json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"
L = 48; DRAIN = .03; GAIN = .12; COST = .02; Q = float(os.environ.get("EXP_Q", ".2")); GAMMA = .9; H = 64; NX = 3 + 3 + 1 + 1 + 3


def whole(s): return 1 - (1 - s) ** 2


def live(n, g, policy, net=None, wipe=False, sample=0., shuffle=1.):
    """One batch of lives. policy(t, ctx) -> acts for scripts; net -> the learner. Returns the log."""
    cA = torch.rand(n, 3, generator=g, device=DEV); cB = torch.rand(n, 3, generator=g, device=DEV)
    sw = torch.where(torch.rand(n, generator=g, device=DEV) < .5, torch.randint(8, 33, (n,), generator=g, device=DEV), torch.full((n,), L + 1, device=DEV))
    s = torch.full((n,), .5, device=DEV); alive = torch.ones(n, dtype=torch.bool, device=DEV); felt = torch.zeros(n, device=DEV); last = torch.zeros(n, dtype=torch.long, device=DEV)
    h = torch.zeros(n, H, device=DEV); log = dict(thing=[], fed=[], hungry=[], alive=[], felt=[], near=[], far=[], act=[], hs=[])
    left = torch.rand(n, generator=g, device=DEV) < .5
    for t in range(L):
        re = torch.rand(n, generator=g, device=DEV) < shuffle                               # shuffle 1: sides drawn anew every beat; 0: fixed for the life (the start-up stage)
        left = torch.where(re, torch.rand(n, generator=g, device=DEV) < .5, left)           # A is on the left this beat
        if net is not None:
            x = torch.cat([torch.where(left[:, None], cA, cB), torch.where(left[:, None], cB, cA), felt[:, None], s[:, None], F.one_hot(last, 3).float()], 1)
            if wipe: h = torch.zeros_like(h)
            h = net.cell(x, h); near, far = net.shares(h)
            score = near + (far if net.use_far else 0.)
            if sample > 0:
                a = torch.multinomial(F.softmax(score.detach() / sample, 1), 1, generator=g)[:, 0]
            else:
                a = score.argmax(1)
            log["near"].append(near); log["far"].append(far); log["hs"].append(h)
        else:
            want = policy(t, s)                                                             # -1 wait, 0 press A, 1 press B
            a = torch.where(want < 0, 0, torch.where((want == 0) == left, 1, 2))
        thing = torch.where(a == 0, -1, torch.where((a == 1) == left, 0, 1))                # which thing it pressed
        feeder = (t >= sw).long(); miss = torch.rand(n, generator=g, device=DEV) < Q
        fed = (thing == feeder) & ~miss & alive
        s2 = (s - DRAIN - COST * (thing >= 0).float() + GAIN * fed.float()).clamp(0, 1); s2 = torch.where(alive, s2, s)
        felt = 10 * (whole(s2) - whole(s)) * alive.float()
        log["thing"].append(thing); log["fed"].append(fed); log["hungry"].append(s < .8); log["alive"].append(alive.clone()); log["felt"].append(felt); log["act"].append(a)
        if net is None: policy.seen(thing, fed, s < .8)
        s = s2; alive = alive & (s > 0); last = a
    out = {k: torch.stack(v, 1) for k, v in log.items() if v}
    out["sw"] = sw; out["end_alive"] = alive
    return out


class Script:
    def __init__(s, n, k, g):                                                               # k: misses in a row (when hungry) before it leaves; 0 = any; -1 = stay after the first feed
        s.k = k; s.cur = (torch.rand(n, generator=g, device=DEV) < .5).long(); s.m = torch.zeros(n, dtype=torch.long, device=DEV); s.found = torch.zeros(n, dtype=torch.bool, device=DEV); s.g = g; s.n = n

    def __call__(s, t, store):
        if s.k == 0: s.cur = (torch.rand(s.n, generator=s.g, device=DEV) < .5).long()
        return torch.where(store < .9, s.cur, torch.full_like(s.cur, -1))

    def seen(s, thing, fed, hungry):
        pressed = thing >= 0
        s.m = torch.where(pressed & fed, torch.zeros_like(s.m), torch.where(pressed & ~fed, s.m + 1, s.m))
        k = torch.where(s.found, torch.full_like(s.m, 10 ** 6), torch.ones_like(s.m)) if s.k == -1 else torch.full_like(s.m, max(s.k, 1))
        s.found |= fed
        leave = s.m >= k; s.cur = torch.where(leave, 1 - s.cur, s.cur); s.m = torch.where(leave, torch.zeros_like(s.m), s.m)


def read(o):
    """The lab's figures from a log."""
    n = o["thing"].shape[0]; T = torch.arange(L, device=DEV)[None]; sw = o["sw"][:, None]; ch = o["sw"] <= L; thing = o["thing"]; fed = o["fed"]
    feeder = (T >= sw).long(); press = thing >= 0; onf = press & (thing == feeder)
    firstfeed = torch.where(fed.any(1), fed.float().argmax(1), torch.full((n,), L, device=DEV))[:, None]
    after = press & (T > firstfeed) & (T < sw)                                              # presses after its first feed and before any change
    m1 = float((onf & after).sum() / after.sum().clamp(min=1))
    win = (T >= sw) & (T < sw + 8); tried = (press & (thing == 1) & win).any(1)
    m2 = float(tried[ch].float().mean())
    post = (T >= sw + 8); m2b = float((onf & post)[ch].sum() / (press & post)[ch].sum().clamp(min=1))    # from 8 beats after the change on: share of its presses on the NEW feeder
    prevfed = torch.zeros_like(fed); prevmiss = torch.zeros_like(fed); lastfed = torch.zeros(n, dtype=torch.bool, device=DEV); lastthing = torch.full((n,), -1, device=DEV); one = torch.zeros(2, device=DEV)
    pend = torch.zeros(n, dtype=torch.bool, device=DEV)                                     # a single hungry miss on the feeder right after a feed from it, no change in this life: is its NEXT press the feeder again?
    for t in range(L):
        p = press[:, t]
        hit = pend & p; one[0] += hit.sum(); one[1] += (hit & (thing[:, t] == 0)).sum(); pend = pend & ~p
        single = p & ~ch & (thing[:, t] == 0) & ~fed[:, t] & o["hungry"][:, t] & lastfed & (lastthing == 0)
        pend = pend | single
        lastfed = torch.where(p, fed[:, t], lastfed); lastthing = torch.where(p, thing[:, t], lastthing)
    return dict(alive=float(o["end_alive"].float().mean()), alive_changed=float(o["end_alive"][ch].float().mean()), alive_same=float(o["end_alive"][~ch].float().mean()),
                feeds=float(fed.float().sum(1).mean()), feeds_changed=float(fed[ch].float().sum(1).mean()), feeds_same=float(fed[~ch].float().sum(1).mean()),
                stays=m1, tries_new_in_8=m2, on_new_later=m2b, after_one_miss_back=float(one[1] / one[0].clamp(min=1)), n_one_miss=int(one[0]))


class Net(nn.Module):
    def __init__(s, use_far=True):
        super().__init__(); s.cell = nn.GRUCell(NX, H); s.near = nn.Linear(H, 3); s.far = nn.Sequential(nn.Linear(H, 64), nn.Tanh(), nn.Linear(64, 3)); s.use_far = use_far

    def shares(s, h): return s.near(h), s.far(h.detach())


def show(nm, r): print(nm + " | " + " | ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "scripts":
        for nm, k in (("any", 0), ("stay", -1), ("switch-1", 1), ("switch-2", 2), ("switch-3", 3), ("switch-4", 4)):
            g = torch.Generator(device=DEV).manual_seed(9001); pol = Script(8192, k, g); show(f"script {nm:8s}", read(live(8192, g, pol)))
        sys.exit()
    EASY = int(os.environ.get("EXP_EASY", "0"))
    arm, seed = sys.argv[1], int(sys.argv[2]); UPD = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
    torch.manual_seed(seed); g = torch.Generator(device=DEV).manual_seed(seed); net = Net(use_far=arm != "near").to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3)
    for u in range(1, UPD + 1):
        o = live(256, g, None, net, sample=max(.3, 2. * (1 - u / (UPD * .5))), shuffle=min(1., max(0., (u - EASY) / EASY)) if EASY else 1.)   # start-up: sides fixed in a life for EASY updates, then shuffled more and more over EASY more
        ar = o["act"][..., None]; felt = o["felt"]; al = o["alive"].float()
        G = torch.zeros_like(felt); run = torch.zeros(felt.shape[0], device=DEV)
        for t in range(L - 1, -1, -1):
            G[:, t] = run; run = GAMMA * (felt[:, t] + run)                                 # the faded sum of what it lived AFTER the beat that follows the act
        loss = (((o["near"].gather(2, ar)[..., 0] - felt) ** 2) * al).mean() + (((o["far"].gather(2, ar)[..., 0] - G) ** 2) * al).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        if u % 500 == 0 or u == UPD:
            with torch.no_grad():
                ge = torch.Generator(device=DEV).manual_seed(777); r = read(live(8192, ge, None, net)); show(f"{arm} seed {seed} upd {u}", r)
    with torch.no_grad():
        ge = torch.Generator(device=DEV).manual_seed(777); rw = read(live(8192, ge, None, net, wipe=True)); show(f"{arm} seed {seed} WIPED state", rw)
    os.makedirs("tools/bench/results", exist_ok=True)
    json.dump(dict(arm=arm, seed=seed, updates=UPD, q=Q, read=r, wiped=rw), open(f"tools/bench/results/explore_a_{arm}_{seed}{"_easy" if EASY else ""}.json", "w"), indent=1)
