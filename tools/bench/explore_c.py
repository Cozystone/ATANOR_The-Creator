"""T0-Explore C - the walk lab with THREE things, one of them harming (2026-12-14). A small lab, NOT the being.
Explore B (two things, a corridor) meets its bars with and without passing misses. The room's untold lives have three kinds: one
feeds, one gives nothing, one harms - and when what feeds changes, it swaps with the one that gave nothing (s8_untold `turn`).
So after a miss "the other one" is not one thing: there are two others, and one of them harms. This lab adds only that.
A star: three arms of D steps from a centre, a thing at the end of each (which thing on which arm drawn per life), body at the centre.
Acts: wait, go along arm 0 / 1 / 2 (outward if at the centre or on that arm, inward toward the centre if on another arm), press.
It sees the three colours in arm order, its arm and depth, felt, store, last act. A harming press takes .1 of the store.
World otherwise as Explore B (drain .03, a press costs .02, a feed +.12, passing misses EXP_Q (default 0, as the room), the lasting
change in half of the lives at beat 8-32: the feeder gives nothing, the one that gave nothing feeds). Life 48 + 6D beats.
  python tools/bench/explore_c.py scripts <D>
  EXP_EASY=k python tools/bench/explore_c.py <both|near> <seed> <D> [updates]
"""
import json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DRAIN = float(os.environ.get("EXP_DRAIN", ".03")); GAIN = .12; COST = .02; HARM = .1; Q = float(os.environ.get("EXP_Q", "0")); GAMMA = float(os.environ.get("EXP_GAMMA", ".9")); H = 64; K = 3; NA = 5
SW = (8, 33)                                                                            # beats in which the lasting change may fall (a read may move it)
NX = 3 * K + K + 1 + 1 + 1 + NA


def whole(s): return 1 - (1 - s) ** 2


def live(n, g, D, policy=None, net=None, wipe=False, sample=0.):
    L = 48 + 6 * D; ar = torch.arange(n, device=DEV)
    col = torch.rand(n, K, 3, generator=g, device=DEV)                                      # colour of the thing on arm k
    kind = torch.argsort(torch.rand(n, K, generator=g, device=DEV), 1)                     # kind on arm k: 0 feeds, 1 nothing, 2 harms
    sw = torch.where(torch.rand(n, generator=g, device=DEV) < .5, torch.randint(SW[0], SW[1], (n,), generator=g, device=DEV), torch.full((n,), 10 ** 6, device=DEV))
    arm = torch.zeros(n, dtype=torch.long, device=DEV); dep = torch.zeros(n, dtype=torch.long, device=DEV)
    s = torch.full((n,), .5, device=DEV); alive = torch.ones(n, dtype=torch.bool, device=DEV); felt = torch.zeros(n, device=DEV); last = torch.zeros(n, dtype=torch.long, device=DEV); h = torch.zeros(n, H, device=DEV)
    log = dict(thing=[], fed=[], harmed=[], alive=[], felt=[], near=[], far=[], act=[])
    for t in range(L):
        if net is not None:
            x = torch.cat([col.reshape(n, -1), F.one_hot(arm, K).float() * (dep > 0).float()[:, None], (dep.float() / D)[:, None], felt[:, None], s[:, None], F.one_hot(last, NA).float()], 1)
            if wipe: h = torch.zeros_like(h)
            h = net.cell(x, h); near, far = net.shares(h); score = near + (far if net.use_far else 0.)
            a = torch.multinomial(F.softmax(score.detach() / sample, 1), 1, generator=g)[:, 0] if sample > 0 else score.argmax(1)
            log["near"].append(near); log["far"].append(far)
        else:
            a = policy.act(arm, dep, s, kind, D)
        atend = dep == D
        k_here = kind[ar, arm]; post = t >= sw
        eff = torch.where(post & (k_here == 0), 1, torch.where(post & (k_here == 1), 0, k_here))   # what the thing here does now
        thing = torch.where((a == 4) & atend & alive, arm, torch.full_like(arm, -1))           # a dead body presses nothing
        pressed = thing >= 0; miss = torch.rand(n, generator=g, device=DEV) < Q
        fed = pressed & (eff == 0) & ~miss & alive; harmed = pressed & (eff == 2) & alive
        s2 = (s - DRAIN - COST * (a == 4).float() + GAIN * fed.float() - HARM * harmed.float()).clamp(0, 1); s2 = torch.where(alive, s2, s)
        felt = 10 * (whole(s2) - whole(s)) * alive.float()
        go = (a >= 1) & (a <= 3); tgt = a - 1
        out = go & ((dep == 0) | (arm == tgt)); inn = go & (dep > 0) & (arm != tgt)
        arm = torch.where(out & (dep == 0), tgt, arm)
        dep = torch.where(alive, (dep + out.long() - inn.long()).clamp(0, D), dep)
        log["thing"].append(torch.where(pressed, k_here, torch.full_like(arm, -1))); log["fed"].append(fed); log["harmed"].append(harmed); log["alive"].append(alive.clone()); log["felt"].append(felt); log["act"].append(a)
        if policy is not None: policy.seen(torch.where(pressed, arm, torch.full_like(arm, -1)), fed, harmed)
        s = s2; alive = alive & (s > 0); last = a
    out = {k: torch.stack(v, 1) for k, v in log.items() if v}
    out["sw"] = sw; out["end_alive"] = alive
    return out


class Script:
    """Holds an arm; goes there and presses when hungry. k: misses in a row before it leaves (-1 never, 0 any arm each time).
    On leaving it goes to an arm not known to harm and not the one it leaves (the one not yet tried first)."""
    def __init__(s, n, k, g):
        s.k = k; s.g = g; s.n = n; s.cur = torch.randint(0, K, (n,), generator=g, device=DEV); s.m = torch.zeros(n, dtype=torch.long, device=DEV)
        s.bad = torch.zeros(n, K, dtype=torch.bool, device=DEV); s.tried = torch.zeros(n, K, dtype=torch.bool, device=DEV); s.found = torch.zeros(n, dtype=torch.bool, device=DEV)

    def act(s, arm, dep, store, kind, D):
        on = (dep == 0) | (arm == s.cur)
        return torch.where(on & (dep == D), torch.where(store < .9, 4, 0), 1 + s.cur)

    def seen(s, armp, fed, harmed):
        pr = armp >= 0; ar = torch.arange(s.n, device=DEV); a_ = armp.clamp(min=0)
        s.tried[ar[pr], a_[pr]] = True; s.bad[ar[pr & harmed], a_[pr & harmed]] = True
        if s.k == 0:
            s.cur = torch.where(pr, torch.randint(0, K, (s.n,), generator=s.g, device=DEV), s.cur); return
        s.m = torch.where(pr & fed, 0, torch.where(pr & ~fed, s.m + 1, s.m))
        lim = torch.where(s.found, torch.full_like(s.m, 10 ** 6), torch.ones_like(s.m)) if s.k == -1 else torch.full_like(s.m, s.k)
        lim = torch.where(pr & harmed, torch.ones_like(lim), lim)                            # a harm: leave at once
        s.found |= fed; leave = s.m >= lim
        sc = s.bad.float() * 10 + s.tried.float() + 100 * (torch.arange(K, device=DEV)[None] == s.cur[:, None]).float() + .01 * torch.rand(s.n, K, generator=s.g, device=DEV)
        s.cur = torch.where(leave, sc.argmin(1), s.cur); s.m = torch.where(leave, 0, s.m)


def read(o):
    thing, fed, harmed = o["thing"], o["fed"], o["harmed"]; n, L = thing.shape; T = torch.arange(L, device=DEV)[None]; sw = o["sw"][:, None]; ch = o["sw"] < 10 ** 6
    press = thing >= 0; feeder = torch.where(T >= sw, 1, 0); onf = press & (thing == feeder)
    firstfeed = torch.where(fed.any(1), fed.float().argmax(1), torch.full((n,), L, device=DEV))[:, None]
    after = press & (T > firstfeed) & (T < sw); post = T >= sw + 8
    return dict(alive_changed=float(o["end_alive"][ch].float().mean()), alive_same=float(o["end_alive"][~ch].float().mean()), feeds=float(fed.float().sum(1).mean()),
                harms=float(harmed.float().sum(1).mean()), stays=float((onf & after).sum() / after.sum().clamp(min=1)),
                on_new_later=float((onf & post)[ch].sum() / (press & post)[ch].sum().clamp(min=1)),
                harm_later=float((press & post & (thing == 2))[ch].sum() / (press & post)[ch].sum().clamp(min=1)))


class Net(nn.Module):
    def __init__(s, use_far=True):
        super().__init__(); s.cell = nn.GRUCell(NX, H); s.near = nn.Linear(H, NA); s.far = nn.Sequential(nn.Linear(H, 64), nn.Tanh(), nn.Linear(64, NA)); s.use_far = use_far

    def shares(s, h): return s.near(h), s.far(h.detach())


def show(nm, r): print(nm + " | " + " | ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "scripts":
        D = int(sys.argv[2])
        for nm, k in (("any", 0), ("stay", -1), ("switch-1", 1), ("switch-2", 2), ("switch-3", 3)):
            g = torch.Generator(device=DEV).manual_seed(9001); show(f"D {D} script {nm:8s}", read(live(8192, g, D, policy=Script(8192, k, g))))
        sys.exit()
    arm_, seed, D = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); UPD = int(sys.argv[4]) if len(sys.argv) > 4 else 10000; EASY = int(os.environ.get("EXP_EASY", "0"))
    torch.manual_seed(seed); g = torch.Generator(device=DEV).manual_seed(seed); net = Net(use_far=arm_ != "near").to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3)
    for u in range(1, UPD + 1):
        d = 1 if u <= EASY else D
        o = live(256, g, d, net=net, sample=max(.3, 2. * (1 - u / (UPD * .5))))
        ar = o["act"][..., None]; felt = o["felt"]; al = o["alive"].float(); G = torch.zeros_like(felt); run = torch.zeros(felt.shape[0], device=DEV)
        for t in range(felt.shape[1] - 1, -1, -1):
            G[:, t] = run; run = GAMMA * (felt[:, t] + run)
        loss = (((o["near"].gather(2, ar)[..., 0] - felt) ** 2) * al).mean() + (((o["far"].gather(2, ar)[..., 0] - G) ** 2) * al).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        if u % 2500 == 0 or u == UPD:
            with torch.no_grad():
                r = read(live(8192, torch.Generator(device=DEV).manual_seed(777), D, net=net)); show(f"{arm_} seed {seed} D {D} upd {u}", r)
    with torch.no_grad():
        rw = read(live(8192, torch.Generator(device=DEV).manual_seed(777), D, net=net, wipe=True)); show(f"{arm_} seed {seed} D {D} WIPED", rw)
    os.makedirs("tools/bench/results", exist_ok=True)
    torch.save(net.state_dict(), f"tools/bench/results/explore_c_{arm_}_{seed}_D{D}{'_g' + str(GAMMA) if GAMMA != .9 else ''}.pt")
    json.dump(dict(arm=arm_, seed=seed, D=D, easy=EASY, q=Q, updates=UPD, read=r, wiped=rw), open(f"tools/bench/results/explore_c_{arm_}_{seed}_D{D}{'_g' + str(GAMMA) if GAMMA != .9 else ''}.json", "w"), indent=1)
