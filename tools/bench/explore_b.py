"""T0-Explore B - the explore lab with a WALK between the two things (2026-12-14). A small lab, NOT the being.
Explore A (tools/bench/explore_a.py) has both things in front of it every beat: there a miss turns into trying the other.
In the room a miss and the other thing are steps apart, and nothing starts (T0-6F). This lab puts the steps back, nothing else:
a corridor of 2D+1 cells, A at one end and B at the other (which end is drawn per life), the body starts in the middle.
Acts: wait, step left, step right, press (presses the thing at the end it stands on; elsewhere it presses nothing and still costs).
It sees both colours with their sides, where it stands (one number), felt, store, last act. World as Explore A otherwise
(drain .03, a press costs .02, a feed +.12, a passing miss .2, a lasting change in half of the lives at beat 8-32; L = 48 + 4D).
Learner: as in Explore A - one GRU cell of 64, near share (felt of each act one beat on), far share (faded sum of what it then lived,
state detached), acts by near + far, nothing told.
  python tools/bench/explore_b.py scripts <D>
  EXP_EASY=k python tools/bench/explore_b.py <both|near> <seed> <D> [updates]   (EXP_EASY: D = 1 for k updates, then D)
"""
import json, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DRAIN = .03; GAIN = .12; COST = .02; Q = float(os.environ.get("EXP_Q", ".2")); GAMMA = .9; H = 64; NX = 3 + 3 + 1 + 1 + 1 + 4


def whole(s): return 1 - (1 - s) ** 2


def live(n, g, D, policy=None, net=None, wipe=False, sample=0.):
    L = 48 + 4 * D
    cA = torch.rand(n, 3, generator=g, device=DEV); cB = torch.rand(n, 3, generator=g, device=DEV)
    aleft = torch.rand(n, generator=g, device=DEV) < .5                                     # A at the left end for the life
    sw = torch.where(torch.rand(n, generator=g, device=DEV) < .5, torch.randint(8, 33, (n,), generator=g, device=DEV), torch.full((n,), 10 ** 6, device=DEV))
    p = torch.full((n,), D, device=DEV); s = torch.full((n,), .5, device=DEV); alive = torch.ones(n, dtype=torch.bool, device=DEV)
    felt = torch.zeros(n, device=DEV); last = torch.zeros(n, dtype=torch.long, device=DEV); h = torch.zeros(n, H, device=DEV)
    log = dict(thing=[], fed=[], hungry=[], alive=[], felt=[], near=[], far=[], act=[])
    for t in range(L):
        if net is not None:
            x = torch.cat([torch.where(aleft[:, None], cA, cB), torch.where(aleft[:, None], cB, cA), (p.float() / max(2 * D, 1))[:, None], felt[:, None], s[:, None], F.one_hot(last, 4).float()], 1)
            if wipe: h = torch.zeros_like(h)
            h = net.cell(x, h); near, far = net.shares(h); score = near + (far if net.use_far else 0.)
            a = torch.multinomial(F.softmax(score.detach() / sample, 1), 1, generator=g)[:, 0] if sample > 0 else score.argmax(1)
            log["near"].append(near); log["far"].append(far)
        else:
            a = policy.act(p, s, aleft, D)
        atL, atR = p == 0, p == 2 * D
        thing = torch.where((a == 3) & (atL | atR) & alive, torch.where(atL == aleft, 0, 1), torch.full_like(p, -1))   # 0 = A, 1 = B, -1 = nothing pressed (a dead body presses nothing: fixed 12-14 after the independent re-read)
        feeder = (t >= sw).long(); miss = torch.rand(n, generator=g, device=DEV) < Q
        fed = (thing == feeder) & ~miss & alive
        s2 = (s - DRAIN - COST * (a == 3).float() + GAIN * fed.float()).clamp(0, 1); s2 = torch.where(alive, s2, s)
        felt = 10 * (whole(s2) - whole(s)) * alive.float()
        p = torch.where(alive, (p - (a == 1).long() + (a == 2).long()).clamp(0, 2 * D), p)
        log["thing"].append(thing); log["fed"].append(fed); log["hungry"].append(s < .8); log["alive"].append(alive.clone()); log["felt"].append(felt); log["act"].append(a)
        if policy is not None: policy.seen(thing, fed)
        s = s2; alive = alive & (s > 0); last = a
    out = {k: torch.stack(v, 1) for k, v in log.items() if v}
    out["sw"] = sw; out["end_alive"] = alive; out["L"] = L
    return out


class Script:
    """Goes to the end of the thing it holds, presses when hungry; k = misses in a row before it switches (-1 never, 0 any)."""
    def __init__(s, n, k, g):
        s.k = k; s.cur = (torch.rand(n, generator=g, device=DEV) < .5).long(); s.m = torch.zeros(n, dtype=torch.long, device=DEV); s.g = g; s.n = n; s.found = torch.zeros(n, dtype=torch.bool, device=DEV)

    def act(s, p, store, aleft, D):
        goal = torch.where((s.cur == 0) == aleft, 0, 2 * D)
        return torch.where(p < goal, 2, torch.where(p > goal, 1, torch.where(store < .9, 3, 0)))

    def seen(s, thing, fed):
        pr = thing >= 0
        if s.k == 0:
            s.cur = torch.where(pr, (torch.rand(s.n, generator=s.g, device=DEV) < .5).long(), s.cur); return
        s.m = torch.where(pr & fed, 0, torch.where(pr & ~fed, s.m + 1, s.m))
        lim = torch.where(s.found, torch.full_like(s.m, 10 ** 6), torch.ones_like(s.m)) if s.k == -1 else torch.full_like(s.m, s.k)
        s.found |= fed; leave = s.m >= lim
        s.cur = torch.where(leave, 1 - s.cur, s.cur); s.m = torch.where(leave, 0, s.m)


def read(o):
    thing, fed = o["thing"], o["fed"]; n, L = thing.shape; T = torch.arange(L, device=DEV)[None]; sw = o["sw"][:, None]; ch = o["sw"] < 10 ** 6
    press = thing >= 0; feeder = (T >= sw).long(); onf = press & (thing == feeder)
    firstfeed = torch.where(fed.any(1), fed.float().argmax(1), torch.full((n,), L, device=DEV))[:, None]
    after = press & (T > firstfeed) & (T < sw)
    post = T >= sw + 8 + 2 * 0
    one = torch.zeros(2, device=DEV); pend = torch.zeros(n, dtype=torch.bool, device=DEV); lf = torch.zeros(n, dtype=torch.bool, device=DEV); lt = torch.full((n,), -1, device=DEV)
    for t in range(L):
        pr = press[:, t]; hit = pend & pr; one[0] += hit.sum(); one[1] += (hit & (thing[:, t] == 0)).sum(); pend = pend & ~pr
        pend = pend | (pr & ~ch & (thing[:, t] == 0) & ~fed[:, t] & o["hungry"][:, t] & lf & (lt == 0))
        lf = torch.where(pr, fed[:, t], lf); lt = torch.where(pr, thing[:, t], lt)
    return dict(alive_changed=float(o["end_alive"][ch].float().mean()), alive_same=float(o["end_alive"][~ch].float().mean()), feeds=float(fed.float().sum(1).mean()),
                stays=float((onf & after).sum() / after.sum().clamp(min=1)), on_new_later=float((onf & post)[ch].sum() / (press & post)[ch].sum().clamp(min=1)),
                after_one_miss_back=float(one[1] / one[0].clamp(min=1)), n_one_miss=int(one[0]))


class Net(nn.Module):
    def __init__(s, use_far=True):
        super().__init__(); s.cell = nn.GRUCell(NX, H); s.near = nn.Linear(H, 4); s.far = nn.Sequential(nn.Linear(H, 64), nn.Tanh(), nn.Linear(64, 4)); s.use_far = use_far

    def shares(s, h): return s.near(h), s.far(h.detach())


def show(nm, r): print(nm + " | " + " | ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "scripts":
        D = int(sys.argv[2])
        for nm, k in (("any", 0), ("stay", -1), ("switch-1", 1), ("switch-2", 2), ("switch-3", 3)):
            g = torch.Generator(device=DEV).manual_seed(9001); show(f"D {D} script {nm:8s}", read(live(8192, g, D, policy=Script(8192, k, g))))
        sys.exit()
    arm, seed, D = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); UPD = int(sys.argv[4]) if len(sys.argv) > 4 else 10000; EASY = int(os.environ.get("EXP_EASY", "0"))
    torch.manual_seed(seed); g = torch.Generator(device=DEV).manual_seed(seed); net = Net(use_far=arm != "near").to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3)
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
                r = read(live(8192, torch.Generator(device=DEV).manual_seed(777), D, net=net)); show(f"{arm} seed {seed} D {D} upd {u}", r)
    with torch.no_grad():
        rw = read(live(8192, torch.Generator(device=DEV).manual_seed(777), D, net=net, wipe=True)); show(f"{arm} seed {seed} D {D} WIPED", rw)
    os.makedirs("tools/bench/results", exist_ok=True)
    json.dump(dict(arm=arm, seed=seed, D=D, easy=EASY, updates=UPD, read=r, wiped=rw), open(f"tools/bench/results/explore_b_{arm}_{seed}_D{D}{'_q' + str(Q) if Q != .2 else ''}.json", "w"), indent=1)
