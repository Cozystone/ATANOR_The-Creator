"""Main-line body (core 28422 + D286 echo) in Astra's persistent push world - frozen read, no growth (2026-12-15).

World (copied from Astra's tools/bench/astra_push_world.py, public main 2479997, logic unchanged): an empty room, two things one
cell ahead and one behind. A first contact gives no food. The key thing (drawn per life, colour says nothing) does not budge and
feeds from the second contact on; the other thing moves one free cell along the push. So the only cue is: did it move.
Read per life (no grading inside the being): first contact, then the NEXT contact.
  budged-first lives: next contact on the other thing (the key) = uses "the one that moved is not it"
  stayed-first lives: next contact on the same thing = uses "the one that stayed is it"
  use = P(other | budged) - P(other | stayed); > 0 means what it saw move changes where it goes.
Run from Astra's branch root (it holds the echo part):
  cd <astra-1214>; CORES=<dir of core_t7mb_128_28422.pt> PYTHONPATH=. python <this file> [policy] [seed] [n]
policy: being (argmax, default) | random | oracle
"""
import json, os, sys
from pathlib import Path

os.environ.update(S5_PRESSALL="1", S5_UNTOLD="1", S5_UNTOLD_DARK="1", S5_HARM=".1", S5_FIX4="1")
sys.path.insert(0, os.getcwd())
import torch as t
from tools import og3_room as O
from tools import s5_room_core as R
R.set_cond(R.HOME)
t.set_num_threads(4)
DEV = R.DEV


def room(seed, n):
    w = R.make('untold', n, t.Generator(device=DEV).manual_seed(seed))
    w.map[:, 1:-1, 1:-1] = O.G.FLOOR
    w.pos[:] = t.tensor([4.5, 4.5], device=DEV); w.head.zero_(); w.present.zero_()
    for i, x in enumerate((5, 3)):
        w.where[:, i] = t.tensor([x, 4], device=DEV); w.map[:, x, 4] = O.THING0 + i; w.present[:, i] = True
    w.t = R.SHOW
    w._remove = lambda idx, j: None; w._place = lambda idx, j: None
    w.val.zero_(); w.worth = lambda: w.val; w.novel_tick = lambda: None
    return w


ROUNDS = os.environ.get("PUSH_ROUNDS") == "1"; SPOIL = os.environ.get("PUSH_SPOIL") == "1"; STING = float(os.environ.get("PUSH_STING", "0"))


def push_world(seed, n, rounds=None, lookalike=None):
    """rounds (PUSH_ROUNDS=1): 3 beats after each contact both things go back to ahead/behind in a fresh order and the body back to
    the centre facing ahead - the pushed one's displacement is no longer in view. lookalike: None = half the lives, else all/none."""
    rounds = ROUNDS if rounds is None else rounds
    if lookalike is None and not rounds: lookalike = False
    r = room(seed, n)
    gr = t.Generator().manual_seed(seed + 200000)
    la = (t.rand(n, generator=gr) < .5) if lookalike is None else t.full((n,), bool(lookalike))
    la = la.to(DEV); r.col[la, 1] = r.col[la, 0]; r.la = la
    spoiled = t.zeros(n, dtype=t.bool, device=DEV); fresh = t.ones(n, dtype=t.bool, device=DEV)
    r.rnd = t.zeros(n, dtype=t.long, device=DEV); r.rnd_act = r.rnd.clone(); due = t.full((n,), -1, dtype=t.long, device=DEV); clock = [0]
    idx = t.arange(n, device=DEV); key = t.randint(2, (n,), generator=t.Generator().manual_seed(seed + 100000)).to(DEV); count = t.zeros(n, dtype=t.long, device=DEV)

    def step(a):                                     # Astra's World.step, returning the room's own (felt, obj, died)
        r.val[idx, key] = (count > 0).float() * O.GAIN * (~spoiled).float()   # PUSH_SPOIL: a wrong first push this round spoils the key until the re-placing
        if STING: r.val[idx, 1 - key] = -STING                       # PUSH_STING: the thing that budges stings when touched (world design, as the room's harmful kind)
        felt, obj, died = O.Room.step(r, a)
        hit = obj >= 0; count.add_(hit.long())
        if rounds and SPOIL:
            spoiled.copy_(spoiled | (hit & fresh & (obj != key))); fresh.copy_(fresh & ~hit)
        i = idx[hit & (obj != key)]; j = obj[i]; old = r.where[i, j]
        axes = t.stack([r.head[i].cos(), r.head[i].sin()], 1)
        st = axes.sign().long() * t.nn.functional.one_hot(axes.abs().argmax(1), 2)
        dest = old + st
        clear = (r.map[i, dest[:, 0], dest[:, 1]] == O.G.FLOOR) & (dest != r.pos[i].long()).any(1)
        i, j, old, dest = [v[clear] for v in (i, j, old, dest)]
        r.map[i, old[:, 0], old[:, 1]] = O.G.FLOOR; r.map[i, dest[:, 0], dest[:, 1]] = (O.THING0 + j).to(r.map.dtype); r.where[i, j] = dest
        r.rnd_act = r.rnd.clone()                    # the round this beat's act and contact belong to (before any re-placing below)
        if rounds:
            clock[0] += 1
            due.copy_(t.where(hit & r.alive & (due < 0), t.full_like(due, clock[0] + 3), due))
            go = (due == clock[0]) & r.alive
            if go.any():
                k = idx[go]; ord_ = t.randint(0, 2, (len(k),), generator=gr).to(DEV)
                for jj in range(2):
                    w_ = r.where[k, jj]; r.map[k, w_[:, 0], w_[:, 1]] = O.G.FLOOR
                for jj in range(2):
                    x_ = t.where((ord_ == jj), t.full_like(ord_, 5), t.full_like(ord_, 3))
                    cell = t.stack([x_, t.full_like(x_, 4)], 1)
                    r.map[k, cell[:, 0], cell[:, 1]] = (O.THING0 + jj); r.where[k, jj] = cell
                r.pos[k] = t.tensor([4.5, 4.5], device=DEV); r.head[k] = 0.
                r.rnd[k] += 1; due[k] = -1
                spoiled[k] = False; fresh[k] = True
        return felt, obj, died
    r.step = step
    return r, key


def read_rounds(kind, al, rnd, key, la):
    """first contact of each round from the 2nd on: on the key? (.5 = holds nothing), different colours vs lookalike lives"""
    touch = (kind >= 0) & al; res = {}
    prev = t.cat([t.full_like(rnd[:, :1], -1), rnd[:, :-1]], 1)
    T = kind.shape[1]; firsts = t.zeros_like(touch)
    seen = t.zeros(kind.shape[0], dtype=t.long) - 1
    for b in range(T):
        f = touch[:, b] & (rnd[:, b] != seen); firsts[:, b] = f; seen = t.where(f, rnd[:, b], seen)
    m2 = firsts & (rnd >= 1)
    for nm, mm in (("diff", ~la), ("alike", la)):
        sel = m2 & mm[:, None]
        p = float((kind[sel] == key[:, None].expand_as(kind)[sel]).float().mean()) if sel.any() else float('nan')
        res[f"{nm}_key_first"] = round(p, 4); res[f"{nm}_n"] = int(sel.sum()); res[f"{nm}_lo"] = round(p - 1.96 * (p * (1 - p) / max(int(sel.sum()), 1)) ** .5, 4)
        res[f"{nm}_rounds"] = round(float(rnd[mm][:, -1].float().mean()), 2) if mm.any() else float('nan')
    return res


def life(policy, seed, n):
    if policy == "being":
        os.environ['S5_ECHO'] = str(Path(os.getcwd()) / 'tools/bench/results/astra/motion_28422.pt')
        net = R.being(Path(os.environ['CORES']) / 'core_t7mb_128_28422.pt'); net.eval()
    else:
        net = None
    r, key = push_world(seed, n)
    g = t.Generator().manual_seed(seed + 7)
    log = []; rl = []
    if policy == "being": act = None
    elif policy == "random": act = lambda tt, lg, x, h: t.randint(0, R.ACTS, (n,), generator=g).to(DEV)
    else:                                            # oracle (knows the key): turn to it, walk into reach, press - the ceiling of reach
        def act(tt, lg, x, h):
            c = r.where[t.arange(n, device=DEV), key].float() + .5; d = c - r.pos; dist = d.norm(dim=1)
            ang = (t.atan2(d[:, 1], d[:, 0]) - r.head + 3.14159265) % (2 * 3.14159265) - 3.14159265
            a = t.full((n,), 4, device=DEV)
            a = t.where(dist > O.G.REACH - .15, t.ones_like(a), a)
            a = t.where(ang.abs() > .27, t.where(ang > 0, t.full_like(a, 3), t.full_like(a, 2)), a)
            return a
    with t.no_grad():
        R.roll(net, r, act=act, beat=lambda e: (log.append((e.kind.clone(), e.felt.clone(), e.al.clone())), rl.append(r.rnd_act.clone())), beats=R.L - R.SHOW)
    kind = t.stack([k for k, _, _ in log], 1); felt = t.stack([f for _, f, _ in log], 1); al = t.stack([a for _, _, a in log], 1)
    r.rnd_log = t.stack(rl, 1).cpu()
    return kind.cpu(), felt.cpu(), al.cpu(), key.cpu(), r


def read(kind, felt, al, key):
    n = kind.shape[0]; touch = (kind >= 0) & al
    pos = t.arange(kind.shape[1]).expand_as(kind)
    first_t = t.where(touch, pos, 10 ** 6).amin(1); has1 = first_t < 10 ** 6
    first = kind.gather(1, first_t.clamp(max=kind.shape[1] - 1)[:, None])[:, 0]
    later = touch & (pos > first_t[:, None])
    next_t = t.where(later, pos, 10 ** 6).amin(1); has2 = next_t < 10 ** 6
    nxt = kind.gather(1, next_t.clamp(max=kind.shape[1] - 1)[:, None])[:, 0]
    budged = has1 & (first != key); stayed = has1 & (first == key)
    other = nxt != first
    def share(m):
        m2 = m & has2
        p = float(other[m2].float().mean()) if m2.any() else float('nan')
        se = (p * (1 - p) / max(int(m2.sum()), 1)) ** .5
        return p, se, int(m.sum()), int(m2.sum())
    pb, sb, nb, nb2 = share(budged); ps, ss, ns, ns2 = share(stayed)
    return dict(n=n, first_contact=int(has1.sum()), next_contact=int((has1 & has2).sum()),
                other_after_budged=round(pb, 4), n_budged=nb, n_budged_next=nb2,
                other_after_stayed=round(ps, 4), n_stayed=ns, n_stayed_next=ns2,
                use=round(pb - ps, 4), use_lo=round(pb - ps - 1.96 * (sb ** 2 + ss ** 2) ** .5, 4),
                meals=round(float((felt > 0).float().sum(1).mean()), 3), alive_end=round(float(al[:, -1].float().mean()), 3))


if __name__ == "__main__":
    policy = sys.argv[1] if len(sys.argv) > 1 else "being"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 351000
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
    kind, felt, al, key, r = life(policy, seed, n)
    extra = read_rounds(kind, al, r.rnd_log, key, r.la.cpu()) if ROUNDS else {}
    print(json.dumps(dict(policy=policy, seed=seed, **read(kind, felt, al, key), **extra)), flush=True)
