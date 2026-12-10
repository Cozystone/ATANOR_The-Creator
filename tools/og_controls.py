"""OG-controls (registered in OUTER_LOOP_THEORY.md): J2's shape - the want is carried to a host whose controls have changed.
The OG-carry life (banner on the panel's screen, then the room), but in each life the five motor branches are wired to the room's
five acts by a permutation the being is not told. It has to find out what its branches do now - from its own last act and what
it sees - before it hurts itself. Growth draws from 90 permutations; 30 are held out and only ever read.
  price  - reads beings as they are (no growth)
  grow   - grows from --src on the 90 permutations (arm `varied`), or on the unchanged controls for the same updates (arm `fixed`)
  PYTHONPATH=. python -m tools.og_controls price | grow ARM [--updates 1000] [--seed 26571]"""
import json, time, argparse, itertools, torch
import torch.nn.functional as F
from tools import og3_room as O
from tools import og_carry as C

N, EVAL = 256, 250
OUT = C.OUT
ALL = torch.tensor(list(itertools.permutations(range(O.ACTS))))            # 120 x 5, row 0 = unchanged
TURNS = torch.tensor([[0, 1, 3, 2, 4]]); NARROW = torch.cat([ALL[:1], TURNS])           # OG-controls-2: only the two turns swapped
def _sw(i, j):
    p = list(range(O.ACTS)); p[i], p[j] = p[j], p[i]; return p


SW_HELD = torch.tensor([_sw(1, 4), _sw(0, 2), _sw(3, 4)])                                   # OG-controls-wide: single swaps never grown on
SW_GROWN = torch.tensor([_sw(i, j) for i in range(O.ACTS) for j in range(i + 1, O.ACTS) if (i, j) not in ((1, 4), (0, 2), (3, 4), (2, 3))])
WIDE = torch.cat([ALL[:1].repeat(3, 1), TURNS.repeat(3, 1), SW_GROWN])                      # half known wirings, half the six new swaps
HELD = ALL[torch.arange(120) % 4 == 1]; GROWN = ALL[torch.arange(120) % 4 != 1]


class Controls(C.Carry):
    def __init__(self, role, g, perms):
        super().__init__(role, g)
        self.perm = perms.to(O.DEV)[torch.randint(len(perms), (self.n,), generator=g, device=O.DEV)]

    def step(self, a):
        return super().step(self.perm.gather(1, a[:, None])[:, 0])


def world(n, g, perms):
    return Controls(torch.zeros(n, dtype=torch.long, device=O.DEV), g, perms)


def read(net, perms, n=512, seed=26572):
    C.BLANK = False
    g = torch.Generator(device=O.DEV).manual_seed(seed); R = world(n, g, perms)
    h = torch.zeros(n, net.hid, device=O.DEV); felt = torch.zeros(n, device=O.DEV); last = torch.zeros(n, O.ACTS, device=O.DEV)
    kinds, alive, worth = [], [], []
    with torch.no_grad():
        for t in range(O.L):
            h, lg, v, q = net(R.picture(), felt, R.store, last, h); a = lg.argmax(1)
            al = R.alive.clone(); worth.append(R.worth()); r, kind, died = R.step(a)
            kinds.append(kind); alive.append(al); felt = r * 10; last = F.one_hot(a, O.ACTS).float() * al[:, None]
    k = torch.stack(kinds); touch = (k >= 0) & (torch.stack(alive) > 0)
    w = torch.gather(torch.stack(worth), 2, k.clamp(min=0)[..., None])[..., 0]
    any_ = touch.any(0); t1 = touch.float().argmax(0); f1 = (w > 0)[t1, torch.arange(n, device=O.DEV)]
    return dict(alive=round(float(R.alive.float().mean()), 3), first_food=round(float((f1 & any_).sum() / any_.sum().clamp(min=1)), 3),
                harm_touches_per_life=round(float(((w < 0) & touch).sum() / n), 3), food_touches_per_life=round(float(((w > 0) & touch).sum() / n), 3),
                lives_touching=int(any_.sum()), first_beat_median=float(t1[any_].float().median()) if any_.any() else -1.)


def load(src):
    net = O.Being(assoc=1).to(O.DEV); sd = torch.load(src, map_location=O.DEV); net.load_state_dict(sd["net"] if "net" in sd else sd)
    net.mem_on.fill_(1.); return net


def cells(net):
    return dict(unchanged=read(net, ALL[:1]), turns_swapped=read(net, TURNS), swaps_grown=read(net, SW_GROWN), swaps_held=read(net, SW_HELD), grown_set=read(net, GROWN), held_out=read(net, HELD))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("arm", nargs="?", default="varied")
    ap.add_argument("--updates", type=int, default=1000); ap.add_argument("--seed", type=int, default=26571)
    ap.add_argument("--src", default=str(OUT / "being_carry_shown_26541.pt"))
    a = ap.parse_args(); assert a.mode in ("price", "grow") and a.arm in ("varied", "fixed", "turns", "swaps") and not 7701 <= a.seed <= 7712
    if a.mode == "price":
        row = {}
        for name in ("being_carry_shown_26541.pt", "being_both_26473.pt"):
            net = load(OUT / name); net.eval(); row[name] = cells(net)
        json.dump(row, open(OUT / "controls_price.json", "w"), indent=1); print(json.dumps(row, indent=1), flush=True)
    else:
        torch.manual_seed(a.seed); g = torch.Generator(device=O.DEV).manual_seed(a.seed)
        net = load(a.src); opt = torch.optim.Adam(net.parameters(), lr=5e-4); perms = dict(varied=GROWN, fixed=ALL[:1], turns=NARROW, swaps=WIDE)[a.arm]
        log = open(OUT / f"controls_{a.arm}_{a.seed}.jsonl", "w"); t0 = time.time()
        for u in range(a.updates + 1):
            if u % EVAL == 0:
                net.eval(); row = dict(update=u, minutes=round((time.time() - t0) / 60, 1), **cells(net)); net.train()
                log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row), flush=True)
            if u == a.updates or (u == 500 and row[dict(varied="held_out", turns="turns_swapped", fixed="unchanged", swaps="swaps_grown")[a.arm]]["alive"] < .15):      # registered stop rule
                break
            C.BLANK = False; O.life(net, world(N, g, perms), learn=True, opt=opt)
        torch.save(net.state_dict(), OUT / f"being_controls_{a.arm}_{a.seed}.pt")
