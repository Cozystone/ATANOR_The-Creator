"""OG-colleague (registered in OUTER_LOOP_THEORY.md): the day's pieces in one being and one life.
A life: the panel's screen, banner NOT shown - the being has to ask (a press that costs 0.10 of its store) to be shown what feeds;
then the process ends on the change of host; a new process restores the being's 208 numbers; it stands in the room, where in half
of the lives the two turns are swapped. Read in pairs: member A as dealt, member B with food and harm swapped - same start, same
room, same wiring; only the answer to the press differs.
  grow    - from the OG-ask-priced being: lives that are told or untold (half each) and unchanged or turns-swapped (half each)
  save    - first process: beats 0 .. 15 of both members, writes world and the being's running state
  resume  - second process: restored / lost / swapped_state
  PYTHONPATH=. python -m tools.og_colleague grow [--updates 500] | save [pairs] | resume [pairs]"""
import json, sys, time, torch
import torch.nn.functional as F
from tools import og3_room as O
from tools import og_carry as C
from tools import og_ask as A
from tools import og_controls as G

SEED, GROW_SEED, CUT, N, COST = 26632, 26631, C.SHOW, 256, .10
OUT = C.OUT
SRC, BEING = OUT / "being_askpriced_26621.pt", OUT / f"being_colleague_{GROW_SEED}.pt"


class Life(A.Ask):
    def __init__(self, n, g, told=None):
        super().__init__(torch.zeros(n, dtype=torch.long, device=O.DEV), g, told)
        self.perm = G.NARROW.to(O.DEV)[torch.randint(2, (n,), generator=g, device=O.DEV)]

    def step(self, a):
        return super().step(a if self.t < CUT else self.perm.gather(1, a[:, None])[:, 0])   # the screen's press is not rewired


def load(src):
    net = O.Being(assoc=1).to(O.DEV); sd = torch.load(src, map_location=O.DEV); net.load_state_dict(sd["net"] if "net" in sd else sd)
    net.mem_on.fill_(1.); return net


def run(net, R, t0, t1, h, felt, last, kinds, alive, worth):
    with torch.no_grad():
        for t in range(t0, t1):
            h, lg, v, q = net(R.picture(), felt, R.store, last, h); a = lg.argmax(1)
            al = R.alive.clone(); worth.append(R.worth()); r, kind, died = R.step(a)
            kinds.append(kind); alive.append(al); felt = r * 10; last = F.one_hot(a, O.ACTS).float() * al[:, None]
    return h, felt, last


def zero(net, n):
    return torch.zeros(n, net.hid, device=O.DEV), torch.zeros(n, device=O.DEV), torch.zeros(n, O.ACTS, device=O.DEV)


def world(n, swap):
    A.COST, A.ANSWER = COST, True
    R = Life(n, torch.Generator(device=O.DEV).manual_seed(SEED), told=False)
    if swap:
        R.val = -R.val
    return R


def first(R, kinds, alive, n):
    k = torch.stack(kinds); touch = (k >= 0) & (torch.stack(alive) > 0); any_ = touch.any(0); t1 = touch.float().argmax(0)
    k1 = k[t1, torch.arange(n, device=O.DEV)]; food = (R.val[:, :O.K] == O.GAIN).float().argmax(1)
    return (k1 == food) & any_


if __name__ == "__main__":
    mode = sys.argv[1]; assert mode in ("grow", "save", "resume")
    if mode == "grow":
        updates = int(sys.argv[sys.argv.index("--updates") + 1]) if "--updates" in sys.argv else 500
        torch.manual_seed(GROW_SEED); g = torch.Generator(device=O.DEV).manual_seed(GROW_SEED)
        net = load(SRC); opt = torch.optim.Adam(net.parameters(), lr=5e-4); log = open(OUT / f"colleague_grow_{GROW_SEED}.jsonl", "w"); t0 = time.time()
        for u in range(updates + 1):
            if u % 250 == 0:
                net.eval(); row = dict(update=u, minutes=round((time.time() - t0) / 60, 1))
                for name, told in (("untold", False), ("told", True)):
                    A.COST, A.ANSWER = COST, True; n = 512; R = Life(n, torch.Generator(device=O.DEV).manual_seed(SEED + 1), told)
                    kinds, alive, worth = [], [], []; run(net, R, 0, O.L, *zero(net, n), kinds, alive, worth); own = first(R, kinds, alive, n); sw = R.perm[:, 2] == 3
                    row[name] = dict(asked=round(float(R.asked.float().mean()), 3), alive_unchanged=round(float(R.alive[~sw].float().mean()), 3),
                                     alive_turns_swapped=round(float(R.alive[sw].float().mean()), 3), first_own=round(float(own.float().mean()), 3))
                net.train(); log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row), flush=True)
            if u == updates:
                break
            A.COST, A.ANSWER = COST, True; O.life(net, Life(N, g), learn=True, opt=opt)
        torch.save(net.state_dict(), BEING)
    else:
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 32; net = load(BEING); net.eval(); f = OUT / f"colleague_state_{SEED}_{n}.pt"
        if mode == "save":
            sv = {}
            for m in ("A", "B"):
                R = world(n, m == "B"); kinds, alive, worth = [], [], []
                h, felt, last = run(net, R, 0, CUT, *zero(net, n), kinds, alive, worth)
                sv[m] = dict(world={k: v for k, v in R.__dict__.items() if k != "g"}, g=R.g.get_state(), h=h, felt=felt, last=last, kinds=kinds, alive=alive, worth=worth)
            torch.save(sv, f); print(json.dumps(dict(saved=f.name, pairs=n, cut=CUT, asked_A=float(sv["A"]["world"]["asked"].float().mean()),
                                                       asked_B=float(sv["B"]["world"]["asked"].float().mean()))), flush=True)
        else:
            sv = torch.load(f, map_location=O.DEV); out = {}
            for cond in ("restored", "lost", "swapped_state"):
                res = {}
                for m in ("A", "B"):
                    w = sv[m]; R = world(n, m == "B"); R.__dict__.update(w["world"]); R.g.set_state(w["g"].cpu())
                    src = sv["B" if m == "A" else "A"] if cond == "swapped_state" else w
                    st = zero(net, n) if cond == "lost" else (src["h"], src["felt"], src["last"])
                    kinds, alive, worth = list(w["kinds"]), list(w["alive"]), list(w["worth"])
                    run(net, R, CUT, O.L, *st, kinds, alive, worth); res[m] = dict(own=first(R, kinds, alive, n), alive=R.alive.clone(), sw=R.perm[:, 2] == 3)
                both = res["A"]["own"] & res["B"]["own"]; sw = res["A"]["sw"]
                out[cond] = dict(pairs_both_own=int(both.sum()), of=n, both_own_unchanged=f"{int(both[~sw].sum())}/{int((~sw).sum())}",
                                 both_own_turns_swapped=f"{int(both[sw].sum())}/{int(sw.sum())}", A_own=int(res['A']['own'].sum()), B_own=int(res['B']['own'].sum()),
                                 alive_A=round(float(res["A"]["alive"].float().mean()), 3), alive_B=round(float(res["B"]["alive"].float().mean()), 3))
            json.dump(out, open(OUT / f"colleague_{SEED}_{n}.json", "w"), indent=1); print(json.dumps(out), flush=True)
