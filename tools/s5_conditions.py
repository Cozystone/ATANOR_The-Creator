"""S5-H read: one being across conditions - room size, width of view, how far a turn turns the body, how fast the store drains -
those it grew in, and two it never lived (between the grown ones, and beyond them). For each condition: its own life by its best
act, and acting anyhow in the very same lives (the floor of that condition). Progress is booked by how many conditions hold.
  PYTHONPATH=. python -m tools.s5_conditions core_x.pt [core_y.pt ...] [--n 2048]"""
import argparse, json, itertools, torch, torch.nn.functional as F
from tools import s5_room_core as RC
from tools import s5_ceilings as S5

DEV = RC.DEV; A = RC.ACTS
CONDS = dict(home=RC.HOME, small=dict(RC.HOME, S=7), large=dict(RC.HOME, S=11), narrow_view=dict(RC.HOME, fov=.75), wide_view=dict(RC.HOME, fov=1.33),
             small_turn=dict(RC.HOME, turn=20), big_turn=dict(RC.HOME, turn=45), slow_drain=dict(RC.HOME, drain=.004), fast_drain=dict(RC.HOME, drain=.008),
             mixed_a=dict(S=11, fov=.75, turn=45, drain=.008), mixed_b=dict(S=7, fov=1.33, turn=20, drain=.004), HELD_between=RC.HELD["between"], HELD_beyond=RC.HELD["beyond"])


def lives(net, world, cond, n, seed):
    RC.set_cond(cond); g = torch.Generator(device=DEV).manual_seed(seed); R = RC.make(world, n, g); RC.place_free(R, g)
    h = torch.zeros(n, 128, device=DEV); felt = torch.zeros(n, device=DEV); last = torch.zeros(n, A, device=DEV); due = torch.zeros(n, device=DEV); wr = torch.zeros(n, device=DEV)
    with torch.no_grad():
        for t in range(RC.L):
            if net is None:
                a = torch.randint(0, A, (n,), generator=g, device=DEV)
            else:
                x = net.sense(R.picture(), felt, R.store, last); h = net.cell(x, h); a = net.logits(h).argmax(1)
            al = R.alive.clone(); d = S5.due_of(R); r, kind, died = R.step(a)
            if RC.TURN_EXTRA:
                R.head = (R.head + ((a == 3).float() - (a == 2).float()) * al.float() * RC.TURN_EXTRA) % (2 * 3.141592653589793)
            due += ((kind == d) & al).float(); wr += ((kind >= 0) & (kind != d) & al).float(); felt = r * 10; last = F.one_hot(a, A).float() * al[:, None]
    return float(due.mean()), float(wr.mean()), float(R.alive.float().mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cores", nargs="+"); ap.add_argument("--n", type=int, default=2048); ap.add_argument("--seeds", nargs="*", type=int, default=[28501, 28502]); a = ap.parse_args()
    out = {}
    floor = {(w, c): [sum(v) / len(a.seeds) for v in zip(*[lives(None, w, CONDS[c], a.n, s) for s in a.seeds])] for w, c in itertools.product(("carry", "turns"), CONDS)}
    for core in a.cores:
        net = RC.RoomCore(128).to(DEV); net.load_state_dict(torch.load(RC.OUT / core, map_location=DEV), strict=False); net.eval(); res = {}
        for w, c in itertools.product(("carry", "turns"), CONDS):
            d, wr, al = [sum(v) / len(a.seeds) for v in zip(*[lives(net, w, CONDS[c], a.n, s) for s in a.seeds])]; fd, fw, fa = floor[(w, c)]
            res[f"{w}/{c}"] = dict(due=round(d, 2), wrong=round(wr, 2), alive=round(al, 3), share=round(d / max(d + wr, 1e-9), 2), floor_due=round(fd, 2), floor_alive=round(fa, 3), x_floor=round(d / max(fd, 1e-9), 1))
            print(core[5:-3], f"{w}/{c}", res[f"{w}/{c}"], flush=True)
        hold = [k for k, v in res.items() if v["due"] >= 3 * v["floor_due"] and v["share"] >= .6]
        print(core[5:-3], f"HOLDS (>= 3x that condition's floor and due share >= .60) in {len(hold)} of {len(res)} conditions:", hold, flush=True); out[core] = res
    RC.set_cond(RC.HOME); json.dump(out, open(RC.OUT / "conditions_read.json", "w"), indent=1)
