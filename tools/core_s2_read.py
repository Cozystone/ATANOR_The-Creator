"""S2 read (registered in OUTER_LOOP_THEORY.md): what the being does from WATCHING alone. Asking is barred (act 2 becomes pass),
so no banner ever comes; the job can only come from the six watched presses. Also the ideal observer's ceiling.
  C0_DEV=cpu PYTHONPATH=. python -m tools.core_s2_read [--ceiling] [--cores core_c6_64_27301.pt ...] [--seeds ...]"""
import argparse, itertools, json, torch, torch.nn.functional as F
from tools import core_c0 as C


def ceiling(n=20000, seed=5):
    """An ideal observer who knows the bench (the other is right 85%, the job is an ordered pair): share of lives where its best
    guess of the pair, from the six presses and outcomes, is the true pair - and, without outcomes, from the kinds alone."""
    g = torch.Generator(device=C.DEV).manual_seed(seed); R = C.Life(n, g, "shown"); out = {}
    for name, use_out in (("shown", True), ("hidden", False)):
        ok = 0
        for i in range(n):
            K = int(R.K[i]); ek = R.ek[i].tolist(); eb = R.eb[i].tolist(); best, bl = None, -1e9
            for x, y in itertools.permutations(range(K), 2):
                ph, ll = 0, 0.
                for k, b in zip(ek, eb):
                    due = (x, y)[ph]
                    if use_out:
                        if (k == due) != (b > 0):
                            ll = -1e9; break
                        ll += torch.log(torch.tensor(.85 if k == due else .15 / (K - 1))).item(); ph = 1 - ph if k == due else ph
                    else:                                                                 # outcomes unseen: sum over both readings is costly; take the likelier reading step by step
                        ll += torch.log(torch.tensor(.85 if k == due else .15 / (K - 1))).item(); ph = 1 - ph if k == due else ph
                if ll > bl:
                    best, bl = (x, y), ll
            ok += best == tuple(R.two[i].tolist())
        out[name] = round(ok / n, 3)
    return out


def live(net, mode, n, seed, other=.85):
    g = torch.Generator(device=C.DEV).manual_seed(seed); R = C.Life(n, g, mode); h = torch.zeros(n, net.hid, device=C.DEV); felt = torch.zeros(n, device=C.DEV); last = torch.zeros(n, 3, device=C.DEV); st = {}
    with torch.no_grad():
        for t in range(C.T):
            x = C.adapt(R.see(felt, last), st); h, _, _ = net(x, h); hk = [torch.cat([h, F.one_hot(torch.full((n,), k, device=C.DEV), 3).float()], 1) for k in range(3)]
            lg = torch.stack([net.pre(z)[:, 15] + net.far(z)[:, 0] for z in hk], 1); lg[:, 2] = -1e9; a = lg.argmax(1); r = R.step(a); felt = r * 10; last = F.one_hot(a, 3).float()
    return dict(due=round(float(R.right.sum() / R.pressed.sum().clamp(min=1)), 3), first=round(float((R.first == 1).float().sum() / (R.first >= 0).float().sum().clamp(min=1)), 3), store=round(float(R.store.mean()), 3), presses=round(float(R.pressed.mean()), 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ceiling", action="store_true"); ap.add_argument("--cores", nargs="*", default=["core_c6_64_27301.pt", "core_c6_64_27302.pt"]); ap.add_argument("--seeds", nargs="*", type=int, default=[27601, 27602, 27603]); a = ap.parse_args()
    if a.ceiling:
        print(json.dumps(dict(ceiling_pair_right=ceiling())))
    else:
        C.ADAPT = "arrive"
        for c in a.cores:
            net = C.Core(64).to(C.DEV); net.load_state_dict(torch.load(C.OUT / c, map_location=C.DEV), strict=False); net.eval()
            for mode in ("shown", "hidden", "shuffled", "none"):
                rows = [live(net, mode, 4096, s) for s in a.seeds]; print(c, mode, {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in rows[0]}, flush=True)
