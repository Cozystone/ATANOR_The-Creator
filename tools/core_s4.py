"""S4 (late information): a life whose answer comes LATE. After it asks, the banner appears only `delay` beats later; and lives
whose demo misleads, so that it starts wrong and must put itself right with what it is given mid-life.
  C0_DEV=cpu PYTHONPATH=. python -m tools.core_s4 [--cores ...] [--seeds ...]"""
import argparse, json, torch, torch.nn.functional as F
from tools import core_c0 as C


class Late(C.Life):
    def __init__(s, n, g, mode="none", delay=0, mislead=False, quiet=False, lag=0, told=False, show=0):
        super().__init__(n, g, mode, torch.full((n,), told, dtype=torch.bool, device=C.DEV)); s.show[:] = show; s.delay = delay; s.quiet[:] = quiet; s.lag[:] = lag; s.vis = torch.zeros(n, dtype=torch.bool, device=C.DEV)
        if mislead:                                                                     # the watched other worked the REVERSED job (y then x): what it shows is wrong for this life
            s.two = s.two.flip(1)

    def see(s, felt, last):
        asked = s.asked; s.vis = asked & (s.t >= s.ask_beat + s.delay) & (s.ask_beat >= 0); s.asked = s.vis; x = super().see(felt, last); s.asked = asked; return x


def live(net, n, seed, mode, delay=0, mislead=False, force6=False, quiet=False, lag=0, told=False, show=0):
    g = torch.Generator(device=C.DEV).manual_seed(seed); R = Late(n, g, mode, delay, mislead, quiet, lag, told, show); h = torch.zeros(n, net.hid, device=C.DEV); felt = torch.zeros(n, device=C.DEV); last = torch.zeros(n, 3, device=C.DEV); st = {}
    z = lambda: torch.zeros(n, device=C.DEV); pw, rw, pa, ra, pb, rb = z(), z(), z(), z(), z(), z()
    with torch.no_grad():
        for t in range(C.T):
            x = C.adapt(R.see(felt, last), st); h, _, _ = net(x, h); hk = [torch.cat([h, F.one_hot(torch.full((n,), k, device=C.DEV), 3).float()], 1) for k in range(3)]
            a = torch.stack([net.pre(q)[:, 15] + net.far(q)[:, 0] for q in hk], 1).argmax(1)
            if force6 and t == C.E:
                a = torch.full_like(a, 2)
            wait = R.asked & ~R.vis; vis = R.vis.clone(); ok = (a == 1) & (R.thing == R.due()) & (t >= C.E); pr = ((a == 1) & (t >= C.E)).float(); okf = ok.float()
            pb += pr * (~R.asked).float(); rb += okf * (~R.asked).float(); pw += pr * wait.float(); rw += okf * wait.float(); pa += pr * vis.float(); ra += okf * vis.float()
            r = R.step(a); felt = r * 10; last = F.one_hot(a, 3).float()
    sh = lambda r_, p_: round(float(r_.sum() / p_.sum().clamp(min=1)), 3); ab = R.ask_beat[R.ask_beat >= 0].float()
    return dict(asked=round(float(R.asked.float().mean()), 3), ask_beat=float(ab.median()) if len(ab) else -1., before=sh(rb, pb), wait_due=sh(rw, pw), wait_presses=round(float(pw.sum() / R.asked.float().sum().clamp(min=1)), 2),
                after=sh(ra, pa), store=round(float(R.store.mean()), 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cores", nargs="*", default=["core_c6_64_27301.pt", "core_c6_64_27302.pt"]); ap.add_argument("--seeds", nargs="*", type=int, default=[44001]); a = ap.parse_args(); C.ADAPT = "arrive"
    for c in a.cores:
        net = C.Core(64).to(C.DEV); net.load_state_dict(torch.load(C.OUT / c, map_location=C.DEV), strict=False); net.eval()
        for nm, kw in (("no demo, answer at once", dict(mode="none")), ("no demo, answer 4 late", dict(mode="none", delay=4)), ("no demo, answer 10 late", dict(mode="none", delay=10)),
                       ("misleading demo, answer at once", dict(mode="shown", mislead=True)), ("misleading demo, ask forced at 6", dict(mode="shown", mislead=True, force6=True)), ("misleading demo, answer 4 late", dict(mode="shown", mislead=True, delay=4)), ("quiet, no demo", dict(mode="none", quiet=True)), ("quiet, shown", dict(mode="shown", quiet=True)), ("quiet, answer 4 late", dict(mode="none", quiet=True, delay=4)), ("quiet, answer 10 late", dict(mode="none", quiet=True, delay=10)), ("lagged, no demo", dict(mode="none", lag=12)), ("lagged, shown", dict(mode="shown", lag=12)), ("lagged, answer 4 late", dict(mode="none", lag=12, delay=4)), ("lagged, told", dict(mode="none", lag=12, told=True)), ("lagged, ask forced at 6", dict(mode="none", lag=12, force6=True)), ("told", dict(mode="none", told=True)), ("brief, told", dict(mode="none", told=True, show=4)), ("brief, no demo", dict(mode="none", show=4)), ("brief, ask forced at 6", dict(mode="none", show=4, force6=True))):
            rows = [live(net, 4096, s, **kw) for s in a.seeds]; print(c[8:-3], nm, {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in rows[0]}, flush=True)
