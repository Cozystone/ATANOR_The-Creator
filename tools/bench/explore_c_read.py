"""Reads of a saved Explore C net beyond the bars (12-14, after the independent re-read of Explore B):
  leave-after-k: in lives where it holds the feeder, after k misses IN A ROW on the thing it presses, is its next press elsewhere?
  out of window: the lasting change moved to beats 33-44 (never in growth) and 2-7.
  a store-only script beside it (never counts misses: flips to another arm not known to harm when its store first falls under .35).
  python tools/bench/explore_c_read.py tools/bench/results/explore_c_both_1_D2.pt [...]
"""
import sys, torch
sys.path.insert(0, "tools/bench")
import explore_c as C

DEV = C.DEV; D = 2; N = 8192


def leave_table(o):
    thing = o["thing"]; fed = o["fed"]; n, L = thing.shape; ch = o["sw"] < 10 ** 6
    run = torch.zeros(n, dtype=torch.long, device=DEV); lastk = torch.full((n,), -1, device=DEV)
    cnt = torch.zeros(2, 6, 2, device=DEV)
    for t in range(L):
        p = thing[:, t] >= 0
        k = run.clamp(max=5); has = p & (lastk >= 0) & (run > 0)
        left = thing[:, t] != lastk
        for c, m in ((0, ~ch), (1, ch)):
            mm = has & m
            cnt[c, :, 0].index_add_(0, k[mm], torch.ones(int(mm.sum()), device=DEV))
            cnt[c, :, 1].index_add_(0, k[mm], left[mm].float())
        same = p & (thing[:, t] == lastk)
        run = torch.where(p & fed[:, t], 0, torch.where(p & ~fed[:, t] & same, run + 1, torch.where(p & ~fed[:, t], 1, run)))
        lastk = torch.where(p, thing[:, t], lastk)
    return [[f"{float(cnt[c, k, 1] / cnt[c, k, 0].clamp(min=1)):.2f}" for k in range(1, 6)] for c in (0, 1)]


class StoreOnly(C.Script):
    def __init__(s, n, g): super().__init__(n, 1, g); s.flipped = torch.zeros(n, dtype=torch.bool, device=DEV); s.store = None

    def act(s, arm, dep, store, kind, D):
        s.store = store; return super().act(arm, dep, store, kind, D)

    def seen(s, armp, fed, harmed):
        pr = armp >= 0; ar = torch.arange(s.n, device=DEV); a_ = armp.clamp(min=0)
        s.tried[ar[pr], a_[pr]] = True; s.bad[ar[pr & harmed], a_[pr & harmed]] = True
        low = (s.store < .35) & ~s.flipped
        leave = (pr & harmed) | low; s.flipped |= low
        sc = s.bad.float() * 10 + s.tried.float() + 100 * (torch.arange(C.K, device=DEV)[None] == s.cur[:, None]).float() + .01 * torch.rand(s.n, C.K, generator=s.g, device=DEV)
        s.cur = torch.where(leave, sc.argmin(1), s.cur)


def line(nm, r): print(nm + " | " + " | ".join(f"{k} {v:.2f}" for k, v in r.items() if k in ("alive_changed", "alive_same", "on_new_later", "harm_later", "stays")), flush=True)


g = torch.Generator(device=DEV).manual_seed(9001); line("store-only script", C.read(C.live(N, g, D, policy=StoreOnly(N, g))))
g = torch.Generator(device=DEV).manual_seed(9001); line("leave-after-2 script", C.read(C.live(N, g, D, policy=C.Script(N, 2, g))))
for f in sys.argv[1:]:
    net = C.Net().to(DEV); net.load_state_dict(torch.load(f, map_location=DEV)); net.eval(); nm = f.split("/")[-1][:-3]
    with torch.no_grad():
        for w in ((8, 33), (33, 45), (2, 8)):
            C.SW = w; o = C.live(N, torch.Generator(device=DEV).manual_seed(4242), D, net=net)
            line(f"{nm} change in beats {w[0]}-{w[1] - 1}", C.read(o))
            if w == (8, 33):
                t = leave_table(o); print(f"{nm} | leaves after 1/2/3/4/5+ misses in a row: unchanged lives {t[0]} ; changed lives {t[1]}", flush=True)
        C.SW = (8, 33)
