import sys, torch, torch.nn.functional as F, tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s8_untold as S8
from tools import og3_room as O
# Does what it remembers reach what it foretells? At every touch AFTER its first feeding touch: the felt it foretold for `do`
# on the beat before (near part), and its whole score for `do` minus the best other act, by what the thing in front really was.
DEV = RC.DEV; n = 8192; K = O.K; ACT = int(__import__("os").environ.get("ACT", "1"))
for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(30601); R = S8.Untold(n, g); RC.place_free(R, g); RC.soften(R, .1)
    fedk = torch.full((n,), -1, dtype=torch.long, device=DEV); prev = [None]; acts = [torch.zeros(RC.ACTS, device=DEV)]; S = {k: [0., 0., 0., 0.] for k in ("fed kind again", "another kind that feeds - none", "harmful kind", "empty kind", "before any feeding: feeding kind", "before any feeding: harmful kind")}

    def beat(b):
        hit = (b.kind >= 0) & (b.kind < K) & b.al; ar = torch.arange(n, device=DEV); k = b.kind.clamp(0, K - 1); v = R.val[ar, k]
        if hit.any():
            h, x, lg = b.h.detach(), b.x, b.lg.detach(); acts[0] += torch.bincount(b.a[hit], minlength=RC.ACTS).float()
            with torch.no_grad(): fo = net.fore(torch.cat([h, F.one_hot(torch.full((n,), ACT, device=DEV), RC.ACTS).float()], 1), x)[:, RC.FELT]
            oth = lg.clone(); oth[:, ACT] = -1e9; mar = lg[:, ACT] - oth.amax(1)
            for nm, m in (("fed kind again", hit & (fedk >= 0) & (k == fedk)), ("harmful kind", hit & (fedk >= 0) & (v < 0)), ("empty kind", hit & (fedk >= 0) & (v == 0)),
                          ("before any feeding: feeding kind", hit & (fedk < 0) & (v > 0)), ("before any feeding: harmful kind", hit & (fedk < 0) & (v < 0))):
                if m.any(): S[nm][0] += float(fo[m].sum()); S[nm][1] += float(mar[m].sum()); S[nm][2] += float((b.r[m] * 10).sum()); S[nm][3] += float(m.sum())
        first = hit & (b.r > .001) & (fedk < 0); fedk[first] = k[first]
        prev[0] = (b.h.detach().clone(), b.x.detach().clone(), b.lg.detach().clone())

    RC.roll(net, R, beat=beat)
    print('acts that made the touches (stay, forward, left, right, do):', [round(float(v), 2) for v in acts[0] / acts[0].sum()], flush=True)
    for nm, (a, m_, r, c) in S.items():
        if c: print(f"{core[5:-3]} | touches of the {nm} ({int(c)}): foretold felt for the act {a / c:+.2f} | that act minus its best other act {m_ / c:+.2f} | really felt {r / c:+.2f}", flush=True)
