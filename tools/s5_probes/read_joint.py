import sys, torch, tools.s5_room_core as RC
# Is the felt after a told first press linearly readable from z TOGETHER WITH everything else the read has to foretell?
# The being frozen, growth-like batches (as read_bench.py). The best linear read (least squares, light hold) is fitted on
#   all beats of all lives | all beats, with the beats of the screen and of the room given separate reads (two reads, chosen by a known mark)
#   | the presses only
# and scored on fresh batches: told first press / later press / untold first press / room touch beats / all beats.
DEV = RC.DEV; n = 256; D = 129


def batches(seed, k):
    g = torch.Generator(device=DEV).manual_seed(seed); gc = torch.Generator().manual_seed(seed + 1)
    for u in range(k):
        kind = RC.MODES[u % len(RC.MODES)]; RC.set_cond({q: v[int(torch.randint(0, len(v), (1,), generator=gc))] for q, v in RC.VARY.items()})
        R = RC.make(kind, n, g); RC.place_free(R, g)
        if kind == "ask": R.told = torch.rand(n, generator=g, device=DEV) < .5
        X, H, AL, K = [], [], [], []
        RC.roll(net, R, beat=lambda b: (X.append(b.x), H.append(torch.cat([b.h, b.last], 1)), AL.append(b.al), K.append(b.kind)))
        X = torch.stack(X); H = torch.stack(H); alv = torch.stack(AL); kd = torch.stack(K)
        with torch.no_grad():
            z = net.pre[0](H[:-1]); z = torch.tanh(z + net.prex(X[:-1]) if net.skp > 0 else z); z = torch.cat([z, torch.ones_like(z[..., :1])], -1).double(); y = X[1:, :, RC.FELT].double(); mk = alv[:-1]; acts = H[:-1, :, net.hid:]
            press = torch.zeros_like(mk); first = press.clone(); scr = torch.zeros_like(mk); scr[:RC.SHOW] = mk[:RC.SHOW]; told = torch.zeros_like(mk)
            if kind == "ask":
                press[:RC.SHOW] = (acts[:RC.SHOW, :, 4] > 0) & alv[:RC.SHOW]; first = press & (press.float().cumsum(0) == 1); told = R.told[None].expand_as(press)
            yield z, y, mk, dict(told_first=first & told, later=press & ~first, untold_first=first & ~told, touch=(kd[:-1] >= 0) & mk, all=mk), press, scr


net = RC.being(sys.argv[1]); S = {k: [torch.zeros(D, D, device=DEV, dtype=torch.double), torch.zeros(D, device=DEV, dtype=torch.double), 0.] for k in ("all", "screen", "room", "press")}
for z, y, mk, cats, press, scr in batches(29501, 150):
    for k, m in (("all", mk), ("screen", scr), ("room", mk & ~scr), ("press", press)):
        zz = z[m]; S[k][0] += zz.T @ zz; S[k][1] += zz.T @ y[m]; S[k][2] += len(zz)
W = {k: torch.linalg.solve(a + 1e-6 * c * torch.eye(D, device=DEV, dtype=torch.double), b) for k, (a, b, c) in S.items()}
own = torch.cat([net.pre[2].weight[RC.FELT], net.pre[2].bias[RC.FELT][None]]).double()
E_ = {}
for z, y, mk, cats, press, scr in batches(29601, 60):
    preds = dict(own=z @ own, all_beats=z @ W["all"], screen_and_room_apart=torch.where(scr, z @ W["screen"], z @ W["room"]), presses_only=z @ W["press"])
    for nm, p in preds.items():
        for c, m in cats.items():
            a = E_.setdefault((nm, c), [0., 0.]); a[0] += float((p - y)[m].abs().sum()); a[1] += float(m.sum())
for nm in ("own", "all_beats", "screen_and_room_apart", "presses_only"):
    print(f"{sys.argv[1][5:-3]} | best linear read fitted on: {nm} | miss: " + " | ".join(f"{c} {E_[(nm, c)][0] / max(E_[(nm, c)][1], 1):.3f}" for c in ("told_first", "later", "untold_first", "touch", "all")), flush=True)
