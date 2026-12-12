import sys, json, torch, torch.nn.functional as F, tools.s5_room_core as RC
# A fast bench for one question (12-12): a lesson that is readable and learnable from the being's state is NOT learnt when the read
# takes its one step from all beats of all kinds of life (growth diagnostic: reads A and C). Which way of taking the step learns it?
# The being is FROZEN and lives growth-like batches (the ten kinds of life in turn, conditions varied, its own choices); linear reads
# of "the felt that follows this act", all started from its own felt row, Adam 1e-3, one step per batch unless said:
#   A  all beats, mean squared miss                               (as the being learns: the failing case)
#   B  only the presses on the screen                             (the lesson alone: known to learn, chosen by hand - a yardstick, not a remedy)
#   E  all beats, each beat weighted by its own squared miss over the running mean squared miss (the more it is surprised, the more that beat counts)
#   F  as A, then one more step on the beats of this same batch where it was most wrong (the top 1%; nothing kept after the batch)
#   G  all beats, each KIND of beat counted once: the mean is taken per act taken (5 groups), then over groups (no act's beats outvote another's)
#   S  all beats, plain steps without Adam's own scaling (SGD, same nominal rate x 30)
# Scored before each step on the batch's own beats: told first press / later press / untold first press / touch beats in the room.
DEV = RC.DEV; n = 256; STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 400
net = RC.being(sys.argv[1]); g = torch.Generator(device=DEV).manual_seed(29401); gc = torch.Generator().manual_seed(29402)
reads = {}
for k in "ABEFGS":
    w = torch.nn.Linear(128, 1).to(DEV)
    with torch.no_grad(): w.weight[0].copy_(net.pre[2].weight[RC.FELT]); w.bias.copy_(net.pre[2].bias[RC.FELT])
    reads[k] = (w, torch.optim.SGD(w.parameters(), 3e-2) if k == "S" else torch.optim.Adam(w.parameters(), 1e-3))
run2 = torch.tensor(1., device=DEV); acc = None; nb = 0
for u in range(STEPS):
    kind = RC.MODES[u % len(RC.MODES)]; RC.set_cond({k: v[int(torch.randint(0, len(v), (1,), generator=gc))] for k, v in RC.VARY.items()})
    R = RC.make(kind, n, g); RC.place_free(R, g)
    if kind == "ask": R.told = torch.rand(n, generator=g, device=DEV) < .5
    X, H, AL, K = [], [], [], []
    RC.roll(net, R, beat=lambda b: (X.append(b.x), H.append(torch.cat([b.h, b.last], 1)), AL.append(b.al), K.append(b.kind)))
    X = torch.stack(X); H = torch.stack(H); alv = torch.stack(AL); kd = torch.stack(K)
    with torch.no_grad():
        z = net.pre[0](H[:-1]); z = torch.tanh(z + net.prex(X[:-1]) if net.skp > 0 else z); y = X[1:, :, RC.FELT]; mk = alv[:-1].float(); acts = H[:-1, :, net.hid:]
        press = torch.zeros_like(mk, dtype=torch.bool); first = press.clone(); touch = (kd[:-1] >= 0) & alv[:-1]
        if kind == "ask":
            press[:RC.SHOW] = (acts[:RC.SHOW, :, 4] > 0) & alv[:RC.SHOW]; first = press & (press.float().cumsum(0) == 1)
    row = {}
    for k, (w, opt) in reads.items():
        p = w(z)[..., 0]; e2 = (p - y) ** 2
        with torch.no_grad():
            if kind == "ask":
                told = R.told[None].expand_as(press)
                for c, m in (("told_first", first & told), ("later", press & ~first), ("untold_first", first & ~told)):
                    row[f"{k}_{c}"] = (float((p - y)[m].abs().sum()), float(m.sum()))
            row[f"{k}_touch"] = (float((p - y)[touch].abs().sum()), float(touch.sum()))
        if k == "B":
            if press.sum() == 0: continue
            loss = (e2 * press.float()).sum() / press.sum()
        elif k == "E":
            wgt = (e2.detach() / run2).clamp(max=1e4) * mk; loss = (e2 * wgt).sum() / wgt.sum().clamp(min=1e-6)
        elif k == "G":
            loss = torch.stack([(e2 * (mk * acts[..., i])).sum() / (mk * acts[..., i]).sum().clamp(min=1) for i in range(RC.ACTS)]).mean()
        else:
            loss = (e2 * mk).sum() / mk.sum()
        opt.zero_grad(); loss.backward(); opt.step()
        if k == "E":
            with torch.no_grad(): run2 = .99 * run2 + .01 * ((e2.detach() * mk).sum() / mk.sum())
        if k == "F":
            e2 = ((w(z)[..., 0] - y) ** 2) * mk; top = e2.detach().flatten().topk(max(1, int(.01 * mk.sum()))).values[-1]; m = (e2.detach() >= top).float() * mk
            loss = (e2 * m).sum() / m.sum(); opt.zero_grad(); loss.backward(); opt.step()
    acc = row if acc is None else {k: (acc.get(k, (0, 0))[0] + v[0], acc.get(k, (0, 0))[1] + v[1]) for k, v in {**{kk: (0, 0) for kk in acc}, **row}.items()}
    if kind == "ask": nb += 1
    if (u + 1) % 100 == 0:
        o = {k: round(v[0] / max(v[1], 1), 3) for k, v in acc.items()}
        print(f"steps {u - 98}-{u + 1} | " + " | ".join(f"{k}: told first {o[k + '_told_first']:.2f}, later {o[k + '_later']:.2f}, untold first {o[k + '_untold_first']:.2f}, room touch {o[k + '_touch']:.2f}" for k in reads), flush=True); acc = None
