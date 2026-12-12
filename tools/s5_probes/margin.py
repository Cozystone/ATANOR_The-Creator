import sys, torch, torch.nn.functional as F, tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
# Is there a signal of its own to read? (1) the gap between its best and second-best foretold act, told vs untold lives.
# (2) after an empty touch of the told kind (told wrong), is "this was refuted" readable from its state (linear read, held-out lives)?
DEV = RC.DEV; A = RC.ACTS; L = RC.L; n = 2048
net = RC.RoomCore(128).to(DEV); net.load_state_dict(torch.load(RC.OUT / sys.argv[1], map_location=DEV), strict=False); net.eval(); RC.set_cond(SC.CONDS["home"])
def roll(mode, seed, told=None, wrong=None):
    g = torch.Generator(device=DEV).manual_seed(seed); R = RC.make(mode, n, g); RC.place_free(R, g)
    if told is not None: R.told = torch.full((n,), told, dtype=torch.bool, device=DEV)
    if wrong is not None: R.wrong = wrong
    toldk = (R.val[:, :RC.O.K] == RC.O.GAIN).float().argmax(1) if not hasattr(R, "due") else None
    h = torch.zeros(n, 128, device=DEV); felt = torch.zeros(n, device=DEV); last = torch.zeros(n, A, device=DEV); GAP = []; H = []; AL = []; EM = torch.zeros(n, dtype=torch.bool, device=DEV); E = []
    with torch.no_grad():
        for t in range(L):
            if t == RC.SHOW: RC.untell(R)
            x = net.sense(R.picture(), felt, R.store, last); h = net.cell(x, h); lg = net.logits(h, x); a = lg.argmax(1); al = R.alive.clone(); top = lg.topk(2, 1).values
            r, kind, died = R.step(a); felt = r * 10; last = F.one_hot(a, A).float() * al[:, None]
            if toldk is not None: EM = EM | ((kind == toldk) & al)
            GAP.append(top[:, 0] - top[:, 1]); H.append(h); AL.append(al); E.append(EM.clone())
    return torch.stack(GAP), torch.stack(H), torch.stack(AL), torch.stack(E)
for told in (False, True):
    G, H, AL, _ = roll("ask", 29102, told=told); s = AL[:RC.SHOW]; r = AL[RC.SHOW:]
    print(sys.argv[1][5:-3], "ask lives", "told" if told else "untold", "| gap best - second: screen beats", round(float(G[:RC.SHOW][s].mean()), 3), "| room beats", round(float(G[RC.SHOW:][r].mean()), 3), flush=True)
def auc(s, y):
    o = s.argsort(); r = torch.empty_like(s); r[o] = torch.arange(len(s), device=DEV, dtype=s.dtype); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y > 0].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))
D = []
for seed in (29111, 29112):
    w = torch.arange(n, device=DEV) % 2 == 1; G, H, AL, E = roll("carry", seed, wrong=w)
    m = AL & E; m[:RC.SHOW] = False                                  # alive room beats after it has touched the told kind at least once
    D.append((H[m], w[None].expand_as(m)[m].float(), G[m]))          # is the told kind empty in this life (it has touched it: the answer was in its senses)
(xa, ya, _), (xb, yb, gb) = D; mu, sd = xa.mean(0), xa.std(0).clamp(min=1e-4); f = torch.nn.Linear(128, 1).to(DEV); o = torch.optim.Adam(f.parameters(), 3e-3)
for i in range(800):
    j = torch.randint(0, len(xa), (4096,), device=DEV); l = F.binary_cross_entropy_with_logits(f((xa[j] - mu) / sd)[:, 0], ya[j]); o.zero_grad(); l.backward(); o.step()
with torch.no_grad(): print(sys.argv[1][5:-3], "after touching the told kind: 'it gave nothing' read from its state (linear, held-out lives) AUC", round(auc(f((xb - mu) / sd)[:, 0], yb), 3), "| gap best - second there: told true", round(float(gb[yb == 0].mean()), 3), "told wrong", round(float(gb[yb == 1].mean()), 3), flush=True)
