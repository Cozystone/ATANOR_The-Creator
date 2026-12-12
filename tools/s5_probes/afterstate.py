import sys, torch, torch.nn.functional as F, tools.s5_room_core as RC, tools.s5_conditions as SC
# PRICE, offline, nothing changed in the being: should the judge of "what follows" read the act's NAME or the act's FORETOLD OUTCOME?
# Lives of the being (frozen), all kinds of life; in each life ONE act at a random beat is drawn at random, then it goes on as itself
# (so the faded sum of felt after that beat is a true sample of "this act, then as I do"). Two fresh heads learn that sum from beats at or
# after the tried one:  N = [state, act one-hot] (as the far head is now)  |  O = [state, the next senses it foretells for that act].
# Read on held-out lives: rms miss; on screen beats: spread of worth among stay / fwd / left / right (in the world these are the same there);
# and `do` minus the best other act, told vs untold Ask lives (true difference priced earlier: untold +.3, told -1.1).
DEV = RC.DEV; A = RC.ACTS; L = RC.L; core = sys.argv[1]
net = RC.being(core)
def lives(seed, n=512):
    g = torch.Generator(device=DEV).manual_seed(seed); out = []
    for mode, told in (("ask", False), ("ask", True), ("carry", None), ("turns", None)):
        RC.set_cond({k: v[int(torch.randint(0, len(v), (1,), generator=g, device=DEV))] for k, v in RC.VARY.items()}); R = RC.make(mode, n, g); RC.place_free(R, g)
        if told is not None: R.told = torch.full((n,), told, dtype=torch.bool, device=DEV)
        tb = torch.where(torch.rand(n, generator=g, device=DEV) < .5, torch.randint(0, RC.SHOW, (n,), generator=g, device=DEV), torch.randint(RC.SHOW, L - 1, (n,), generator=g, device=DEV)); ra = torch.randint(0, A, (n,), generator=g, device=DEV)
        h = torch.zeros(n, 128, device=DEV); felt = torch.zeros(n, device=DEV); last = torch.zeros(n, A, device=DEV); H = []; X = []; AC = []; AL = []; FL = []
        with torch.no_grad():
            for t in range(L):
                x = net.sense(R.picture(), felt, R.store, last); h = net.cell(x, h); a = net.logits(h, x).argmax(1); a = torch.where(tb == t, ra, a); al = R.alive.clone()
                r, _, _ = R.step(a); felt = r * 10; last = F.one_hot(a, A).float() * al[:, None]; H.append(h); X.append(x); AC.append(a); AL.append(al); FL.append(felt * al.float())
        H, X, AC, AL, FL = map(torch.stack, (H, X, AC, AL, FL)); G = torch.zeros_like(FL); run = torch.zeros(n, device=DEV)
        for t in range(L - 1, -1, -1): run = FL[t] + RC.FADE * run; G[t] = run          # felt after the act at t, and on
        tt = torch.arange(L, device=DEV)[:, None]; use = AL & (tt >= tb[None]); kind = torch.full((L, n), {("ask", False): 0, ("ask", True): 1, ("carry", None): 2, ("turns", None): 3}[(mode, told)], device=DEV)
        asked_before = torch.zeros(L, n, dtype=torch.bool, device=DEV)
        if mode == "ask":
            pressed = ((AC == 4) & (tt < RC.SHOW)).float().cumsum(0); asked_before = (pressed - ((AC == 4) & (tt < RC.SHOW)).float()) > 0
        out.append((H[use], X[use], AC[use], G[use], kind[use], tt.expand(L, n)[use], asked_before[use]))
    return [torch.cat(z) for z in zip(*out)]
def feats(H, X, a_onehot, which):
    if which == "N": return torch.cat([H, a_onehot], 1)
    with torch.no_grad(): return torch.cat([H, net.fore(torch.cat([H, a_onehot], 1), X)], 1)
Tr = lives(29601, 1024); Te = lives(29602, 512); gm, gs = Tr[3].mean(), Tr[3].std()
print("beats to learn from", len(Tr[3]), "| held out", len(Te[3]), flush=True)
for which in ("N", "O"):
    torch.manual_seed(1); xa = feats(Tr[0], Tr[1], F.one_hot(Tr[2], A).float(), which); f = torch.nn.Sequential(torch.nn.Linear(xa.shape[1], 64), torch.nn.Tanh(), torch.nn.Linear(64, 1)).to(DEV); o = torch.optim.Adam(f.parameters(), 1e-3)
    for i in range(6000):
        j = torch.randint(0, len(xa), (2048,), device=DEV); l = ((f(xa[j])[:, 0] - (Tr[3][j] - gm) / gs) ** 2).mean(); o.zero_grad(); l.backward(); o.step()
    with torch.no_grad():
        H, X, AC, G, K, T, AB = Te; pred = f(feats(H, X, F.one_hot(AC, A).float(), which))[:, 0] * gs + gm; rms = float(((pred - G) ** 2).mean().sqrt())
        Q = torch.stack([f(feats(H, X, F.one_hot(torch.full_like(AC, k), A).float(), which))[:, 0] * gs + gm for k in range(A)], 1)
        scr = T < RC.SHOW; line = f"{core[5:-3]} judge reads {'the ACT NAME' if which == 'N' else 'the FORETOLD OUTCOME'} | rms miss {rms:.2f} | screen beats: spread among stay/fwd/left/right {float(Q[scr][:, :4].std(1).mean()):.3f}"
        for nm, k in (("untold, not yet asked", 0), ("told", 1), ("Carry screen", 2)):
            m = scr & (K == k) & ~AB; d = Q[m][:, 4] - Q[m][:, :4].max(1).values; line += f" | {nm}: do - best other {float(d.mean()):+.2f} (do is best in {float((d > 0).float().mean()):.2f})"
        print(line, flush=True)
