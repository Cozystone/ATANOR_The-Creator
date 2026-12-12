"""PRICE, offline, the being frozen: can a small judge learn that a press on the screen is worth it ONLY where it has not been told -
and does it matter whether the judge reads the act's NAME or the act's FORETOLD OUTCOME?
Ask lives of the being, told and untold in halves. On the screen its hand is led by the world in one of two ways, drawn per life:
never presses / presses once at a beat drawn at random; from the room's first beat on it lives by its own acts.
Honest targets only: from never-press lives every screen beat (act not `do`, then never pressing: the lived sum of an unasked life);
from press lives the pressing beat alone (`do`, then as it goes). The sum is the faded felt from that beat on.
Two fresh 64-unit heads learn it:  N = [state, act one-hot]  |  O = [state, the next senses it foretells for that act].
Read on held-out lives, screen beats before any press: worth(`do`) minus worth(its best other act), told against untold; the truth
is printed beside it (mean lived sum of press lives minus never-press lives). Also after how many steps of learning each head gets the sign right.
  PYTHONPATH=. python tools/s5_probes/press_judge.py core_x.pt"""
import sys, torch, torch.nn.functional as F
import tools.s5_room_core as RC

DEV = RC.DEV; A = RC.ACTS; L = RC.L; SHOW = RC.SHOW; core = sys.argv[1]
net = RC.being(core)


def lives(seed, n):
    g = torch.Generator(device=DEV).manual_seed(seed); out = []; truth = {}
    for told in (False, True):
        RC.set_cond({k: v[int(torch.randint(0, len(v), (1,), generator=g, device=DEV))] for k, v in RC.VARY.items()}); R = RC.make("ask", n, g); RC.place_free(R, g)
        R.told = torch.full((n,), told, dtype=torch.bool, device=DEV); press = torch.rand(n, generator=g, device=DEV) < .5; tb = torch.randint(0, SHOW, (n,), generator=g, device=DEV)
        H = []; X = []; AC = []; AL = []; FL = []

        def act(t, lg, x, h):
            a = lg.argmax(1)
            if t < SHOW:                                         # the world leads its hand on the screen: no press, or one press at its beat
                a = torch.where(a == 4, torch.zeros_like(a), a); a = torch.where(press & (tb == t), torch.full_like(a, 4), a)
            return a

        RC.roll(net, R, act=act, beat=lambda b: (H.append(b.h), X.append(b.x), AC.append(b.a), AL.append(b.al), FL.append(b.felt * b.al.float())))
        H, X, AC, AL, FL = map(torch.stack, (H, X, AC, AL, FL)); G = torch.zeros_like(FL); run = torch.zeros(n, device=DEV)
        for t in range(L - 1, -1, -1):
            run = FL[t] + RC.FADE * run; G[t] = run
        tt = torch.arange(L, device=DEV)[:, None].expand(L, n); scr = tt < SHOW
        use = AL & scr & ((~press[None]) | (tt == tb[None]))     # honest targets only (see the note above)
        before = AL & scr & ((~press[None]) | (tt <= tb[None]))  # beats on which the question is still open
        out.append((H[use], X[use], AC[use], G[use], torch.full((int(use.sum()),), int(told), device=DEV), H[before & (tt < 8)], X[before & (tt < 8)]))
        truth[told] = (float(G[0][press].mean()), float(G[0][~press].mean()))
    return out, truth


def feats(H, X, onehot, which):
    if which == "N":
        return torch.cat([H, onehot], 1)
    with torch.no_grad():
        return torch.cat([H, net.fore(torch.cat([H, onehot], 1), X)], 1)


(tr_u, tr_t), tru = lives(29801, 2048); (te_u, te_t), tru_te = lives(29802, 1024)
Htr = torch.cat([tr_u[0], tr_t[0]]); Xtr = torch.cat([tr_u[1], tr_t[1]]); Atr = torch.cat([tr_u[2], tr_t[2]]); Gtr = torch.cat([tr_u[3], tr_t[3]]); gm, gs = Gtr.mean(), Gtr.std()
print(core[5:-3], "beats to learn from", len(Gtr), "| share that are presses", round(float((Atr == 4).float().mean()), 3),
      "| truth, lived sum from the life's first beat, press minus never: untold", round(tru_te[False][0] - tru_te[False][1], 2), "| told", round(tru_te[True][0] - tru_te[True][1], 2), flush=True)
for which in ("N", "O"):
    torch.manual_seed(1); xa = feats(Htr, Xtr, F.one_hot(Atr, A).float(), which); f = torch.nn.Sequential(torch.nn.Linear(xa.shape[1], 64), torch.nn.Tanh(), torch.nn.Linear(64, 1)).to(DEV); o = torch.optim.Adam(f.parameters(), 1e-3); line = []
    for i in range(1, 8001):
        j = torch.randint(0, len(xa), (2048,), device=DEV); l = ((f(xa[j])[:, 0] - (Gtr[j] - gm) / gs) ** 2).mean(); o.zero_grad(); l.backward(); o.step()
        if i in (250, 1000, 4000, 8000):
            with torch.no_grad():
                d = []
                for H, X in ((te_u[5], te_u[6]), (te_t[5], te_t[6])):
                    Q = torch.stack([f(feats(H, X, F.one_hot(torch.full((len(H),), k, device=DEV), A).float(), which))[:, 0] * gs + gm for k in range(A)], 1)
                    dd = Q[:, 4] - Q[:, :4].max(1).values; d.append((float(dd.mean()), float((dd > 0).float().mean())))
            line.append(f"after {i}: untold {d[0][0]:+.2f} (press best in {d[0][1]:.2f}) told {d[1][0]:+.2f} (press best in {d[1][1]:.2f})")
    print(core[5:-3], "judge reads", "the ACT NAME      " if which == "N" else "the FORETOLD OUTCOME", "| press minus best other act | " + " | ".join(line), flush=True)
