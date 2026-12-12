import sys, torch, torch.nn.functional as F, tools.s5_room_core as RC, tools.s5_conditions as SC
# Choosing through its own world model instead of the far head's thin act-differences: for each act, the next senses it foretells are fed
# to its own cell (an imagined next state), and that state is judged as it judges any state (its best foretold sum there).
#   worth(a) = foretold felt next(a) + FADE x max over a' of [its usual sum at the imagined state]
# Read: `do` minus `stay` on the first screen beats (held from pressing), told vs untold - by its usual sum and by this imagined one.
DEV = RC.DEV; A = RC.ACTS; n = 1024
for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"])
    for nm, mode, told in (("Ask untold", "ask", False), ("Ask told", "ask", True), ("Carry screen", "carry", None)):
        g = torch.Generator(device=DEV).manual_seed(29501); R = RC.make(mode, n, g); RC.place_free(R, g)
        if told is not None: R.told = torch.full((n,), told, dtype=torch.bool, device=DEV)
        h = torch.zeros(n, 128, device=DEV); felt = torch.zeros(n, device=DEV); last = torch.zeros(n, A, device=DEV); U = []; I = []; W = []
        with torch.no_grad():
            for t in range(6):
                x = net.sense(R.picture(), felt, R.store, last); h = net.cell(x, h); lg = net.logits(h, x); e = torch.eye(A, device=DEV); q = []
                for k in range(A):
                    xn = net.fore(torch.cat([h, e[k][None].expand(n, -1)], 1), x); hn = net.cell(xn, h); q.append(xn[:, RC.FELT] + RC.FADE * net.logits(hn, xn).max(1).values)
                q = torch.stack(q, 1); U.append(lg[:, 4] - lg[:, 0]); I.append(q[:, 4] - q[:, 0]); W.append((q.argmax(1) == 4).float())
                a = torch.zeros(n, dtype=torch.long, device=DEV); al = R.alive.clone(); r, _, _ = R.step(a); felt = r * 10; last = F.one_hot(a, A).float() * al[:, None]
        f = lambda Z: " ".join(f"{float(v):+.2f}" for v in torch.stack(Z).mean(1))
        print(core[5:-3], nm, "| `do` minus `stay`, beats 0-5: usual sum", f(U), "| through imagination", f(I), "| share of lives where imagination's best act is `do`:", " ".join(f"{float(v):.2f}" for v in torch.stack(W).mean(1)), flush=True)
