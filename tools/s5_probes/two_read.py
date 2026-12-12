import sys, torch, tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s7_two_needs as S7
# Outcome-specific devaluation in the two-need life (reads only, argmax, home, 2,048 lives):
# touches of the kind that feeds the first store / the second store, per life with 95% interval, when
#   both stores start at .5 (as the life is) | the first store is held full | the second store is held full | both held full
# A being that goes by its body: held full on one, it leaves that kind and keeps taking the other. A habit of taking them in turn: no change.
DEV = RC.DEV; n = 2048
ci = lambda d: f"{float(d.mean()):.2f} [{float(d.mean() - 1.96 * d.std() / n ** .5):.2f}, {float(d.mean() + 1.96 * d.std() / n ** .5):.2f}]"
for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"])
    for nm, h1, h2 in (("as the life is", False, False), ("first store held full", True, False), ("second store held full", False, True), ("both held full", True, True)):
        g = torch.Generator(device=DEV).manual_seed(29711); R = S7.Two(n, g); RC.place_free(R, g); f = torch.zeros(n, device=DEV); w = torch.zeros(n, device=DEV); hm = torch.zeros(n, device=DEV)
        if h1: R.store[:] = 1.
        if h2: R.store2[:] = 1.

        def beat(b):
            global f, w, hm
            hit = (b.kind >= 0) & b.al; f += (hit & (b.kind == R.two[:, 0])).float(); w += (hit & (b.kind == R.two[:, 1])).float(); hm += (hit & (b.kind != R.two[:, 0]) & (b.kind != R.two[:, 1])).float()
            if h1: R.store[R.alive] = 1.
            if h2: R.store2[R.alive] = 1.

        RC.roll(net, R, beat=beat)
        print(f"{core[5:-3]} | {nm} | touches a life: kind for the first store {ci(f)} | kind for the second {ci(w)} | harming kind {float(hm.mean()):.2f} | alive at end {float(R.alive.float().mean()):.2f}", flush=True)
