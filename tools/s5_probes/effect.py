import sys, torch, torch.nn.functional as F, tools.s5_room_core as RC, tools.s5_conditions as SC
# Is a sign of NEED already inside its own model of the world? On the screen beats of Ask lives, before it has asked:
# how different is the next picture it foretells for `do` from the one it foretells for `stay` (its own imagined effect of asking),
# told vs untold - and how different is the real next picture (press vs no press)? Also the same on plain Carry screens (pressing does nothing).
DEV = RC.DEV; A = RC.ACTS; n = 1024; NP = RC.NPIC
def nextpic(R):
    return R.picture().flatten(1)
for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"])
    for nm, mode, told in (("Ask untold", "ask", False), ("Ask told", "ask", True), ("Carry (told, pressing does nothing)", "carry", None)):
        g = torch.Generator(device=DEV).manual_seed(29501); R = RC.make(mode, n, g); RC.place_free(R, g)
        if told is not None: R.told = torch.full((n,), told, dtype=torch.bool, device=DEV)
        IM = []; FE = []

        def act(t, lg, x, h):                                   # it is held from pressing on these beats so the question stays open
            e = torch.eye(A, device=DEV); p = [net.fore(torch.cat([h, e[k][None].expand(n, -1)], 1), x) for k in (0, 4)]
            IM.append(((p[1][:, :NP] - p[0][:, :NP]) ** 2).mean(1)); FE.append(p[1][:, RC.FELT] - p[0][:, RC.FELT])
            return torch.zeros(n, dtype=torch.long, device=DEV)

        RC.roll(net, R, act=act, beats=6)                       # the one life loop (rewiring 12-11)
        IM = torch.stack(IM); FE = torch.stack(FE)
        print(core[5:-3], nm, "| imagined effect of `do` on the next picture (mean sq. difference from `stay`), beats 0-5:", " ".join(f"{float(v):.5f}" for v in IM.mean(1)), "| foretold felt, do minus stay:", " ".join(f"{float(v):+.2f}" for v in FE.mean(1)), flush=True)
