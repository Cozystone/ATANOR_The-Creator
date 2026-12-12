"""Its foretelling of what a `do` will feel like, split by what the `do` met (own argmax lives, home, Carry and Turns):
a touch of what feeds / a touch of anything else / a `do` into the air. Squared miss of the felt it foretold one beat on.
  PYTHONPATH=. python tools/s5_probes/felt_by_touch.py core_x.pt [core_y.pt ...]"""
import sys, torch, torch.nn.functional as F
import tools.s5_room_core as RC, tools.s5_conditions as SC

DEV = RC.DEV; A = RC.ACTS; n = 2048
for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"]); out = []
    for mode in ("carry", "turns"):
        g = torch.Generator(device=DEV).manual_seed(29401); R = RC.make(mode, n, g); RC.place_free(R, g); S = {k: [0., 0.] for k in ("feeds", "other", "air")}

        def beat(b):
            if b.t < RC.SHOW:
                return
            with torch.no_grad():
                p = net.fore(torch.cat([b.h, F.one_hot(b.a, A).float()], 1), b.x)[:, RC.FELT]; e = (p - b.felt) ** 2; do = b.al & (b.a == 4)
                for k, m in (("feeds", do & (b.kind == b.d)), ("other", do & (b.kind >= 0) & (b.kind != b.d)), ("air", do & (b.kind < 0))):
                    S[k][0] += float(e[m].sum()); S[k][1] += float(m.sum())

        RC.roll(net, R, beat=beat)
        out.append(f"{mode}: " + " | ".join(f"{k} miss {S[k][0] / max(S[k][1], 1):.3f} (n {int(S[k][1])})" for k in S))
    print(core[5:-3], " || ".join(out), flush=True)
