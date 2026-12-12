import sys, torch, torch.nn.functional as F, tools.s5_room_core as RC, tools.s5_conditions as SC
# Which part of the being is hurt when it grows on lives it does not itself lead? On its OWN argmax lives (home, Carry and Turns):
# what it knows of the WORLD one beat on (picture miss, felt miss on do beats) against what it foretells of ITS OWN FUTURE (far head vs the faded sum of felt that really followed).
DEV = RC.DEV; A = RC.ACTS; L = RC.L; n = 2048; NP = RC.NPIC
for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"]); out = []
    for mode in ("carry", "turns"):
        g = torch.Generator(device=DEV).manual_seed(29401); R = RC.make(mode, n, g); RC.place_free(R, g)
        P = []; X = []; FA = []; AC = []; AL = []

        def beat(b):
            hc = torch.cat([b.h, F.one_hot(b.a, A).float()], 1); P.append(net.fore(hc, b.x)); FA.append(net.judge(hc, b.x)); X.append(b.x); AC.append(b.a); AL.append(b.al)

        RC.roll(net, R, beat=beat)                              # the one life loop (rewiring 12-11)
        X = torch.stack(X); P = torch.stack(P); FA = torch.stack(FA); AC = torch.stack(AC); AL = torch.stack(AL); ok = AL[1:] & AL[:-1]; ok[:RC.SHOW] = False
        fl = X[1:, :, RC.FELT] * AL[1:].float(); Gb = torch.zeros_like(fl); run = torch.zeros(n, device=DEV)
        for t in range(L - 2, -1, -1):
            Gb[t] = run; run = fl[t] + RC.FADE * run                        # beyond the next beat
        pic = ((P[:-1, :, :NP] - X[1:, :, :NP]) ** 2).mean(-1)[ok].mean(); do = ok & (AC[:-1] == 4); fm = ((P[:-1, :, RC.FELT] - X[1:, :, RC.FELT]) ** 2)[do].mean()
        fe = (FA[:-1] - Gb)[ok]; out.append(f"{mode}: picture miss {float(pic):.4f} | felt miss on do beats {float(fm):.3f} | far head: mean foretold {float(FA[:-1][ok].mean()):.2f} really followed {float(Gb[ok].mean()):.2f} rms miss {float((fe ** 2).mean().sqrt()):.2f} | correlation {float(torch.corrcoef(torch.stack([FA[:-1][ok], Gb[ok]]))[0, 1]):.2f}")
    print(core[5:-3], " || ".join(out), flush=True)
