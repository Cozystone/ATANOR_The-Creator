import sys, torch, torch.nn.functional as F, tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
# Untold lives: (a) if its body is made to ask at beat 2 of the screen, does it then use what it is shown? (b) what does it foretell
# for asking against the other acts at that beat, and what really followed (faded sum of felt, its own acts afterwards)?
DEV = RC.DEV; A = RC.ACTS; L = RC.L; n = 2048
for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"])
    for force in (False, True):
        g = torch.Generator(device=DEV).manual_seed(29102); R = RC.make("ask", n, g); RC.place_free(R, g)
        due = torch.zeros(n, device=DEV); wr = torch.zeros(n, device=DEV); FL = []; K = {}

        def act(t, lg, x, h, force=force):
            a = lg.argmax(1)
            if t == 2:
                hc = torch.cat([h[:, None].expand(-1, A, -1), torch.eye(A, device=DEV)[None].expand(n, -1, -1)], -1)
                K.update(LG=lg.clone(), NEAR=net.fore(hc, x[:, None].expand(-1, A, -1))[..., RC.FELT], FAR=net.judge(hc, x[:, None].expand(-1, A, -1)))
                if force: a = torch.full_like(a, 4)
            return a

        def beat(b):
            global due, wr
            tch = (b.kind >= 0) & b.al; due += tch & (b.kind == b.d); wr += tch & (b.kind != b.d); FL.append(b.felt * b.al.float())

        RC.roll(net, R, act=act, beat=beat); LG, NEAR, FAR = K["LG"], K["NEAR"], K["FAR"]      # the one life loop (rewiring 12-11)
        G = torch.zeros(n, device=DEV)
        for t in range(L - 1, 1, -1): G = FL[t] + RC.FADE * G
        print(core[5:-3], "untold, made to ask at beat 2" if force else "untold, its own acts", "| asked", round(float(R.asked.float().mean()), 2), "| due per life", round(float(due.mean()), 2), "wrong", round(float(wr.mean()), 2), "share", round(float(due.sum() / (due.sum() + wr.sum())), 2), "| alive", round(float(R.alive.float().mean()), 2), "| faded sum of felt that followed beat 2:", round(float(G.mean()), 2), flush=True)
        if not force: print("   at beat 2 it foretells (stay/fwd/left/right/do): felt next", [round(float(v), 2) for v in NEAR.mean(0)], "| beyond", [round(float(v), 2) for v in FAR.mean(0)], "| its sum", [round(float(v), 2) for v in LG.mean(0)], flush=True)
