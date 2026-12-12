import sys, torch, torch.nn.functional as F, tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
# Told and untold Ask lives: at its first screen beats, what does it foretell for `do` against its best other act - and what really
# follows (faded sum of felt, own acts) when the ask is allowed / blocked on the screen?
DEV = RC.DEV; A = RC.ACTS; L = RC.L; n = 2048
for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"])
    for told in (False, True):
        for block in (False, True):
            g = torch.Generator(device=DEV).manual_seed(29102); R = RC.make("ask", n, g); RC.place_free(R, g); R.told = torch.full((n,), told, dtype=torch.bool, device=DEV)
            due = torch.zeros(n, device=DEV); FL = []; LG = []

            def act(t, lg, x, h, block=block):
                a = lg.argmax(1)
                if t < 8: LG.append(lg.clone())
                return torch.where(a == 4, torch.zeros_like(a), a) if block and t < RC.SHOW else a

            def beat(b):
                global due
                due += ((b.kind >= 0) & b.al & (b.kind == b.d)).float(); FL.append(b.felt * b.al.float())

            RC.roll(net, R, act=act, beat=beat)                 # the one life loop (rewiring 12-11)
            G = torch.zeros(n, device=DEV)
            for t in range(L - 1, -1, -1): G = FL[t] + RC.FADE * G
            s = f"{core[5:-3]} {'told' if told else 'untold'} {'ask blocked' if block else 'as it acts'} | asked {float(R.asked.float().mean()):.2f} | due {float(due.mean()):.2f} | alive {float(R.alive.float().mean()):.2f} | faded sum of felt over the life {float(G.mean()):.2f}"
            if not block:
                LGs = torch.stack(LG); adv = LGs[..., 4] - LGs[..., :4].max(-1).values; s += " | `do` minus best other act, beats 0-7: " + " ".join(f"{float(v):+.2f}" for v in adv.mean(1))
            print(s, flush=True)
