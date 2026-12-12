import sys, torch, tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s8_untold as S8
# A being in the life where nothing is told and no one answers (reads only, argmax, home, harm .1, 2,048 lives):
# does it learn within the life from what its touches gave? The curve: share of its n-th touch that feeds (chance = 1/3),
# what it does after a feeding touch and after a touch that gave nothing or harmed, and whether it lives.
DEV = RC.DEV; n = 2048
for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(29801); R = S8.Untold(n, g); RC.place_free(R, g); RC.soften(R, .1)
    idx = torch.zeros(n, dtype=torch.long, device=DEV); cur = torch.zeros(6, 2, device=DEV); lastk = torch.full((n,), -1, device=DEV); lastfed = torch.zeros(n, dtype=torch.bool, device=DEV); A_ = torch.zeros(2, 3, device=DEV); tot = torch.zeros(3, device=DEV); pressed = torch.zeros(n, dtype=torch.bool, device=DEV)

    def beat(b):
        global idx, lastk, lastfed, pressed
        if b.t < RC.SHOW: pressed |= (b.a == 4) & b.al
        hit = (b.kind >= 0) & b.al; fed = hit & (b.r > .001); harmed = hit & (b.r < -.012); i = idx.clamp(max=5)
        for j in range(6):
            m = hit & (i == j); cur[j, 0] += fed[m].float().sum(); cur[j, 1] += m.float().sum()
        had = hit & (lastk >= 0); same = had & (b.kind == lastk)
        for q, m in ((0, had & lastfed), (1, had & ~lastfed)):
            A_[q, 0] += (same & m).float().sum(); A_[q, 1] += (fed & m).float().sum(); A_[q, 2] += m.float().sum()
        tot[0] += fed.float().sum(); tot[1] += harmed.float().sum(); tot[2] += (hit & ~fed & ~harmed).float().sum()
        lastk = torch.where(hit, b.kind, lastk); lastfed = torch.where(hit, fed, lastfed); idx = idx + hit.long()

    RC.roll(net, R, beat=beat)
    print(f"{core[5:-3]} | untold life | alive at end {float(R.alive.float().mean()):.2f} | touches a life: feeds {float(tot[0]) / n:.2f}, harms {float(tot[1]) / n:.2f}, nothing {float(tot[2]) / n:.2f} | lives with no touch {float((idx == 0).float().mean()):.2f} | pressed on the screen {float(pressed.float().mean()):.2f}", flush=True)
    print(f"   share of its n-th touch that feeds, n = 1..5, 6+: " + " ".join(f"{float(cur[j, 0] / cur[j, 1].clamp(min=1)):.2f}" for j in range(6)) + f" | after a feeding touch: same kind again {float(A_[0, 0] / A_[0, 2].clamp(min=1)):.2f} | after a touch that did not feed: same kind again {float(A_[1, 0] / A_[1, 2].clamp(min=1)):.2f}, next one feeds {float(A_[1, 1] / A_[1, 2].clamp(min=1)):.2f}", flush=True)
