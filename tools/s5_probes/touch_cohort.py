import os, sys, torch, tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s8_untold as S8
from tools import og3_room as O
# Astra's read D (12-12 night): is the rise of "the n-th touch feeds" learning within the life, or who survives to touch five times?
# The same lives (same seed) with the fast share on and off; the curve over ALL touches and over the lives that reach five touches.
DEV = RC.DEV; n = 8192; K = O.K
for core in sys.argv[1:]:
    for fast in ("0", "1"):
        os.environ["S5_FAST"] = fast; net = RC.being(core)
        if fast == "0": net.fs.fill_(0.)
        RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(30501); R = S8.Untold(n, g); RC.place_free(R, g); RC.soften(R, .1)
        cnt = torch.zeros(n, dtype=torch.long, device=DEV); fed = torch.zeros(n, 5, device=DEV); feeds = torch.zeros(n, device=DEV)

        def beat(b):
            hit = (b.kind >= 0) & (b.kind < K) & b.al; f = hit & (b.r > .001); i = hit & (cnt < 5); idx = i.nonzero()[:, 0]
            fed[idx, cnt[idx]] = f[idx].float(); cnt.add_(hit.long()); feeds.add_(f.float())

        RC.roll(net, R, beat=beat); m5 = cnt >= 5; al = "all touches: " + " ".join(f"{float(fed[cnt > j, j].mean()):.2f}" for j in range(5))
        co = "lives with five touches or more (" + f"{float(m5.float().mean()):.2f} of lives): " + " ".join(f"{float(fed[m5, j].mean()):.2f}" for j in range(5))
        print(f"{core[5:-3]} fast share {'on ' if fast == '1' else 'off'} | {al} | {co} | feeding touches a life, over ALL lives {float(feeds.mean()):.2f} | alive at end {float(R.alive.float().mean()):.2f}", flush=True)
