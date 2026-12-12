import sys, torch, tools.s5_room_core as RC, tools.s5_conditions as SC
# Untold Ask lives, all 16 screen beats: its sum for `do` minus its best other act, the share of lives still not asked at each beat,
# and what asking is really worth from that beat (faded sum of felt if a press is made for it at beat b and never before, against never).
DEV = RC.DEV; n = 2048


def run(net, force=None, block=False):
    g = torch.Generator(device=DEV).manual_seed(29102); R = RC.make("ask", n, g); RC.place_free(R, g); R.told = torch.zeros(n, dtype=torch.bool, device=DEV); LG = []; NA = []; FL = []

    def act(t, lg, x, h):
        a = lg.argmax(1)
        if t < RC.SHOW:
            LG.append(lg[:, 4] - lg[:, :4].max(1).values); NA.append(float((~R.asked).float().mean()))
            if force is not None or block: a = torch.where(a == 4, torch.zeros_like(a), a)
            if force == t: a = torch.full_like(a, 4)
        return a

    RC.roll(net, R, act=act, beat=lambda b: FL.append(b.felt * b.al.float())); G = torch.zeros(n, device=DEV)
    for t in range(RC.L - 1, -1, -1): G = FL[t] + RC.FADE * G
    return torch.stack(LG).mean(1), NA, float(G.mean())


for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"]); adv, na, g0 = run(net); never = run(net, block=True)[2]
    print(f"{core[5:-3]} untold | `do` minus best other, beats 0-15: " + " ".join(f"{float(v):+.2f}" for v in adv), flush=True)
    print(f"   share not yet asked at each beat: " + " ".join(f"{v:.2f}" for v in na) + f" | faded felt of the life as it acts {g0:.2f}, never asking {never:.2f}", flush=True)
    print(f"   faded felt of the life if the one press is made at beat b: " + " ".join(f"{b}:{run(net, force=b)[2]:.2f}" for b in (0, 4, 8, 12, 15)), flush=True)
