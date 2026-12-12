import sys, math, torch, torch.nn.functional as F, tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
from tools import og3_room as O
# Pricing the far conditions on saved beings (reads only, argmax, home):
# (1) revision on counter-evidence: Carry lives in which what it was told stops being true as the room begins (RC.untell).
# (2) selective information: TurnsAsk lives, told / untold - does it ask when untold and not when told, and what does asking buy.
DEV = RC.DEV; A = RC.ACTS; L = RC.L; n = 2048
def roll(net, R, g, wrong=None, told=None):
    if wrong is not None: R.wrong = wrong
    if told is not None: R.told = told
    v = R.val[:, :O.K]; toldk = (v == O.GAIN).float().argmax(1) if not hasattr(R, "due") else None
    T = []; D = []
    RC.roll(net, R, beat=lambda b: (T.append(torch.where(b.al, b.kind, torch.full_like(b.kind, -1))), D.append(b.d)))   # the one life loop (rewiring 12-11)
    return torch.stack(T), torch.stack(D), toldk, R
for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"])
    g = torch.Generator(device=DEV).manual_seed(29101); R = RC.make("carry", n, g); RC.place_free(R, g); wrong = torch.arange(n, device=DEV) % 2 == 1
    T, D, toldk, R = roll(net, R, g, wrong=wrong)
    for nm, m in (("told true", ~wrong), ("told WRONG", wrong)):
        t_ = T[:, m]; d_ = D[-1][m]; tk = toldk[m]; tch = t_ >= 0
        feed = (tch & (t_ == d_[None])).float().sum(0); told_t = (tch & (t_ == tk[None])).float().sum(0); other = tch.float().sum(0) - feed - (told_t if nm == "told WRONG" else 0)
        line = f"{core[5:-3]} carry {nm} | touches of what feeds per life {float(feed.mean()):.2f} | of the told kind {float(told_t.mean()):.2f} | of the harming kind {float(other.mean()):.2f} | alive at end {float(R.alive[m].float().mean()):.2f}"
        if nm == "told WRONG":                              # after the first empty touch of the told kind: what is the next touch
            nxt = {"told kind again": 0, "what feeds": 0, "harming kind": 0, "none": 0}; k = 0; gaps = []
            for i in range(t_.shape[1]):
                s = t_[:, i]; idx = (s >= 0).nonzero()[:, 0]; seq = s[idx]; e = (seq == tk[i]).nonzero()
                if len(e) == 0: continue
                j = int(e[0]); k += 1
                if j + 1 >= len(seq): nxt["none"] += 1
                else:
                    q = int(seq[j + 1]); nxt["told kind again" if q == int(tk[i]) else "what feeds" if q == int(d_[i]) else "harming kind"] += 1
            line += f" | lives that touched the told (now empty) kind {k / t_.shape[1]:.2f}; next touch after the first empty one: " + ", ".join(f"{a_} {b_ / max(k, 1):.2f}" for a_, b_ in nxt.items())
        print(line, flush=True)
    for nm, toldv in (("untold", False), ("told", True)):
        g = torch.Generator(device=DEV).manual_seed(29102); R = RC.make("ask", n, g); RC.place_free(R, g)
        T, D, _, R = roll(net, R, g, told=torch.full((n,), toldv, dtype=torch.bool, device=DEV)); tch = T >= 0; due = (tch & (T == D)).float().sum(0); wr = (tch & (T != D)).float().sum(0); ask = R.asked
        s = f"{core[5:-3]} ask {nm} | share that ask {float(ask.float().mean()):.2f} | due per life {float(due.mean()):.2f} wrong {float(wr.mean()):.2f} share {float(due.sum() / (due.sum() + wr.sum()).clamp(min=1)):.2f}"
        for q, m in (("asked", ask), ("did not ask", ~ask)):
            if m.any(): s += f" | {q}: due {float(due[m].mean()):.2f} share {float(due[m].sum() / (due[m].sum() + wr[m].sum()).clamp(min=1)):.2f}"
        print(s, flush=True)
