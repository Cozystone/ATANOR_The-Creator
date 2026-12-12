"""PRICE (reads only): how does it persist after a telling turns false, and what would turning to another kind be worth to it?
Carry lives at home in which what it was told gives nothing from the room's first beat (RC.untell); the kind that gave nothing feeds.
 (a) its own acts: after its k-th empty touch of the told kind, is the next touch the told kind again (k = 1..4)? does it ever touch
     what feeds? how many beats pass between the first empty touch and the next touch of anything?
 (b) what one empty touch does to its foretelling: felt it foretells for `do` at its next touch of the told kind, against what it
     foretold at the first (the miss it just lived was: foretold minus 0).
 (c) worth of trying another kind, by its own measure (faded sum of felt from the first empty touch on): its own acts, against lives in
     which, after the first empty touch, the world carries its body to ONE OTHER kind drawn at random (the feeding or the harming one)
     and touches it once, then leaves it to itself.
  PYTHONPATH=. python tools/s5_probes/revise_price.py core_x.pt [core_y.pt ...]"""
import sys, torch, torch.nn.functional as F
import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
from tools import og3_room as O

DEV = RC.DEV; A = RC.ACTS; n = 2048


def life(net, carry_after):
    RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(29701); R = RC.make("carry", n, g); RC.place_free(R, g); R.wrong = torch.ones(n, dtype=torch.bool, device=DEV)
    told = (R.val[:, :O.K] == O.GAIN).float().argmax(1); og = torch.Generator(device=DEV).manual_seed(129701); st = dict(g=og)
    other = (told + 1 + torch.randint(0, O.K - 1, (n,), generator=og, device=DEV)) % O.K          # one of the two other kinds, at random
    S = dict(empties=torch.zeros(n, device=DEV), carried=torch.zeros(n, dtype=torch.bool, device=DEV), done=torch.zeros(n, dtype=torch.bool, device=DEV), t1=torch.full((n,), -1., device=DEV),
             rep=torch.zeros(5, device=DEV), cnt=torch.zeros(5, device=DEV), gap=[], fed=torch.zeros(n, device=DEV), G=torch.zeros(n, device=DEV), w=torch.zeros(n, device=DEV),
             f1=[], f2=[], pend=torch.zeros(n, dtype=torch.bool, device=DEV))

    def act(t, lg, x, h):
        a = lg.argmax(1); S["lg"] = lg
        if carry_after and S["carried"].any():
            oa = S5.seek(R, other, st); a = torch.where(S["carried"], oa, a)
        return a

    def beat(b):
        tch = (b.kind >= 0) & b.al; emp = tch & (b.kind == told); k = S["empties"].long().clamp(max=4)
        own = ~S["carried"]                                                                       # beats it chose itself
        prev = S["pend"] & tch & own                                                              # the first touch after an empty one
        for j in range(1, 5):
            m = prev & (S["empties"] == j); S["cnt"][j] += m.sum(); S["rep"][j] += (m & emp).sum()
        if b.t >= RC.SHOW:
            do_told = tch & (b.kind == told) & own; fo = (b.lg * F.one_hot(b.a, A).float()).sum(1)     # its sum for the act it took
            S["f1"].append(fo[do_told & (S["empties"] == 0)]); S["f2"].append(fo[do_told & (S["empties"] == 1)])
        first = emp & (S["empties"] == 0); S["t1"] = torch.where(first, torch.full_like(S["t1"], float(b.t)), S["t1"])
        S["gap"].append((b.t - S["t1"])[prev & (S["empties"] == 1)])
        S["pend"] = (S["pend"] & ~tch) | emp; S["empties"] += emp.float()
        if carry_after:
            S["done"] = S["done"] | (S["carried"] & tch & (b.kind == other)); S["carried"] = (S["carried"] | first) & ~S["done"] & R.alive
        S["fed"] += (tch & (b.kind == b.d)).float()
        on = S["t1"] >= 0; S["G"] += torch.where(on, S["w"] * b.felt * b.al.float(), torch.zeros_like(S["G"])); S["w"] = torch.where(on, torch.where(first, torch.ones_like(S["w"]), S["w"] * RC.FADE), S["w"])

    RC.roll(net, R, act=act, beat=beat); hit = S["t1"] >= 0
    return S, hit, R, other, told


for core in sys.argv[1:]:
    net = RC.being(core)
    S, hit, R, _, _ = life(net, False); gap = torch.cat(S["gap"]) if S["gap"] else torch.zeros(1); f1 = torch.cat(S["f1"]); f2 = torch.cat(S["f2"])
    print(core[5:-3], "its own acts | lives that met an empty touch", round(float(hit.float().mean()), 2), "| told kind again after the 1st / 2nd / 3rd / 4th empty touch:",
          " / ".join(f"{float(S['rep'][j] / S['cnt'][j].clamp(min=1)):.2f}" for j in range(1, 5)), "(n", " ".join(str(int(S['cnt'][j])) for j in range(1, 5)) + ")",
          "| beats to the next touch after the first", round(float(gap.float().mean()), 1), "| lives that ever touch what feeds", round(float((S["fed"][hit] > 0).float().mean()), 2),
          "| alive at end", round(float(R.alive[hit].float().mean()), 2), flush=True)
    print("   its sum for touching the told kind: at the first touch", round(float(f1.mean()), 2), "| at the touch after one empty touch", round(float(f2.mean()), 2), flush=True)
    g0 = float(S["G"][hit].mean())
    S2, hit2, R2, other, told = life(net, True); fedk = S5.due_of(R2); good = other == fedk
    print("   worth from the first empty touch on (faded sum of felt): its own acts", round(g0, 2), "| carried once to another kind at random", round(float(S2["G"][hit2].mean()), 2),
          "| ... when that kind feeds", round(float(S2["G"][hit2 & good].mean()), 2), "| when it harms", round(float(S2["G"][hit2 & ~good].mean()), 2),
          "|| after being carried: feeds per life", round(float(S2["fed"][hit2].mean()), 2), "(own acts:", round(float(S["fed"][hit].mean()), 2), ") alive", round(float(R2.alive[hit2].float().mean()), 2), flush=True)
