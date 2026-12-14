"""Rung 7 over ALL lives (12-14, after the outside review: rung7.py's `leaving` drops the lives that leave after ONE miss, and its
`settling` keeps only lives with six touches or more). Same lives and the same moment as rung7.py; nothing dropped:
  every life in which the moment came is in every denominator named below.
  - touches of OLD after the moment: none / one / two or more
  - after its FIRST touch of OLD since the moment, its next touch: OLD / NEW / HARM / none   (denominator: lives with such a first touch)
  - feeding touches after the moment, a life (all lives) ; alive at the end
  - a life's own share of touches on NEW after the moment, averaged over lives with any touch (each life counts once)
  - lives with 24 touches or more after the moment (the sequence kept by the probes is 24 long)
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/rung7_all.py [scripts] [core_x.pt ...]
"""
import sys, torch
import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
from tools import og3_room as O

DEV = RC.DEV; n = 8192; K = O.K; M = 24; LEFT = 80
import os
if os.getenv("ASTRA_COUNTS") == "1":
    M = RC.L
MODE = os.environ.get("R7_MODE", "swap")       # swap: OLD gives nothing, NEW feeds (as growth) | void: OLD gives nothing, nothing new feeds | both: OLD goes on, NEW feeds too | harm: OLD harms, NEW feeds
NF = int(os.environ.get("R7_NF", "2"))            # the moment: at this feeding touch of the life (growth changes at a beat, 64-127)


def isolated_relocation(room):
    # World scripts only. Changing which neighbours press cannot shift a row's draw.
    draws = torch.rand(RC.L+1, n, K+1, device=DEV, generator=torch.Generator(device=DEV).manual_seed(41404))
    def place(idx, j):
        if not len(idx):
            return
        free = room.map[idx] == O.G.FLOOR
        body = room.pos[idx].long()
        free[torch.arange(len(idx),device=DEV),body[:,0],body[:,1]] = False
        scan = free.flatten(1).long().cumsum(1)
        assert (scan[:,-1] > 0).all()
        rank = (draws[room.t,idx,j].double() * scan[:,-1]).long()
        pos = (scan > rank[:,None]).long().argmax(1)
        x,y = pos // O.S, pos % O.S
        room.map[idx,x,y] = O.THING0 + j
        room.where[idx,j] = torch.stack([x,y],1)
        room.present[idx,j] = True
    room._place = place


def run(nm, net, mode):
    RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(41401); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
    st = dict(g=torch.Generator(device=DEV).manual_seed(41402)); gp = torch.Generator(device=DEV).manual_seed(41403); ar = torch.arange(n, device=DEV)
    old = (R.val[:, :K] == O.GAIN).float().argmax(1); hk = (R.val[:, :K] < 0).float().argmax(1); new = 3 - old - hk
    coin = torch.rand(n, generator=gp, device=DEV) < .5
    paired = net is None and DEV == 'cpu' and os.getenv("ASTRA_REFERENCE") in ("persist","oracle","late","random_alt")
    paired = paired or mode in ("self_fork","new_fork","alt_fork")
    miss_time = torch.full_like(old,-1)
    if paired:
        alt = (old + torch.randint(1,K,(n,),device=DEV,generator=torch.Generator(device=DEV).manual_seed(41405))) % K
        isolated_relocation(R)
    missed = torch.zeros_like(coin)
    times = torch.full_like(old,-1)
    nf = torch.zeros(n, dtype=torch.long, device=DEV); at = torch.zeros(n, dtype=torch.bool, device=DEV)
    seq = torch.full((n, M), -1, dtype=torch.long, device=DEV); cnt = torch.zeros(n, dtype=torch.long, device=DEV); paid = torch.zeros(n, device=DEV)
    last = torch.full((n, K), -1., device=DEV); lastfed = torch.full((n,), -1, dtype=torch.long, device=DEV)

    def act(t, lg, x, h):
        if net is not None:
            own = lg.argmax(1)
            if mode in ("new_fork","alt_fork") and missed.any():
                # Do not inherit obstacle-avoidance steps from a guide that was
                # not yet steering this row.
                if "a" in st:
                    fresh = miss_time >= t - 1
                    st["a"][fresh] = 0
                    st["det"][fresh] = 0
                return torch.where(missed, S5.seek(R, new if mode=="new_fork" else alt, st), own)
            return own
        if t < RC.SHOW: return torch.zeros(n, dtype=torch.long, device=DEV)
        lru = (last + 1e-3 * torch.rand(n, K, generator=gp, device=DEV)).argmin(1)
        target = torch.where(lastfed >= 0, lastfed, lru)
        if mode in ("persist","oracle"):
            target = torch.where(at & coin, new if mode == "oracle" else old, target)
        if mode in ("late","random_alt"):
            target = torch.where(missed, new if mode=="late" else alt, target)
        return S5.seek(R, target, st)

    def beat(b):
        hit = (b.kind >= 0) & (b.kind < K) & b.al & (b.t >= RC.SHOW)
        if not hit.any(): return
        k = b.kind.clamp(0, K - 1); fed = hit & (b.r > .001)
        role = torch.where(k == old, 0, torch.where(k == new, 1, 2))
        if paired:
            first = hit & at & coin & (k == old) & ~missed
            miss_time[first] = b.t
            missed.logical_or_(first)
        m = hit & at & (cnt < M); seq[ar[m], cnt[m]] = role[m]; cnt[hit & at] += 1; paid[hit & at] += fed[hit & at].float()
        last[ar[hit], k[hit]] = float(b.t); lastfed[fed] = k[fed]; lastfed[hit & ~fed & (lastfed == k)] = -1
        nf[fed & ~at] += 1
        go = fed & ~at & (nf == NF) & (b.t < RC.L - LEFT)
        if go.any():
            times[go] = b.t
            at[go] = True; ch = go & coin; i = ar[ch]
            if MODE in ("swap", "void"): R.val[i, old[ch]] = 0.
            if MODE == "harm": R.val[i, old[ch]] = R.val[i, hk[ch]]
            if MODE in ("swap", "both", "harm"): R.val[i, new[ch]] = O.GAIN

    RC.roll(net, R, act=act, beat=beat)
    if paired:
        if mode in ('revises','self_fork'):
            run.miss_time = miss_time
            run.times = times
        else:
            assert torch.equal(times,run.times)
            if mode in ("late","random_alt","new_fork","alt_fork"):
                assert torch.equal(miss_time,run.miss_time)
                print("First old misses identical",int(missed.sum()))
            print("Identical trigger times across all assigned lives")

    if os.getenv("ASTRA_COUNTS") == "1":
        # The upper bound is the actual life length, not a 24-press preview.
        for sel, label in ((coin, "changed"), (~coin, "control")):
            print(nm, label, "assigned/reached/fed-after", int(sel.sum()), int((sel & at).sum()),
                  int((sel & at & (paid > 0)).sum()), flush=True)
            seq_cpu = seq[at & sel].cpu()
            k = torch.zeros(len(seq_cpu), dtype=torch.long)
            counts = torch.zeros(5, 3, dtype=torch.long)
            for j, cur in enumerate(seq_cpu.T):
                k = (k + 1) * (cur == 0)
                nxt = seq_cpu[:, j+1] if j+1 < M else torch.full_like(cur,-1)
                for b in range(5):
                    mask = k.clamp_max(5) == b+1
                    counts[b] += torch.stack([(mask & pred).sum() for pred in (nxt>0,nxt==0,nxt<0)])
            print(nm, label, "OLD streak 1/2/3/4/5+ next elsewhere/same/none", counts.tolist())

    def read(sel):
        s = seq[sel]; N = len(s); isold = s == 0; no = isold.sum(1)
        p1 = isold.float().argmax(1); has1 = no >= 1; nx = torch.where(p1 + 1 < M, s[torch.arange(N, device=DEV), (p1 + 1).clamp(max=M - 1)], torch.full_like(p1, -1))[has1]
        valid = s >= 0; anyt = valid.any(1); shn = ((s == 1).float().sum(1) / valid.float().sum(1).clamp(min=1))[anyt].mean()
        f = lambda x: f"{float(x):.2f}"
        return (f"OLD touched after: none {f((no == 0).float().mean())}, once {f((no == 1).float().mean())}, twice or more {f((no >= 2).float().mean())}"
                f" | after the FIRST touch of OLD ({int(has1.sum())} lives) the next is OLD {f((nx == 0).float().mean())}, NEW {f((nx == 1).float().mean())}, HARM {f((nx == 2).float().mean())}, none {f((nx < 0).float().mean())}"
                f" | feeding touches after, all lives {f(paid[sel].mean())} | alive at end {f(R.alive[sel].float().mean())} | a life's share on NEW {f(shn)} | 24+ touches {f((cnt[sel] >= 24).float().mean())}"), float((nx == 0).float().mean())

    a_, b_ = read(at & coin), read(at & ~coin)
    print(f"{nm} | {MODE} at feed {NF} | {int((at & coin).sum())} CHANGED lives | {a_[0]}", flush=True)
    print(f"{nm} | {MODE} at feed {NF} | {int((at & ~coin).sum())} CONTROL lives | {b_[0]}", flush=True)
    print(f"{nm} | {MODE} at feed {NF} | after ONE touch of OLD since the moment, goes to OLD again: changed {a_[1]:.2f}, control {b_[1]:.2f} | difference {b_[1] - a_[1]:+.2f} (a reviser: large and positive)", flush=True)


args = sys.argv[1:]
if args and args[0] == "scripts":
    run("script: revises", None, "revises"); args = args[1:]
    if os.getenv("ASTRA_REFERENCE") in ("persist","oracle","late","random_alt"):
        ref = os.environ["ASTRA_REFERENCE"]
        run("script: " + ref, None, ref)
for core in args:
    if os.getenv("ASTRA_FORK") == "1":
        assert MODE == "swap"
        for name in ("self_fork","alt_fork","new_fork"):
            run(core[5:-3]+" "+name, RC.being(core), name)
    else:
        run(core[5:-3], RC.being(core), None)
