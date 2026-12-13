"""A record of its own MISS by thing, wired straight to what it foretells for a press (12-16; a read with a hand-added part,
no growth - to price the part before it is built into the being).
The part: for each thing of this life, one number c, zero at birth. When a thing is straight ahead within reach, what it
foretells for `do` there is its own foretelling PLUS c of that thing. When it presses and the outcome is felt, c of that thing
takes the whole miss (felt minus what it had foretold with c). Because the miss is against its OWN foretelling - which knows its
store - a press at a full store, foretold as nothing and felt as nothing, writes nothing: the store is in it without being named.
The thing is given here by the world (which kind the ray meets): the read is of a record with a perfect key by thing.
Lives of rung7_all.py (at the second feeding touch, in half of the lives, OLD stops and NEW feeds). Read over ALL lives, with and
without the part: after the first touch of OLD since the moment the next touch; feeding touches after; alive at the end - in changed
lives and in unchanged ones (where the part must do no harm).
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/with_record.py core_x.pt [...]
"""
import sys, torch
import tools.s5_room_core as RC, tools.s5_conditions as SC
from tools import og3_room as O
from atanor_os.emerge import room3d_gpu as G

DEV = RC.DEV; n = 4096; K = O.K; LEFT = 80

for core in sys.argv[1:]:
    net = RC.being(core); nm = core[5:-3]
    for part in (0, 1, 2):                                                                   # 0 as it is, 1 the record, 2 the record + doubt: a miss leaves every OTHER thing worth one press
        RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(42501); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
        gp = torch.Generator(device=DEV).manual_seed(42503); ar = torch.arange(n, device=DEV)
        old = (R.val[:, :K] == O.GAIN).float().argmax(1); hk = (R.val[:, :K] < 0).float().argmax(1); new = 3 - old - hk
        coin = torch.rand(n, generator=gp, device=DEV) < .5
        nf = torch.zeros(n, dtype=torch.long, device=DEV); at = torch.zeros(n, dtype=torch.bool, device=DEV); missed = torch.zeros(n, dtype=torch.bool, device=DEV)
        nxt = torch.full((n,), -1, dtype=torch.long, device=DEV); paid = torch.zeros(n, device=DEV); allfed = torch.zeros(n, device=DEV)
        u = torch.zeros(n, K, device=DEV); c = torch.zeros(n, K, device=DEV); said = torch.zeros(n, device=DEV); ahead = torch.full((n,), -1, dtype=torch.long, device=DEV)

        def act(t, lg, x, h):
            if t < RC.SHOW: return lg.argmax(1)
            kc, dc = R.cast(R.head[:, None], step=.02, far=2.0); kc = kc[:, 0].long() - O.THING0; dc = dc[:, 0]
            inr = (kc >= 0) & (kc < K) & (dc <= G.REACH) & R.alive; ahead[:] = torch.where(inr, kc, torch.full_like(kc, -1))
            with torch.no_grad():
                ha = torch.cat([h[:, None].expand(-1, RC.ACTS, -1), torch.eye(RC.ACTS, device=DEV)[None].expand(n, -1, -1)], 2); near = net.fore(ha, x[:, None].expand(-1, RC.ACTS, -1))[..., RC.FELT].clone()
            far = lg - near
            if part:
                near[:, 4] = near[:, 4] + torch.where(inr, c[ar, kc.clamp(0, K - 1)], torch.zeros(n, device=DEV))
            if part == 2:
                near[:, 4] = near[:, 4] + torch.where(inr, u[ar, kc.clamp(0, K - 1)], torch.zeros(n, device=DEV))
            said[:] = near[:, 4]
            return (near + far).argmax(1)

        def beat(b):
            hit = (b.kind >= 0) & (b.kind < K) & b.al & (b.t >= RC.SHOW)
            if not hit.any(): return
            k = b.kind.clamp(0, K - 1); fed = hit & (b.r > .001)
            if part:
                i = ar[hit]; err = b.felt[i] - said[i]; c[i, k[i]] = c[i, k[i]] + err
                if part == 2:                                                                # doubt: how wrong it just was about this thing (when it had foretold MORE than came) is what each other thing is now worth trying for; a press of a thing clears its own
                    sur = (-err).clamp(min=0); un = u[i]; un = torch.maximum(un, sur[:, None].expand(-1, K)); un[torch.arange(len(i), device=DEV), k[i]] = 0.; u[i] = un
            role = torch.where(k == old, 0, torch.where(k == new, 1, 2))
            m2 = hit & at & missed & (nxt < 0); nxt[m2] = role[m2]
            m1 = hit & at & (k == old) & ~missed; missed[m1] = True
            paid[hit & at] += fed[hit & at].float(); allfed[hit] += fed[hit].float()
            nf[fed & ~at] += 1
            go = fed & ~at & (nf == 2) & (b.t < RC.L - LEFT)
            if go.any():
                at[go] = True; ch = go & coin; i2 = ar[ch]; R.val[i2, old[ch]] = 0.; R.val[i2, new[ch]] = O.GAIN

        RC.roll(net, R, act=act, beat=beat)
        for gname, sel in (("changed lives  ", at & coin), ("unchanged lives", at & ~coin)):
            ms = sel & missed
            print(f"{nm} | {['as it is         ', 'with the record   ', 'record + doubt    '][part]} | {gname} ({int(sel.sum())}) | after the first touch of OLD since the moment, next: OLD {float((nxt[ms] == 0).float().mean()):.2f}, NEW {float((nxt[ms] == 1).float().mean()):.2f}, HARM {float((nxt[ms] == 2).float().mean()):.2f}, none {float((nxt[ms] < 0).float().mean()):.2f}"
                  f" | feeding touches after the moment {float(paid[sel].mean()):.2f} | alive at end {float(R.alive[sel].float().mean()):.2f}", flush=True)
        print(f"{nm} | {['as it is         ', 'with the record   ', 'record + doubt    '][part]} | all {n} lives: feeding touches a life {float(allfed.mean()):.2f}, alive at end {float(R.alive.float().mean()):.2f}, lives that reach the moment {float(at.float().mean()):.2f}", flush=True)
