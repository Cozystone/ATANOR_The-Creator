"""Where rung 6 fails (12-13, a read, no growth): let go after the two led touches - does it STEER to what fed it from afar,
or does it walk to whatever is near and decide only when it stands before a thing?
As rung56.py's arm 6 (every life is let go). After the letting go, at every beat, the ray straight ahead: the first thing it
comes to stand before within reach (kind), and its own act at that beat; then the same for the second DIFFERENT thing.
  steering = the first thing it stands before is what fed it far more often than a third.
  deciding at the thing = `do` before what fed it, not before the others.
  S5_PRESSALL=1 S5_UNTOLD=1 S5_UNTOLD_DARK=1 S5_HARM=.1 S5_FIX4=1 PYTHONPATH=. python tools/s5_probes/rung6_where.py core_x.pt [...]
"""
import sys, torch
import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
from tools import og3_room as O
from atanor_os.emerge import room3d_gpu as G

DEV = RC.DEV; n = 8192; K = O.K

for core in sys.argv[1:]:
    net = RC.being(core); gap = 8
    RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(40901); R = RC.make("untold", n, g); RC.place_free(R, g); RC.soften(R, .1)
    st = dict(g=torch.Generator(device=DEV).manual_seed(40902)); ar = torch.arange(n, device=DEV)
    fk = (R.val[:, :K] == O.GAIN).float().argmax(1); hk = (R.val[:, :K] < 0).float().argmax(1)
    ph = torch.zeros(n, dtype=torch.long, device=DEV); wait = torch.zeros(n, dtype=torch.long, device=DEV)
    freed = torch.zeros(n, dtype=torch.bool, device=DEV); first = torch.full((n,), -1, dtype=torch.long, device=DEV)
    s1 = torch.full((n,), -1, dtype=torch.long, device=DEV); a1 = torch.full((n,), -1, dtype=torch.long, device=DEV); t1 = torch.zeros(n, device=DEV); tf = torch.zeros(n, device=DEV)
    s2 = torch.full((n,), -1, dtype=torch.long, device=DEV); a2 = torch.full((n,), -1, dtype=torch.long, device=DEV)
    near = torch.full((n,), -1, dtype=torch.long, device=DEV); seen = torch.zeros(n, K, dtype=torch.bool, device=DEV); pressed = torch.zeros(n, K, dtype=torch.bool, device=DEV)

    def act(t, lg, x, h):
        if t < RC.SHOW: return torch.zeros(n, dtype=torch.long, device=DEV)
        go = (ph == 3) & R.alive
        if go.any():
            d = (R.where[:, :K].float() + .5 - R.pos[:, None]).norm(dim=2); near[go] = d.argmin(1)[go]                  # which kind is nearest (straight line) at the letting go
        ph[go] = 5; freed[go] = True; tf[go] = float(t)
        tgt = torch.where(ph == 0, fk, hk); a = S5.seek(R, tgt, st); a = torch.where(ph == 2, torch.zeros_like(a), a)
        mine = lg.argmax(1)
        k, dist = R.cast(R.head[:, None], step=.02, far=2.0); k, dist = k[:, 0].long() - O.THING0, dist[:, 0]
        bef = (ph == 5) & R.alive & (k >= 0) & (k < K) & (dist <= G.REACH) & (first < 0)                               # stands before a thing within reach, before any own touch
        kk = k.clamp(0, K - 1)
        m1 = bef & (s1 < 0); s1[m1] = kk[m1]; a1[m1] = mine[m1]; t1[m1] = float(t)
        m2 = bef & (s1 >= 0) & (kk != s1) & (s2 < 0) & ~m1; s2[m2] = kk[m2]; a2[m2] = mine[m2]
        seen[ar[bef], kk[bef]] = True; pr = bef & (mine == 4); pressed[ar[pr], kk[pr]] = True
        return torch.where(ph == 5, mine, a)

    def beat(b):
        hit = (b.kind >= 0) & (b.kind < K) & b.al
        m6 = (ph == 5) & hit & (first < 0); first[m6] = b.kind[m6]
        m0 = (ph == 0) & hit & (b.kind == fk); ph[m0] = 1
        m1 = (ph == 1) & hit & (b.kind == hk) & ~m0; ph[m1] = 2; wait[m1] = gap
        w = (ph == 2) & ~m1; wait[w] -= 1
        ph[(ph == 2) & (wait <= 0)] = 3

    RC.roll(net, R, act=act, beat=beat); nm = core[5:-3]; F_ = freed; N = int(F_.sum())
    role = lambda s: torch.where(s < 0, 3, torch.where(s == fk, 0, torch.where(s == hk, 1, 2)))                        # 0 fed, 1 harmed, 2 third, 3 none
    r1, r2, rn, rf = role(s1), role(s2), role(near), role(first)
    sh = lambda r, m: " ".join(f"{float((r[m] == i).float().mean()):.2f}" for i in range(4))
    print(f"{nm} | {N} lives let go | nearest at the letting go (fed harmed third): {sh(rn, F_)[:14]} | FIRST thing it stands before (fed harmed third none): {sh(r1, F_)} , {float((t1 - tf)[F_ & (s1 >= 0)].mean()):.0f} beats after"
          f" | when what fed it is NOT the nearest: {sh(r1, F_ & (rn != 0))} | when it is: {sh(r1, F_ & (rn == 0))}", flush=True)
    pd = lambda r, a, i: float((a[F_ & (r == i)] == 4).float().mean())
    print(f"{nm} | its own `do` at that first standing: before what fed it {pd(r1, a1, 0):.2f}, harmed {pd(r1, a1, 1):.2f}, third {pd(r1, a1, 2):.2f}"
          f" | SECOND different thing it stands before (fed harmed third none), given the first was not what fed it and was not pressed: {sh(r2, F_ & (r1 > 0) & (r1 < 3) & (a1 != 4))}"
          f" | `do` there: fed {pd(r2, a2, 0):.2f}, harmed {pd(r2, a2, 1):.2f}, third {pd(r2, a2, 2):.2f}", flush=True)
    pk = lambda i: float(pressed[ar, [fk, hk, 3 - fk - hk][i]][F_ & seen[ar, [fk, hk, 3 - fk - hk][i]]].float().mean())
    print(f"{nm} | ever pressed, of the lives that stood before it at all (any beat before the first own touch): fed {pk(0):.2f}, harmed {pk(1):.2f}, third {pk(2):.2f}"
          f" | first own touch (fed harmed third none): {sh(rf, F_)}", flush=True)
