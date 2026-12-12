import sys, torch, tools.s5_room_core as RC, tools.s5_conditions as SC
from tools import og3_room as O, og_ask as AK
# Astra's diagnostic (12-12), reads only, the being frozen: on the screen beats of told and untold Ask lives, can the felt that
# follows a press be read linearly from the foretelling part's inner layer z (for the act `do`) -
#   as it is / with the beat's number beside it (control) / with the count of each act it has taken in this life beside it (5 numbers)?
# The lives: its own choices, with a press made for it on a screen beat now and then (so first and later presses both occur at every beat).
# A second set of lives has the store given back after each press (Astra's control: is "I have pressed" held, or read off the store?).
DEV = RC.DEV; A = RC.ACTS; n = 2048; FORCE = float(__import__('os').environ.get('FORCE', '.12'))   # share of screen beats on which a press is made for it (0 = its own choices only)


def lives(net, seed, restore):
    g = torch.Generator(device=DEV).manual_seed(seed); R = RC.make("ask", n, g); RC.place_free(R, g); R.told = torch.arange(n, device=DEV) % 2 == 0
    Z, T, HC, Y, FIRST, PR = [], [], [], [], [], []; cnt = torch.zeros(n, A, device=DEV)

    def act(t, lg, x, h):
        a = lg.argmax(1)
        if t < RC.SHOW:
            with torch.no_grad():
                hd = torch.cat([h, RC.EYE5.to(DEV)[4][None].expand(n, -1)], 1); z = net.pre[0](hd)
                if net.skp > 0: z = z + net.prex(x)
                after = (R.store - O.DRAIN).clamp(0, 1); pressed = (after - AK.COST * (~R.asked).float()).clamp(0, 1)
                Z.append(torch.tanh(z)); T.append(torch.full((n, 1), t / RC.SHOW, device=DEV)); HC.append(cnt.clone()); Y.append((O.whole(pressed) - O.whole(R.store)) * 10); FIRST.append(~R.asked)
            a = torch.where(torch.rand(n, generator=g, device=DEV) < FORCE, torch.full_like(a, 4), a); PR.append(a == 4)
        return a

    def beat(b):
        nonlocal cnt
        if b.t < RC.SHOW:
            if restore: R.store[(b.a == 4) & b.al] += AK.COST if b.t >= 0 else 0.
            cnt += torch.nn.functional.one_hot(b.a, A).float()

    RC.roll(net, R, act=act, beat=beat, beats=RC.SHOW)
    told = R.told[None].expand(RC.SHOW, -1)
    return torch.stack(Z), torch.stack(T), torch.stack(HC), torch.stack(Y), torch.stack(FIRST), told, torch.stack(PR)


LAM = float(__import__('os').environ.get('RIDGE', '1e-3'))                                      # how strongly the read is held to small weights: a large value = only what stands out in z can be used


def fit(X, y):
    X = X / SD; X = torch.cat([X, torch.ones(len(X), 1, device=DEV)], 1).double(); return torch.linalg.solve(X.T @ X + LAM * len(X) * torch.eye(X.shape[1], device=DEV, dtype=torch.double), X.T @ y.double()[:, None])


SD = None
for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"])
    for restore in (False,):
        tr = lives(net, 29141, restore); te = lives(net, 29142, restore)
        for nm, cols in (("z alone", (0,)), ("z + beat number", (0, 1)), ("z + count of its acts so far", (0, 2)), ("z + has it pressed before (the answer itself, ceiling)", (0, 4))):
            mk = lambda d: torch.cat([d[i].flatten(0, 1) if d[i].dim() == 3 else d[i].flatten()[:, None].float() for i in cols], 1)
            SD = mk(tr).std(0).clamp(min=1e-6); w = fit(mk(tr), tr[3].flatten()); p = (torch.cat([mk(te) / SD, torch.ones(n * RC.SHOW, 1, device=DEV)], 1).double() @ w)[:, 0]; y = te[3].flatten().double(); f = te[4].flatten(); told = te[5].flatten()
            m = lambda k: float((p - y)[k].abs().mean())
            print(f"{core[5:-3]} ridge {LAM} | {'store given back after a press' if restore else 'as the world is'} | {nm} | mean miss of the felt after a press: told first {m(f & told):.3f} | later press {m(~f):.3f} | untold first {m(f & ~told):.3f}  (truth: first about -1.2, later -.08)", flush=True)
