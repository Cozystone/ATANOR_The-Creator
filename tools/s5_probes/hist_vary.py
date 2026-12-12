import sys, torch, importlib.util, tools.s5_room_core as RC, tools.s5_conditions as SC
# hist_read.py again, but over lives in VARIED conditions as growth has them (room size, view, turn, and how fast the store drains):
# is the felt after a press still readable from z alone, or does it now need a trace of its own acts?
sys.argv, av = [sys.argv[0]], sys.argv[1:]
spec = importlib.util.spec_from_file_location("hr", str(__import__("pathlib").Path(__file__).with_name("hist_read.py"))); hr = importlib.util.module_from_spec(spec); spec.loader.exec_module(hr)
DEV = RC.DEV; g0 = torch.Generator().manual_seed(5)


def many(net, seed):
    out = []
    for i in range(6):
        c = {k: v[int(torch.randint(0, len(v), (1,), generator=g0))] for k, v in RC.VARY.items()}; RC.set_cond(c); out.append(hr.lives(net, seed + i, False))
    return [torch.cat([o[j] for o in out], 1) for j in range(7)]


for core in av:
    net = RC.being(core); tr = many(net, 29200); te = many(net, 29300); n = te[3].shape[1]
    for lam in (1e-6, 1e-2):
        hr.LAM = lam
        for nm, cols in (("z alone", (0,)), ("z + count of its acts so far", (0, 2)), ("z + has it pressed before (ceiling)", (0, 4))):
            mk = lambda d: torch.cat([d[i].flatten(0, 1) if d[i].dim() == 3 else d[i].flatten()[:, None].float() for i in cols], 1)
            hr.SD = mk(tr).std(0).clamp(min=1e-6); w = hr.fit(mk(tr), tr[3].flatten()); p = (torch.cat([mk(te) / hr.SD, torch.ones(n * RC.SHOW, 1, device=DEV)], 1).double() @ w)[:, 0]; y = te[3].flatten().double(); f = te[4].flatten(); told = te[5].flatten()
            m = lambda k: float((p - y)[k].abs().mean())
            print(f"{core[5:-3]} varied conditions, ridge {lam} | {nm} | miss: told first {m(f & told):.3f} | later press {m(~f):.3f} | untold first {m(f & ~told):.3f}", flush=True)
