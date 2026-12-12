import sys, torch, importlib.util
core = sys.argv[1]; sys.argv = [sys.argv[0], core, "", "0"]
import tools.s5_room_core as RC
spec = importlib.util.spec_from_file_location("hl", str(__import__("pathlib").Path(__file__).with_name("hold_live.py"))); hl = importlib.util.module_from_spec(spec); spec.loader.exec_module(hl)
# Do the jobs pull the state's weights in opposing directions? Gradient of the being's own foretelling loss on the cell's weights, per job
# (its own argmax lives, varied rooms, 1,024 lives a job, two halves each for a same-job reference); cosine between jobs. Parts: picture+act stream / body stream.
DEV = RC.DEV; A = RC.ACTS; NP = RC.NPIC; net = hl.being(); G = {}
Xall = torch.cat([hl.record(512, 29300 + i, vary=True, mode=m)[0][1:].reshape(-1, RC.NX) for i, m in enumerate(("carry", "turns", "ask"))]); var = Xall.var(0).clamp(min=1e-4)
for mode in ("carry", "turns", "ask"):
    X, Ac, Lv = hl.record(1024, 29310, vary=True, mode=mode)
    for half in (0, 1):
        sl = slice(half * 512, half * 512 + 512); P = hl.run(net, X[:, sl], Ac[:, sl]); tg = X[1:, sl]; mk = Lv[1:, sl].float(); e_ = (P - tg) ** 2 / var
        pic = (e_[..., :NP].sum(-1) + e_[..., RC.STORE + 1:].sum(-1)) / (NP + A); body = e_[..., RC.FELT:RC.STORE + 1].mean(-1)
        for nm, per in (("picture", pic), ("body", body), ("all", pic + body)):
            g = torch.autograd.grad((per * mk).sum() / mk.sum(), list(net.cell.parameters()), retain_graph=True); G[(mode, half, nm)] = torch.cat([x.flatten() for x in g])
cos = lambda a, b: round(float(torch.nn.functional.cosine_similarity(a, b, 0)), 2)
for nm in ("all", "picture", "body"):
    print(core[5:-3], nm, "| same job, two halves:", {m: cos(G[(m, 0, nm)], G[(m, 1, nm)]) for m in ("carry", "turns", "ask")},
          "| between jobs:", {f"{a}-{b}": cos(G[(a, 0, nm)], G[(b, 0, nm)]) for a, b in (("carry", "turns"), ("carry", "ask"), ("turns", "ask"))},
          "| size:", {m: round(float(G[(m, 0, nm)].norm()), 2) for m in ("carry", "turns", "ask")}, flush=True)
for m in ("carry", "turns", "ask"): print("  ", m, "picture vs body pull:", cos(G[(m, 0, "picture")], G[(m, 0, "body")]), flush=True)
