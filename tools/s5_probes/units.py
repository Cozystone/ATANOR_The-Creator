import sys, torch, importlib.util
core = sys.argv[1]; sys.argv = [sys.argv[0], core, "", "0"]
import tools.s5_room_core as RC
spec = importlib.util.spec_from_file_location("hl", str(__import__("pathlib").Path(__file__).with_name("hold_live.py"))); hl = importlib.util.module_from_spec(spec); spec.loader.exec_module(hl)
# How is the 128-unit state used? Per job (its own argmax lives, varied rooms): units that hardly move, how many directions the state really
# spans (participation ratio of its covariance), and how much the jobs share: correlation of per-unit variance, overlap of the top-32 units.
DEV = RC.DEV; net = hl.being(); V = {}; C = {}
for mode in ("carry", "turns", "ask"):
    X, A, Lv = hl.record(1024, 29201, vary=True, mode=mode); h = torch.zeros(X.shape[1], 128, device=DEV); H = []
    with torch.no_grad():
        for t in range(X.shape[0]): h = net.cell(X[t], h); H.append(h)
    H = torch.stack(H)[RC.SHOW:][Lv[RC.SHOW:]]; v = H.var(0); c = torch.cov(H.T); e = torch.linalg.eigvalsh(c).clamp(min=0); V[mode] = v; C[mode] = c
    print(core[5:-3], mode, "| units with variance < .001:", int((v < 1e-3).sum()), "| < .01:", int((v < 1e-2).sum()), "| saturated (|mean| > .95):", int((H.mean(0).abs() > .95).sum()),
          "| directions really used (participation ratio):", round(float(e.sum() ** 2 / (e ** 2).sum()), 1), "| directions holding 90% of variance:", int((e.flip(0).cumsum(0) / e.sum() < .9).sum()) + 1, flush=True)
ms = list(V)
for i in range(3):
    for j in range(i + 1, 3):
        a, b = V[ms[i]], V[ms[j]]; ta = set(a.topk(32).indices.tolist()); tb = set(b.topk(32).indices.tolist())
        ea = torch.linalg.eigh(C[ms[i]]).eigenvectors[:, -10:]; eb = torch.linalg.eigh(C[ms[j]]).eigenvectors[:, -10:]
        print(ms[i], "vs", ms[j], "| correlation of per-unit variance", round(float(torch.corrcoef(torch.stack([a, b]))[0, 1]), 2), "| shared among top-32 units", len(ta & tb), "of 32 | overlap of top-10 directions (1 = same subspace)", round(float((ea.T @ eb).pow(2).sum() / 10), 2), flush=True)
W = net.cell.weight_hh.detach().abs(); print("recurrent weights: share with |w| < .01:", round(float((W < .01).float().mean()), 2), "| < .05:", round(float((W < .05).float().mean()), 2), flush=True)
