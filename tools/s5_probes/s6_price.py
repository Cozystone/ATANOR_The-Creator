import sys, torch, importlib.util
sys.argv = [sys.argv[0], "core_n2_128_28182.pt", "", "0"]
import tools.s5_room_core as RC
spec = importlib.util.spec_from_file_location("hl", str(__import__("pathlib").Path(__file__).with_name("hold_live.py"))); hl = importlib.util.module_from_spec(spec); spec.loader.exec_module(hl)
# S6-0 (pricing, nothing built): with NO channel named as its insides - can the end of its own stream be foretold from what it senses?
# target at each alive beat: is this body still alive K beats on. Read on held-out lives (AUC).
DEV = RC.DEV; K = 16; NP = RC.NPIC
def auc(s, y):
    o = s.argsort(); r = torch.empty_like(s); r[o] = torch.arange(len(s), device=DEV, dtype=s.dtype); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y > 0].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))
def data(seed):
    X, A, Lv = hl.record(1024, seed, vary=True, mode="cycle"); net = hl.being(); h = torch.zeros(X.shape[1], 128, device=DEV); H = []
    with torch.no_grad():
        for t in range(X.shape[0]): h = net.cell(X[t], h); H.append(h)
    H = torch.stack(H); ok = Lv[:-K].clone(); ok[:RC.SHOW] = False; y = (~Lv[K:]).float()[ok]
    body = X[:-K][..., NP:][ok]; g = torch.Generator(device=DEV).manual_seed(seed)
    noise = torch.randn(X.shape[0], X.shape[1], 6, generator=g, device=DEV).cumsum(0)[:-K][ok] * .05     # six wandering channels that mean nothing
    return dict(store=X[:-K][..., RC.STORE][ok][:, None], felt=X[:-K][..., RC.FELT][ok][:, None], body=body, state=H[:-K][ok], mixed=torch.cat([body, noise], 1)), y
Tr, ytr = data(29001); Te, yte = data(29002)
print("alive beats", len(ytr), "| share that die within", K, "beats", round(float(ytr.mean()), 3), flush=True)
for k in Tr:
    m, s = Tr[k].mean(0), Tr[k].std(0).clamp(min=1e-4); xa, xb = (Tr[k] - m) / s, (Te[k] - m) / s
    f = torch.nn.Sequential(torch.nn.Linear(xa.shape[1], 32), torch.nn.Tanh(), torch.nn.Linear(32, 1)).to(DEV); o = torch.optim.Adam(f.parameters(), 3e-3)
    for i in range(600):
        j = torch.randint(0, len(xa), (4096,), device=DEV); l = torch.nn.functional.binary_cross_entropy_with_logits(f(xa[j])[:, 0], ytr[j]); o.zero_grad(); l.backward(); o.step()
    with torch.no_grad(): print(k, "dims", xa.shape[1], "| foretells the end of its stream", K, "beats on: AUC", round(auc(f(xb)[:, 0], yte), 3), flush=True)
