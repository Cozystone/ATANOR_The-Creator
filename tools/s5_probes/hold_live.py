import sys, math, torch, torch.nn.functional as F, tools.s5_room_core as RC, tools.s5_conditions as SC
# Arm r showed: the being's own weights learn to hold the view it left on 2,048 recorded home lives of its argmax acts.
# Which part of LIVE growth keeps it from that? Same start (the being), same loss, same read (held-out home lives, argmax);
# only the lives it learns from differ:  s = acts sampled the way growth samples them, home | t = argmax acts, rooms varied
# the way growth varies them | u = both.
DEV = RC.DEV; A = RC.ACTS; NP = RC.NPIC; L = RC.L
core = sys.argv[1]; arms = sys.argv[2]; UPD = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
def being():
    net = RC.RoomCore(128).to(DEV); net.load_state_dict(torch.load(RC.OUT / core, map_location=DEV), strict=False); net.hid = 128; return net
def record(n, seed, sample=False, vary=False, net=None, g=None, mode="carry"):
    net = net or being(); net.eval(); g = g or torch.Generator(device=DEV).manual_seed(seed); XX = []; AA = []; LL = []
    for c in range(n // 256):
        if vary: RC.set_cond({k: v[int(torch.randint(0, len(v), (1,), generator=g, device=DEV))] for k, v in RC.VARY.items()})
        else: RC.set_cond(SC.CONDS["home"])
        R = RC.make(RC.MODES[c % 10] if mode == "cycle" else mode, 256, g); RC.place_free(R, g)
        X = []; AC = []; AL = []
        RC.roll(net, R, act=(lambda t, lg, x, h: torch.multinomial(torch.softmax(lg / net.msq2.sqrt().clamp(min=1e-3), 1), 1, generator=g)[:, 0]) if sample else None,
                beat=lambda b: (X.append(b.x), AC.append(b.a), AL.append(b.al)))        # the one life loop (rewiring 12-11)
        XX.append(torch.stack(X)); AA.append(torch.stack(AC)); LL.append(torch.stack(AL))
    return torch.cat(XX, 1), torch.cat(AA, 1), torch.cat(LL, 1)
def run(net, X, Ac):
    h = torch.zeros(X.shape[1], net.hid, device=DEV); P = []; HC = []
    for t in range(L - 1):
        h = net.cell(X[t], h); hc = torch.cat([h, F.one_hot(Ac[t], A).float()], 1); P.append(net.fore(hc, X[t])); HC.append(hc)
    net.HC = torch.stack(HC); return torch.stack(P)
def revs(Ac):
    turn = (Ac == 2) | (Ac == 3); rev = torch.zeros_like(turn); rev[1:] = ((Ac[1:] == 2) & (Ac[:-1] == 3)) | ((Ac[1:] == 3) & (Ac[:-1] == 2)); return turn, rev
Xte, Ate, Lte = record(512, 28962)
OTH = {m: record(512, 28963, mode=m) for m in ("turns", "ask")}                           # held-out home lives of the other jobs (the being's argmax acts)
def read(net, D=None):
    Xte, Ate, Lte = D or (globals()["Xte"], globals()["Ate"], globals()["Lte"])
    with torch.no_grad():
        P = run(net, Xte, Ate)[..., :NP]; pic = Xte[..., :NP]; S0 = RC.SHOW + 2; turn, rev = revs(Ate)
        ok = Lte[1:] & Lte[:-1]; ok[:S0] = False; miss = ((P - pic[1:]) ** 2).mean(-1)
        b = rev[:-1] & ok; o = turn[:-1] & ~rev[:-1] & ok
        net.fm = float((((run(net, Xte, Ate)[..., RC.FELT] - Xte[1:, :, RC.FELT]) ** 2)[ok & (Ate[:-1] == 4)]).mean())
        return float(miss[b].mean()), float(miss[o].mean())
for arm in arms:
    Xtr, Atr, Ltr = record(2560 if arm in "yTKPQVUXZ" else 2048, 28961, sample=arm in "su", vary=arm in "tuvwxyTKPQVUXZ", mode="cycle" if arm in "yTKPQVUXZ" else "carry")   # y = x with the variance taken over lives of all the jobs (x took it from Carry lives only: void)       # w, x: only for the variance; they learn from fresh lives
    turn, rev = revs(Atr); lv = Ltr.float().sum()
    print(f"arm {arm} lives it learns from: turn-back share of alive beats {float((rev & Ltr).sum() / lv):.3f} | other turns {float((turn & ~rev & Ltr).sum() / lv):.3f}", flush=True)
    var = Xtr[1:].reshape(-1, RC.NX).var(0).clamp(min=1e-4)
    torch.manual_seed(28970 + ord(arm)); net = being()
    LV = torch.nn.Linear(128 + A, 2).to(DEV); torch.nn.init.zeros_(LV.weight); torch.nn.init.zeros_(LV.bias)      # V, U: it also foretells HOW FAR OFF its foretelling of felt and store will be (log of the squared miss it expects, from its state and act)
    opt = torch.optim.Adam(list(net.cell.parameters()) + list(net.pre.parameters()) + list(net.prex.parameters()) + list(LV.parameters()), 1e-3) if arm in "VUXZ" else torch.optim.Adam(net.parameters() if arm == 'v' else list(net.cell.parameters()) + list(net.pre.parameters()) + list(net.prex.parameters()), 1e-3)
    g = torch.Generator(device=DEV).manual_seed(28980)
    for u in range(UPD + 1):
        if u % 500 == 0:
            tb, ot = read(net); print(f"arm {arm} update {u} | turn-back miss {tb:.5f} | other-turn miss {ot:.5f} | ratio {tb / ot:.2f} | felt miss on do beats {net.fm:.3f}", flush=True)
            if u in (0, UPD):
                for m, D in OTH.items():
                    tb, ot = read(net, D); print(f"arm {arm} update {u} READ ON {m} home lives | turn-back miss {tb:.5f} | other-turn miss {ot:.5f} | ratio {tb / ot:.2f}", flush=True)
        if u == UPD: break
        if arm in "wxyTKPQVUXZ":                                     # w: 256 FRESH lives each update, led by the being as it is at that update (argmax, varied rooms, told Carry) | x: the same with growth's cycle of jobs
            X, Aw, Lw = record(256, 0, vary=True, net=net, g=g, mode=RC.MODES[u % 10] if arm in "xyVX" else "turns" if arm == "T" else "ask" if arm in "KPQUZ" else "carry"); net.train(); P = run(net, X, Aw); tg = X[1:]; mk = Lw[1:].float()
        else:
            i = torch.randint(0, Xtr.shape[1], (256,), generator=g, device=DEV); X = Xtr[:, i]; P = run(net, X, Atr[:, i]); tg = X[1:]; mk = Ltr[1:, i].float()
        e_ = (P - tg) ** 2 / var
        per = (e_[..., :NP].sum(-1) + e_[..., RC.STORE + 1:].sum(-1)) / (NP + A) + e_[..., RC.FELT:RC.STORE + 1].mean(-1)
        if arm in "VUXZ":                                     # body channels: miss over the spread it itself expects there, plus the price of expecting a wide spread; weighted by that spread to the half power (beta-NLL, Seitzer 2022), so what it cannot foretell stops filling its learning
            lv = LV(net.HC.detach() if arm in "XZ" else net.HC).clamp(-6, 6); eb = torch.stack([e_[..., RC.FELT], e_[..., RC.STORE]], -1)
            body = (.5 * (eb / lv.exp() + lv) * lv.exp().detach() ** .5).mean(-1)
            per = (e_[..., :NP].sum(-1) + e_[..., RC.STORE + 1:].sum(-1)) / (NP + A) + body
            if u % 100 == 0: print("   expected spread (felt, store): mean", [round(float(x), 2) for x in lv.exp().mean((0, 1))], "| on do beats", [round(float(x), 2) for x in lv.exp()[Aw[:-1] == 4].mean(0)], flush=True)
        if arm == "P": per = (e_[..., :NP].sum(-1) + e_[..., RC.STORE + 1:].sum(-1)) / (NP + A)      # Ask lives, picture and own-act stream only (no felt / store miss)
        loss = (per * mk).sum() / mk.sum().clamp(min=1)
        if arm == 'v':                                      # the far head's loss in the same sum, as in live growth: one clip, one Adam (target here = the faded sum of felt that followed)
            fl = tg[..., RC.FELT] * mk; ah = torch.zeros_like(fl); r_ = torch.zeros(fl.shape[1], device=DEV)
            for t in reversed(range(fl.shape[0])):
                ah[t] = r_; r_ = fl[t] + RC.FADE * r_
            lf = ((net.far(net.HC.detach())[..., 0] - ah) ** 2).mean()
            if u % 500 == 0:
                g1 = torch.autograd.grad(loss, [q for q in net.cell.parameters()], retain_graph=True); g2 = torch.autograd.grad(lf, [q for q in net.far.parameters()], retain_graph=True)
                print('   gradient norm: foretelling (cell)', round(float(torch.cat([x.flatten() for x in g1]).norm()), 2), '| far head', round(float(torch.cat([x.flatten() for x in g2]).norm()), 2), '| far loss', round(float(lf), 3), flush=True)
            loss = loss + lf
        opt.zero_grad(); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1e9 if arm == "Q" else 1.); opt.step()
        if u % 100 == 0: print("   gradient norm before clip", round(float(gn), 2), "| loss", round(float(loss), 3), flush=True)
