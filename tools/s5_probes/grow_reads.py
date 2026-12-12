import copy, json, torch
# Diagnostic riding on a growth run (S5_PROBE=tools.s5_probes.grow_reads): four side reads of "the felt that follows this act",
# each a linear read of the foretelling part's inner layer, started from the being's own felt row and trained with its optimiser
# (Adam 1e-3, one step per batch of lives, as the being). They read only: nothing of theirs reaches the being.
#   A  all beats of all lives, the being's own moving trunk      (what the being's own row gets)
#   B  only the presses it made on the screen, moving trunk       (the lesson alone)
#   C  all beats of all lives, the trunk as it was at the start   (frozen copy run over the same lives)
#   D  only the presses, frozen trunk                             (what hist_sgd.py showed learns)
# Scored BEFORE each step on that batch's own beats: told first press / later press / untold first press, beside the being's own read.


def make(RC):
    DEV = RC.DEV; st = dict(net0=None, n=0, acc=None, reads=None)

    def z_of(net, H, X):
        z = net.pre[0](H)
        if net.skp > 0: z = z + net.prex(X)
        return torch.tanh(z)

    def probe(net, R, H, X, alv):
        if st["net0"] is None:
            st["net0"] = copy.deepcopy(net).eval(); st["reads"] = {}
            for k in "ABCD":
                w = torch.nn.Linear(128, 1).to(DEV)
                with torch.no_grad(): w.weight[0].copy_(net.pre[2].weight[RC.FELT]); w.bias.copy_(net.pre[2].bias[RC.FELT])
                st["reads"][k] = (w, torch.optim.Adam(w.parameters(), 1e-3))
        n0 = st["net0"]; L, n = X.shape[0], X.shape[1]
        with torch.no_grad():
            acts = H[..., net.hid:]; h0 = torch.zeros(n, net.hid, device=DEV); H0 = []
            for t in range(L):
                h0 = n0.cell(X[t], h0); H0.append(torch.cat([h0, acts[t]], 1))
            zm = z_of(net, H[:-1].detach(), X[:-1]); zf = z_of(n0, torch.stack(H0)[:-1], X[:-1]); y = X[1:, :, RC.FELT]; mk = alv[:-1].float()
            own = net.fore(H[:-1].detach(), X[:-1])[..., RC.FELT]
            ask = hasattr(R, "asked"); press = torch.zeros_like(mk, dtype=torch.bool); first = press.clone()
            if ask:
                press[:RC.SHOW] = (acts[:RC.SHOW, :, 4] > 0) & alv[:RC.SHOW]; first = press & (press.float().cumsum(0) == 1)
        cats = None
        if ask:
            told = R.told[None].expand_as(press); cats = dict(told_first=first & told, later=press & ~first, untold_first=first & ~told)
        row = {}
        for k, (w, opt) in st["reads"].items():
            z = zm if k in "AB" else zf; p = w(z)[..., 0]
            if cats is not None:
                for c, m in cats.items():
                    row[f"{k}_{c}"] = (float((p - y)[m].abs().sum()), float(m.sum()))
            m = press.float() if k in "BD" else mk
            if m.sum() > 0:
                loss = (((p - y) ** 2) * m).sum() / m.sum(); opt.zero_grad(); loss.backward(); opt.step()
        if cats is not None:
            for c, m in cats.items():
                row[f"own_{c}"] = (float((own - y)[m].abs().sum()), float(m.sum()))
            st["acc"] = row if st["acc"] is None else {k: (st["acc"][k][0] + v[0], st["acc"][k][1] + v[1]) for k, v in row.items()}
            st["n"] += 1
            if st["n"] % 30 == 0:                                                               # about every 100 updates of growth
                a = st["acc"]; out = {k: round(v[0] / max(v[1], 1), 3) for k, v in a.items()}
                out["told_first_presses_per_batch"] = round(a["own_told_first"][1] / 30, 1); out["ask_batches"] = st["n"]
                print("PROBE " + json.dumps(out), flush=True); st["acc"] = None

    return probe
