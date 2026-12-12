import sys, torch, importlib.util, tools.s5_room_core as RC, tools.s5_conditions as SC
# Follow-up to hist_read.py (reads only; a separate small read is trained, the being is frozen):
# the felt after a press IS linearly readable from the foretelling part's inner layer z. Is it LEARNT at the being's own pace?
# A linear read is started from the being's own felt row and trained as the being trains (Adam 1e-3, one step per batch of lives),
# on the true felt of a press at every screen beat (OWN=0) or only on beats where a press was really made (OWN=1). Inputs: z alone / z with a plain mark "I have pressed before in this life".
sys.argv, av = [sys.argv[0]], sys.argv[1:]
spec = importlib.util.spec_from_file_location("hr", str(__import__("pathlib").Path(__file__).with_name("hist_read.py"))); hr = importlib.util.module_from_spec(spec); spec.loader.exec_module(hr)
DEV = RC.DEV; OWN = __import__('os').environ.get('OWN', '0') == '1'                         # 1 = it learns only from the beats on which a press was really made (as in its growth); 0 = from the true felt of a press on every screen beat
for core in av:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"]); te = hr.lives(net, 29142, False)
    yte = te[3].flatten(); f = te[4].flatten(); told = te[5].flatten()
    for nm, flag in (("z alone", False), ("z + a mark that it has pressed before", True)):
        w = torch.nn.Linear(128 + int(flag), 1).to(DEV)
        with torch.no_grad():
            w.weight.zero_(); w.weight[0, :128] = net.pre[2].weight[RC.FELT]; w.bias.copy_(net.pre[2].bias[RC.FELT])
        opt = torch.optim.Adam(w.parameters(), 1e-3); mk = lambda d: torch.cat([d[0].flatten(0, 1)] + ([(~d[4]).flatten()[:, None].float()] if flag else []), 1)
        out = []
        for u in range(1501):
            if u in (0, 50, 150, 500, 1500):
                with torch.no_grad():
                    p = w(mk(te))[:, 0]; m = lambda k: float((p - yte)[k].abs().mean()); out.append(f"{u}: {m(f & told):.2f} / {m(~f):.2f} / {m(f & ~told):.2f}")
            tr = hr.lives(net, 30000 + u, False) if u % 25 == 0 else tr                    # fresh lives every 25 steps
            X = mk(tr); y = tr[3].flatten(); k = tr[6].flatten() if OWN else torch.ones_like(y, dtype=torch.bool); loss = ((w(X)[:, 0] - y) ** 2)[k].sum() / len(y); opt.zero_grad(); loss.backward(); opt.step()
        print(f"{core[5:-3]} | {'pressed beats only' if OWN else 'every screen beat'}, presses made for it on {hr.FORCE} of beats | {nm} | miss told first / later press / untold first after N steps -> " + " | ".join(out), flush=True)
