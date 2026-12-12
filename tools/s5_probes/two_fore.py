import sys, torch, tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s7_two_needs as S7, tools.s5_ceilings as S5
# In two-need lives with its body moved by the script that goes for what feeds the emptier store (so both kinds are touched often):
# what does it foretell as the felt of `do` at a touch, beside what followed - by kind and by how empty that kind's store was?
# And does the second store's number reach its state at all (size of the weights from it)?
DEV = RC.DEV; n = 2048
for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(29721); R = S7.Two(n, g); RC.place_free(R, g); st = dict(g=torch.Generator(device=DEV).manual_seed(29722))
    pend = [None, None, None]; acc = {}

    def act(t, lg, x, h):
        if t < RC.SHOW: return torch.zeros(n, dtype=torch.long, device=DEV)
        with torch.no_grad(): pend[0] = net.fore(torch.cat([h, RC.EYE5.to(DEV)[4][None].expand(n, -1)], 1), x)[:, RC.FELT]
        pend[1] = R.store.clone(); pend[2] = R.store2.clone(); return S5.seek(R, R.due(), st)

    def beat(b):
        if b.t < RC.SHOW: return
        for nm, k, s in (("first-store kind", R.two[:, 0], pend[1]), ("second-store kind", R.two[:, 1], pend[2])):
            hit = (b.kind == k) & b.al
            for band, m in (("its store under .5", s < .5), ("its store .5 or more", s >= .5)):
                q = hit & m; a = acc.setdefault((nm, band), [0., 0., 0.]); a[0] += float(pend[0][q].sum()); a[1] += float(b.felt[q].sum()); a[2] += float(q.sum())

    RC.roll(net, R, act=act, beat=beat); w = net.cell.weight_ih
    print(f"{core[5:-3]} | weights into its state from the second store's number: rms {float(w[:, RC.S2].pow(2).mean().sqrt()):.4f} (from the first store's: {float(w[:, RC.STORE].pow(2).mean().sqrt()):.4f}); what it foretells as that number's next value is off by {float(net.m1[RC.S2]):.2f} mean / var {float(net.var()[RC.S2]):.3f}", flush=True)
    for (nm, band), a in acc.items():
        print(f"   touch of the {nm}, {band}: it foretells {a[0] / max(a[2], 1):+.2f}, really {a[1] / max(a[2], 1):+.2f} ({int(a[2])} touches)", flush=True)
