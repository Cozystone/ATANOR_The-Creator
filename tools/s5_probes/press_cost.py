import sys, torch, tools.s5_room_core as RC, tools.s5_conditions as SC
# What a press on the screen really costs in felt units, and what the being foretells for it, at the beat of its FIRST press and
# of a second one - told and untold Ask lives. The press is made for it at a fixed beat; all other screen beats it stays.
DEV = RC.DEV; A = RC.ACTS; n = 2048
for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"])
    for told in (False, True):
        for b0 in (0, 4, 10):
            g = torch.Generator(device=DEV).manual_seed(29102); R = RC.make("ask", n, g); RC.place_free(R, g); R.told = torch.full((n,), told, dtype=torch.bool, device=DEV)
            got = {}

            def act(t, lg, x, h, b0=b0):
                if t >= RC.SHOW: return lg.argmax(1)
                if t in (b0, b0 + 2):
                    with torch.no_grad():
                        ha = torch.cat([h[:, None].expand(-1, A, -1), RC.EYE5.to(h.device)[None].expand(n, -1, -1)], 2)
                        nr = net.fore(ha, None if x is None else x[:, None].expand(-1, A, -1))[..., RC.FELT]
                    got[t] = [float(nr[:, 4].mean()), float(nr[:, 0].mean()), float(lg[:, 4].mean() - lg[:, 0].mean())]
                    return torch.full((n,), 4, device=DEV)
                return torch.zeros(n, dtype=torch.long, device=DEV)

            def beat(b, b0=b0):
                if b.t in (b0, b0 + 2): got[b.t].append(float(b.felt.mean()))
                if b.t in (b0 - 1, b0 + 1): got[("stay", b.t)] = float(b.felt.mean())

            RC.roll(net, R, act=act, beat=beat, beats=RC.SHOW)
            f = lambda t: f"really {got[t][3]:+.2f}, foretold for `do` {got[t][0]:+.2f} (for staying {got[t][1]:+.2f}; its whole sum `do` minus stay {got[t][2]:+.2f})"
            print(f"{core[5:-3]} {'told' if told else 'untold'} | first press at beat {b0}: {f(b0)} | a stay beat after it really {got[('stay', b0 + 1)]:+.2f} | second press at beat {b0 + 2}: {f(b0 + 2)}", flush=True)
