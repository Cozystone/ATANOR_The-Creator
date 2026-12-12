import sys, torch, tools.s5_room_core as RC, tools.s5_conditions as SC
# S5-AD5 beings (fo = 2): is the correction read from the foretold outcome alive in its judging, or did it stay near zero?
# Told and untold Ask lives, first 16 beats: per act, the name part far([h, act]) and the outcome part far2([h, foretold outcome]).
DEV = RC.DEV; A = RC.ACTS; n = 2048
for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"]); assert net.fo >= 2, "not a summed judge"
    for told in (False, True):
        g = torch.Generator(device=DEV).manual_seed(29102); R = RC.make("ask", n, g); RC.place_free(R, g); R.told = torch.full((n,), told, dtype=torch.bool, device=DEV)
        NM = []; OC = []; NR = []; PF = []; PN = []

        def act(t, lg, x, h):
            if t < RC.SHOW:
                with torch.no_grad():
                    ha = torch.cat([h[:, None].expand(-1, A, -1), RC.EYE5.to(h.device)[None].expand(n, -1, -1)], 2)
                    xe = None if x is None else x[:, None].expand(-1, A, -1)
                    pf = net.fore(ha, xe); p = pf[..., :RC.STORE + 1]; NR.append(pf[..., RC.FELT])
                    NM.append(net.far(ha)[..., 0]); OC.append(net.far2(torch.cat([ha[..., :net.hid], p], -1))[..., 0])
            return lg.argmax(1)

        def beat(b):
            if b.t < RC.SHOW:
                m = (b.a == 4) & b.al; PF.append(float(b.felt[m].sum())); PN.append(float(m.sum()))

        RC.roll(net, R, act=act, beat=beat)
        NR = torch.stack(NR)
        NM = torch.stack(NM); OC = torch.stack(OC)                                         # beats x lives x acts
        sp = lambda v: float((v.max(-1).values - v.min(-1).values).mean())                  # spread over acts, mean over beats and lives
        adv = lambda v: " ".join(f"{float(q):+.2f}" for q in (v[..., 4] - v[..., :4].max(-1).values).mean(1)[:8])
        flip = float(((NM + OC).argmax(-1) != NM.argmax(-1)).float().mean())
        print(f"{core[5:-3]} {'told' if told else 'untold'} | spread over acts: name part {sp(NM):.3f}, outcome part {sp(OC):.3f} | outcome part mean abs {float(OC.abs().mean()):.3f} | far-part choice changed by the outcome part in {flip:.2f} of beats", flush=True)
        print(f"   `do` minus best other, beats 0-7: name part {adv(NM)} | outcome part {adv(OC)}", flush=True)
        print(f"   near part (foretold next felt): `do` minus best other, beats 0-7: {adv(NR)} | foretold felt of `do` itself, mean over screen beats {float(NR[..., 4].mean()):+.2f}, of its best other {float(NR[..., :4].max(-1).values.mean()):+.2f} | felt that really followed its presses on the screen {sum(PF) / max(sum(PN), 1):+.2f} ({int(sum(PN))} presses)", flush=True)
