import sys, torch, tools.s5_room_core as RC, tools.s5_conditions as SC
from tools import og3_room as O, og_ask as AK, j3_dev3 as J
# Ceiling read (no part for the being): if what it foretells as the NEXT felt of `do` on the screen were the truth
# (a first press costs, a later one does not - or every press, in the S5_ASKEACH world), would its own sum ask where untold and not where told?
# mode "as it is": its own sum. mode "true cost": the near part of `do` replaced by the real next felt of a press.
DEV = RC.DEV; A = RC.ACTS; n = 2048
for core in sys.argv[1:]:
    net = RC.being(core); RC.set_cond(SC.CONDS["home"])
    for mode in ("as it is", "true cost"):
        out = []
        for told in (False, True):
            g = torch.Generator(device=DEV).manual_seed(29102); R = RC.make("ask", n, g); RC.place_free(R, g); R.told = torch.full((n,), told, dtype=torch.bool, device=DEV)
            due = torch.zeros(n, device=DEV)

            def act(t, lg, x, h):
                if t >= RC.SHOW or mode == "as it is": return lg.argmax(1)
                with torch.no_grad():
                    ha = torch.cat([h[:, None].expand(-1, A, -1), RC.EYE5.to(h.device)[None].expand(n, -1, -1)], 2)
                    nr = net.fore(ha, None if x is None else x[:, None].expand(-1, A, -1))[..., RC.FELT]
                    after = (R.store - O.DRAIN).clamp(0, 1); pressed = (after - AK.COST * (1. if J.EACH else (~R.asked).float())).clamp(0, 1)   # the world's own arithmetic for a screen beat
                    true_do = (O.whole(pressed) - O.whole(R.store)) * 10
                    lg = lg.clone(); lg[:, 4] = lg[:, 4] - nr[:, 4] + true_do
                return lg.argmax(1)

            def beat(b):
                global due
                due += ((b.kind >= 0) & b.al & (b.kind == b.d)).float()

            RC.roll(net, R, act=act, beat=beat)
            out.append(f"{'told' if told else 'untold'}: asked {float(R.asked.float().mean()):.2f}, due {float(due.mean()):.2f}, alive {float(R.alive.float().mean()):.2f}")
        print(f"{core[5:-3]} | {mode} | " + " | ".join(out), flush=True)
