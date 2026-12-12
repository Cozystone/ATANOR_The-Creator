import sys, torch, tools.s5_room_core as RC, tools.s5_conditions as SC
# S6 price: for a being put into the S6 body (no felt, unnamed channels), how do its lives end at each start level -
# is there any difference between lives for it to learn from? (reads only; told Carry lives, home)
DEV = RC.DEV; n = 2048; KIND = __import__("os").environ.get("KIND", "carry")
for core in sys.argv[2:]:
    net = RC.being(core); net.s6.fill_(float(sys.argv[1])); RC.set_cond(SC.CONDS["home"])
    for lev in (0, 1, 2, 3, 5):
        g = torch.Generator(device=DEV).manual_seed(29131); R = RC.make(KIND, n, g); RC.place_free(R, g); RC.near(R, g, lev)
        due = torch.zeros(n, device=DEV); end = torch.full((n,), float(RC.L), device=DEV)

        def beat(b):
            global due, end
            due += ((b.kind >= 0) & b.al & (b.kind == b.d)).float(); end = torch.where(b.died, torch.full_like(end, float(b.t)), end)

        RC.roll(net, R, beat=beat)
        print(f"{core[5:-3]} s6={sys.argv[1]} | start level {lev} | due touches a life {float(due.mean()):.2f} | lives with at least one {float((due > 0).float().mean()):.2f} | alive at end {float(R.alive.float().mean()):.2f} | beat of its end: mean {float(end.mean()):.0f}, spread (sd) {float(end.std()):.1f}", flush=True)
