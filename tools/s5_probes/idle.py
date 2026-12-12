import sys, torch, importlib.util
core = sys.argv[1]; sys.argv = [sys.argv[0], core, "", "0"]
import tools.s5_room_core as RC
spec = importlib.util.spec_from_file_location("hl", str(__import__("pathlib").Path(__file__).with_name("hold_live.py"))); hl = importlib.util.module_from_spec(spec); spec.loader.exec_module(hl)
# Are the units that hardly move in ANY job really free? Hold each of them at its own mean value in every beat and read the being again
# (control: the same number of units drawn at random from the others, held at their means).
DEV = RC.DEV; net = hl.being(); HS = []
for mode in ("carry", "turns", "ask"):
    X, A, Lv = hl.record(1024, 29201, vary=True, mode=mode); h = torch.zeros(X.shape[1], 128, device=DEV); H = []
    with torch.no_grad():
        for t in range(X.shape[0]): h = net.cell(X[t], h); H.append(h)
    HS.append(torch.stack(H)[Lv])
Hall = torch.cat(HS); mean = Hall.mean(0); vmax = torch.stack([h.var(0) for h in HS]).max(0).values
idle = (vmax < 1e-2).nonzero()[:, 0]; g = torch.Generator().manual_seed(1); rest = (vmax >= 1e-2).nonzero()[:, 0]; rnd = rest[torch.randperm(len(rest), generator=g)[:len(idle)]]
print(core[5:-3], "units that hardly move in every job (variance < .01 in all three):", len(idle), "of 128 | of them at an end (|mean| > .95):", int((mean[idle].abs() > .95).sum()), flush=True)
cell = net.cell; orig = cell.forward
def show(tag):
    r = RC.read(net, 1024); print(tag, "| Carry due", r["carry"]["due_per_life"], "alive", r["carry"]["alive"], "| Turns due", r["turns"]["due_per_life"], "alive", r["turns"]["alive"], flush=True)
show("as it is")
for tag, idx in (("the idle units held at their means", idle), ("as many other units, drawn at random, held at their means", rnd)):
    def f(x, h, idx=idx):
        o = orig(x, h); o = o.clone(); o[:, idx] = mean[idx]; return o
    cell.forward = f; show(tag)
cell.forward = orig
