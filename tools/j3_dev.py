"""J3-dev (registered in OUTER_LOOP_THEORY.md before its run): a job given by demonstration, on two tasks, through a break.
Frozen beings, nothing grown. The belief layer is tools/j3_price.py's, its signature and worths fitted on ROOM practice lives only.
Tasks (the job after the demonstration and the 16 screen beats where it may ask):
  room  - the room (the task the layer was priced on)
  panel - the panel's tiles (mod 2 timing: tiles come GAP beats after the screen); the layer never practised here
Cells: clear, ambiguous (the other's bar hidden on two events), conflicting (a second, unwanted event also shown bright: two jobs
shown, one to do - not the being's call), break (the process ends after the demonstration; a new process gets only the layer's
saved state: 3 x 3 colours + 3 numbers), break_erased (the new process gets nothing), lied (bars permuted), as_is, told.
  PYTHONPATH=. python -m tools.j3_dev [--src ...] [--n 512] [--seed 26912]
  (internal) python -m tools.j3_dev --stage job --state FILE ..."""
import json, argparse, subprocess, sys, os, torch
import torch.nn.functional as F
from tools import og3_room as O
from tools import og_panel as PN
from tools import og_ask as A
from tools import j3_price as JP

SAMPLE = None                                                                            # C7: a torch.Generator = act by sampling its own policy; None = argmax
OUT = A.OUT


class DemoMixin:
    def setup_demo(self, g, hide2=False, lie=False, conflict=False):
        n = self.n; ar = torch.arange(n, device=O.DEV)
        self.order = self.col[:, :O.K].sum(2).argsort(1)
        v = self.val[:, :O.K][ar[:, None], self.order]
        if lie:
            v = v[ar[:, None], torch.rand(n, 3, generator=g, device=O.DEV).argsort(1)]
        self.ev_bar = torch.where(v > 0, 1., torch.where(v < 0, 0., PN.BAN0[0].item()))
        if conflict:                                                                         # one more event, not the wanted one, shown bright
            other = (v <= 0).float() * torch.rand(n, 3, generator=g, device=O.DEV); e2 = other.argmax(1)
            self.ev_bar[ar, e2] = 1.
        self.shown = torch.ones(n, 3, dtype=torch.bool, device=O.DEV)
        if hide2:
            self.shown = F.one_hot(torch.randint(0, 3, (n,), generator=g, device=O.DEV), 3).bool()
        self.inner = None; self.inner_on = torch.zeros(n, dtype=torch.bool, device=O.DEV)

    demo_picture = JP.Demo.demo_picture


class RoomJob(DemoMixin, A.Ask):
    def __init__(self, n, g, **kw):
        A.Ask.__init__(self, torch.zeros(n, dtype=torch.long, device=O.DEV), g, told=False); self.setup_demo(g, **kw)

    def picture(self):
        img = A.Ask.picture(self)
        if self.t >= A.SHOW or self.inner is None:
            return img
        own = self.inner_on & ~(self.asked & A.ANSWER); img[own, :, :6] = self.inner[own][:, :, None, None]
        return img


class PanelJob(DemoMixin, PN.Panel):
    def __init__(self, n, g, **kw):
        PN.Panel.__init__(self, torch.zeros(n, dtype=torch.long, device=O.DEV), torch.full((n,), 2, device=O.DEV), g)
        self.told = torch.zeros(n, dtype=torch.bool, device=O.DEV); self.asked = torch.zeros(n, dtype=torch.bool, device=O.DEV)
        self.setup_demo(g, **kw)

    def picture(self):
        if self.t >= PN.SHOW:
            return PN.Panel.picture(self)
        n = self.n; ar = torch.arange(n, device=O.DEV); img = PN.BG.to(O.DEV)[None, None, None].expand(n, O.H_, O.W_, 3).clone()
        img[:, :6] = PN.BAN0.to(O.DEV); fk = (self.val == O.GAIN).float().argmax(1); see = self.told | (self.asked & A.ANSWER)
        img[see, :6] = self.col[ar, fk][see][:, None, None]
        if self.inner is not None:
            own = self.inner_on & ~see; img[own, :6] = self.inner[own][:, None, None]
        img[:, 34:37, O.W_ // 2 - 1:O.W_ // 2 + 1] = 1.0
        return img.permute(0, 3, 1, 2).contiguous()

    def step(self, a):
        if self.t >= PN.SHOW:
            return PN.Panel.step(self, a)
        w0 = O.whole(self.store); ask = (a == 4) & ~self.asked & self.alive; self.asked |= ask
        self.store = (self.store - A.COST * ask.float()).clamp(0, 1)
        r, kind, died = PN.Panel.step(self, torch.zeros_like(a))
        return (O.whole(self.store) - w0) * (self.alive | died).float(), kind, died


def world(task, n, seed, **kw):
    A.ANSWER = True; g = torch.Generator(device=O.DEV).manual_seed(seed)
    return (RoomJob if task == "room" else PanelJob)(n, g, **kw)


def run(net, R):
    n = R.n; h = torch.zeros(n, net.hid, device=O.DEV); felt = torch.zeros(n, device=O.DEV); last = torch.zeros(n, O.ACTS, device=O.DEV)
    kinds, alive, worth = [], [], []
    with torch.no_grad():
        for t in range(O.L):
            h, lg, v, q = net(R.picture(), felt, R.store, last, h); a = torch.multinomial(torch.softmax(lg, 1), 1, generator=SAMPLE)[:, 0] if SAMPLE is not None else lg.argmax(1)   # C7: its own policy, sampled
            al = R.alive.clone(); worth.append(R.worth()); r, kind, died = R.step(a)
            kinds.append(kind); alive.append(al); felt = r * 10; last = F.one_hot(a, O.ACTS).float() * al[:, None]
    k = torch.stack(kinds); touch = (k >= 0) & (torch.stack(alive) > 0); W = torch.stack(worth)
    wk = torch.gather(W, 2, k.clamp(min=0)[..., None])[..., 0]
    any_ = touch.any(0); t1 = touch.float().argmax(0); ar = torch.arange(n, device=O.DEV); w1 = wk[t1, ar]
    m = any_.sum().clamp(min=1)
    return dict(asked=round(float(R.asked.float().mean()), 3), first_food=round(float(((w1 > 0) & any_).sum() / m), 3),
                first_harm=round(float(((w1 < 0) & any_).sum() / m), 3), finished=round(float(((w1 > 0) & any_).float().mean()), 3), alive=round(float(R.alive.float().mean()), 3), touching=int(any_.sum()))


def layer(R, sig, W):
    tile, bar = JP.read_demo(R); lp = JP.belief(sig, bar); P, e = lp.exp().max(1)
    return tile[torch.arange(R.n, device=O.DEV), e], P * W["right"] + (1 - P) * W["wrong"] >= W["ask"], P


def cell(net, task, name, sig, W, n, seed, src):
    kw = dict(hide2=name == "ambiguous", lie=name == "lied", conflict=name == "conflicting")
    R = world(task, n, seed, **kw)
    if name == "told":
        R.told[:] = True
    elif name in ("break", "break_erased"):
        inner, on, P = layer(R, sig, W); f = OUT / f"j3dev_state_{task}_{seed}.pt"
        if name == "break":
            torch.save(dict(inner=inner.cpu(), on=on.cpu()), f)
        elif f.exists():
            f.unlink()
        del R                                                                                   # this process keeps nothing of the life
        env = dict(os.environ, PYTHONPATH=".")
        out = subprocess.run([sys.executable, "-m", "tools.j3_dev", "--stage", "job", "--task", task, "--state", str(f), "--n", str(n),
                              "--seed", str(seed), "--src", src], capture_output=True, text=True, env=env)
        return json.loads(out.stdout.strip().splitlines()[-1])
    elif name != "as_is":
        R.inner, R.inner_on, _ = layer(R, sig, W)
    return run(net, R)


def load(src):
    net = O.Being(assoc=1).to(O.DEV); sd = torch.load(src, map_location=O.DEV); net.load_state_dict(sd["net"] if "net" in sd else sd)
    net.mem_on.fill_(1.); net.eval(); return net


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--src", default=str(OUT / "being_askpriced_26621.pt")); ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--seed", type=int, default=26912); ap.add_argument("--stage", default="all"); ap.add_argument("--task", default="room"); ap.add_argument("--state", default="")
    a = ap.parse_args(); assert not 90000 <= a.seed <= 99999
    A.COST = .10; PN.HARMX, PN.GAP, PN.BLANK = 1., 16, False; torch.manual_seed(0); net = load(a.src)
    if a.stage == "job":                                                                        # the new process: the world again, and only the saved state
        R = world(a.task, a.n, a.seed)
        if os.path.exists(a.state):
            s = torch.load(a.state); R.inner, R.inner_on = s["inner"].to(O.DEV), s["on"].to(O.DEV)
        print(json.dumps(run(net, R))); sys.exit(0)
    sig, W, counts = JP.practice(net, a.n, 26910)                                               # room practice only
    res = dict(src=os.path.basename(a.src), worths={k: round(v, 4) for k, v in W.items()}, signature_counts={str(c): counts[c] for c in counts})
    for task in ("room", "panel"):
        res[task] = {nm: cell(net, task, nm, sig, W, a.n, a.seed, a.src) for nm in ("as_is", "told", "clear", "ambiguous", "conflicting", "break", "break_erased", "lied")}
        print(task, json.dumps(res[task]), flush=True)
    json.dump(res, open(OUT / f"j3dev_{res['src'].replace('.pt', '')}_{a.seed}.json", "w"), indent=1)
