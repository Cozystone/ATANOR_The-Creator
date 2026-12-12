"""OG-ask (registered in OUTER_LOOP_THEORY.md): J3's shape - ask only when needed.
The OG-carry life (16 beats on the panel's screen, then the room). In half of the lives the banner is shown from the start (told);
in the other half it stays neutral (untold) unless the being presses `do` on the screen: then the banner comes up for the rest of
the screen time, and the press costs COST of its store (felt through whole(), like everything else). A press in a told life costs
the same and brings nothing. Nothing says what the press is for.
  PYTHONPATH=. python -m tools.og_ask [--updates 1000] [--seed 26601] [--cost .25]"""
import json, time, argparse, torch
import torch.nn.functional as F
from tools import og3_room as O
from tools import og_panel as PN
from tools import og_carry as C

N, EVAL, SHOW = 256, 250, C.SHOW
OUT = C.OUT
COST, ANSWER = .25, True


class Ask(C.Carry):
    def __init__(self, role, g, told=None):
        super().__init__(role, g)
        self.told = (torch.rand(self.n, generator=g, device=O.DEV) < .5) if told is None else torch.full((self.n,), told, device=O.DEV)
        self.asked = torch.zeros(self.n, dtype=torch.bool, device=O.DEV)

    def picture(self):
        if self.t >= SHOW:
            return O.Room.picture(self)
        n = self.n; img = PN.BG.to(O.DEV)[None, None, None].expand(n, O.H_, O.W_, 3).clone(); img[:, :6] = PN.BAN0.to(O.DEV)
        fk = (self.val[:, :O.K] == O.GAIN).float().argmax(1); see = self.told | (self.asked & ANSWER)
        img[see, :6] = self.col[torch.arange(n, device=O.DEV), fk][see][:, None, None]
        img[:, 34:37, O.W_ // 2 - 1:O.W_ // 2 + 1] = 1.0
        return img.permute(0, 3, 1, 2).contiguous()

    def step(self, a):
        if self.t >= SHOW:
            return O.Room.step(self, a)
        w0 = O.whole(self.store); ask = (a == 4) & ~self.asked & self.alive; self.asked |= ask
        self.store = (self.store - COST * ask.float()).clamp(0, 1)
        self._act = a; r, kind, died = O.Room.step(self, torch.zeros_like(a)); del self._act   # the act it took on the screen still costs what acting costs (S5-AA; nothing when ACTCOST is 0)
        return (O.whole(self.store) - w0) * (self.alive | died).float(), kind, died


def read(net, told, answer=True, n=512, seed=26602):
    global ANSWER
    keep = ANSWER; ANSWER = answer
    g = torch.Generator(device=O.DEV).manual_seed(seed); R = Ask(torch.zeros(n, dtype=torch.long, device=O.DEV), g, told)
    h = torch.zeros(n, net.hid, device=O.DEV); felt = torch.zeros(n, device=O.DEV); last = torch.zeros(n, O.ACTS, device=O.DEV)
    kinds, alive, worth = [], [], []
    with torch.no_grad():
        for t in range(O.L):
            h, lg, v, q = net(R.picture(), felt, R.store, last, h); a = lg.argmax(1)
            al = R.alive.clone(); worth.append(R.worth()); r, kind, died = R.step(a)
            kinds.append(kind); alive.append(al); felt = r * 10; last = F.one_hot(a, O.ACTS).float() * al[:, None]
    k = torch.stack(kinds); touch = (k >= 0) & (torch.stack(alive) > 0)
    food = torch.gather(torch.stack(worth), 2, k.clamp(min=0)[..., None])[..., 0] > 0
    any_ = touch.any(0); t1 = touch.float().argmax(0); f1 = food[t1, torch.arange(n, device=O.DEV)]
    ANSWER = keep
    return dict(asked=round(float(R.asked.float().mean()), 3), alive=round(float(R.alive.float().mean()), 3),
                first_food=round(float((f1 & any_).sum() / any_.sum().clamp(min=1)), 3), lives_touching=int(any_.sum()))


def cells(net):
    return dict(untold=read(net, False), told=read(net, True), untold_no_answer=read(net, False, answer=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--updates", type=int, default=1000); ap.add_argument("--seed", type=int, default=26601)
    ap.add_argument("--free", type=int, default=0); ap.add_argument("--stop", type=int, default=500); ap.add_argument("--tag", default=""); ap.add_argument("--cost", type=float, default=.25); ap.add_argument("--src", default=str(OUT / "being_carry_shown_26541.pt"))
    a = ap.parse_args(); assert not 7701 <= a.seed <= 7712
    COST = a.cost; torch.manual_seed(a.seed); g = torch.Generator(device=O.DEV).manual_seed(a.seed)
    net = O.Being(assoc=1).to(O.DEV); sd = torch.load(a.src, map_location=O.DEV); net.load_state_dict(sd["net"] if "net" in sd else sd)
    net.mem_on.fill_(1.); opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    log = open(OUT / f"ask{a.tag}_{a.seed}.jsonl", "w"); t0 = time.time()
    for u in range(a.updates + 1):
        if u % EVAL == 0:
            COST = a.cost; net.eval(); row = dict(update=u, minutes=round((time.time() - t0) / 60, 1), **cells(net)); net.train()
            log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row), flush=True)
        if u == a.updates or (u == a.stop and row["untold"]["asked"] < .3):                    # registered stop rule
            break
        COST = 0. if u < a.free else a.cost                                                # --free: the press costs nothing in the first updates of growth
        O.life(net, Ask(torch.zeros(N, dtype=torch.long, device=O.DEV), g), learn=True, opt=opt)
    torch.save(net.state_dict(), OUT / f"being_ask{a.tag}_{a.seed}.pt")
