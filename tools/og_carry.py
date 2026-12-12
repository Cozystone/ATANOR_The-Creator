"""OG-carry (registered in OUTER_LOOP_THEORY.md): is a want shown on one host kept and used on another?
A life starts on the panel's screen: for 16 beats the being sees the panel background with the banner in the colour of the kind that
feeds in this life (no tiles; its acts move nothing). Then the screen is gone and it stands in the room, where things wear the same
life-new colours. From the being that lives both worlds (OG-both). Nothing tells it that the two belong together.
  shown - grows with the banner shown            blank - same life, the banner stays neutral
  PYTHONPATH=. python -m tools.og_carry ARM [--updates 1000] [--seed 26541]"""
import json, time, argparse, torch
import torch.nn.functional as F
from tools import og3_room as O
from tools import og_panel as PN

N, EVAL, SHOW = 256, 250, 16
OUT = O.OUT.parent / "og_cross"
BLANK = False
PRESSALL = __import__("os").environ.get("S5_PRESSALL", "0") == "1"                          # S5-AF: off = as before


class Carry(O.Room):
    def picture(self):
        if self.t >= SHOW:
            return super().picture()
        n = self.n; img = PN.BG.to(O.DEV)[None, None, None].expand(n, O.H_, O.W_, 3).clone(); img[:, :6] = PN.BAN0.to(O.DEV)
        if not BLANK:
            fk = (self.val[:, :O.K] == O.GAIN).float().argmax(1); img[:, :6] = self.col[torch.arange(n, device=O.DEV), fk][:, None, None]
        img[:, 34:37, O.W_ // 2 - 1:O.W_ // 2 + 1] = 1.0
        return img.permute(0, 3, 1, 2).contiguous()

    def step(self, a):
        if PRESSALL and self.t < SHOW:                                                       # S5-AF: a first press on the screen costs here what it costs in an Ask life (the screens look the same; the world now answers the same)
            from tools import og_ask as A_
            if not hasattr(self, "pressed"):
                self.pressed = torch.zeros(self.n, dtype=torch.bool, device=O.DEV)
            w0 = O.whole(self.store); p_ = (a == 4) & self.alive & ~self.pressed; self.pressed |= p_; self.store = (self.store - A_.COST * p_.float()).clamp(0, 1)
            self._act = a; r, kind, died = super().step(torch.zeros_like(a)); del self._act
            return (O.whole(self.store) - w0) * (self.alive | died).float(), kind, died
        self._act = a; out = super().step(torch.zeros_like(a) if self.t < SHOW else a); del self._act      # on the screen its acts move nothing in the room (they still cost what acting costs when ACTCOST > 0)
        return out


def world(n, g):
    return Carry(torch.zeros(n, dtype=torch.long, device=O.DEV), g)


def read(net, blank, n=512, seed=26542):
    global BLANK
    out = {}; keep = BLANK; BLANK = blank
    for cond in ("intact", "lost_at_switch"):
        g = torch.Generator(device=O.DEV).manual_seed(seed); R = world(n, g)
        h = torch.zeros(n, net.hid, device=O.DEV); felt = torch.zeros(n, device=O.DEV); last = torch.zeros(n, O.ACTS, device=O.DEV)
        kinds, alive, worth = [], [], []
        with torch.no_grad():
            for t in range(O.L):
                if cond == "lost_at_switch" and t == SHOW:
                    h = torch.zeros_like(h); felt = torch.zeros_like(felt); last = torch.zeros_like(last)
                h, lg, v, q = net(R.picture(), felt, R.store, last, h); a = lg.argmax(1)
                al = R.alive.clone(); worth.append(R.worth()); r, kind, died = R.step(a)
                kinds.append(kind); alive.append(al); felt = r * 10; last = F.one_hot(a, O.ACTS).float() * al[:, None]
        k = torch.stack(kinds); touch = (k >= 0) & (torch.stack(alive) > 0)
        food = torch.gather(torch.stack(worth), 2, k.clamp(min=0)[..., None])[..., 0] > 0
        any_ = touch.any(0); t1 = touch.float().argmax(0); f1 = food[t1, torch.arange(n, device=O.DEV)]
        out[cond] = dict(alive=round(float(R.alive.float().mean()), 3), first_food=round(float((f1 & any_).sum() / any_.sum().clamp(min=1)), 3),
                         food=round(float((food & touch).sum() / touch.sum().clamp(min=1)), 3), lives_touching=int(any_.sum()),
                         first_beat_median=float(t1[any_].float().median()) if any_.any() else -1.)
    BLANK = keep
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("arm"); ap.add_argument("--updates", type=int, default=1000); ap.add_argument("--seed", type=int, default=26541)
    ap.add_argument("--src", default=str(OUT / "being_both_26473.pt"))
    a = ap.parse_args(); assert a.arm in ("shown", "blank") and not 7701 <= a.seed <= 7712
    BLANK = a.arm == "blank"
    torch.manual_seed(a.seed); g = torch.Generator(device=O.DEV).manual_seed(a.seed)
    net = O.Being(assoc=1).to(O.DEV); sd = torch.load(a.src, map_location=O.DEV); net.load_state_dict(sd["net"] if "net" in sd else sd)
    net.mem_on.fill_(1.); opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    log = open(OUT / f"carry_{a.arm}_{a.seed}.jsonl", "w"); t0 = time.time()
    for u in range(a.updates + 1):
        if u % EVAL == 0:
            net.eval(); row = dict(update=u, minutes=round((time.time() - t0) / 60, 1), shown=read(net, False), blank=read(net, True)); net.train()
            log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row), flush=True)
        if u == a.updates:
            break
        O.life(net, world(N, g), learn=True, opt=opt)
    torch.save(net.state_dict(), OUT / f"being_carry_{a.arm}_{a.seed}.pt")
