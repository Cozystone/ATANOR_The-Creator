"""OG-turns (registered in OUTER_LOOP_THEORY.md): J1's "then several acts" as an ordered job, and what is unfinished.
The OG-carry life, but the job has two kinds that take turns: the banner's left half wears the colour of the kind to touch first,
its right half the kind to touch second. In the room the kind that is due feeds; the other one of the two harms; after every touch
of the due kind the turn passes to the other. The third kind always harms. Nothing in the room shows whose turn it is: the being
has to keep what was shown AND where in the job it stands.
  PYTHONPATH=. python -m tools.og_turns [--updates 1000] [--seed 26671]"""
import json, time, argparse, torch
import torch.nn.functional as F
from tools import og3_room as O
from tools import og_panel as PN
from tools import og_carry as C

N, EVAL, SHOW, BREAK = 256, 250, C.SHOW, 96
OUT = C.OUT


HARM = 0.                                                                             # S8: what a harming touch takes in these lives when the world sets it (0 = as much as a feeding one gives, as before)


class Turns(C.Carry):
    def __init__(self, n, g):
        super().__init__(torch.zeros(n, dtype=torch.long, device=O.DEV), g)
        a = (self.val[:, :O.K] == O.GAIN).float().argmax(1); b = (self.val[:, :O.K] == 0).float().argmax(1)
        self.two = torch.stack([a, b], 1); self.phase = torch.zeros(n, dtype=torch.long, device=O.DEV)

    def due(self):
        return self.two.gather(1, self.phase[:, None])[:, 0]

    def picture(self):
        if self.t >= SHOW:
            return O.Room.picture(self)
        n = self.n; ar = torch.arange(n, device=O.DEV); img = PN.BG.to(O.DEV)[None, None, None].expand(n, O.H_, O.W_, 3).clone(); img[:, :6] = PN.BAN0.to(O.DEV)
        if not C.BLANK:
            img[:, :6, :O.W_ // 2] = self.col[ar, self.two[:, 0]][:, None, None]; img[:, :6, O.W_ // 2:] = self.col[ar, self.two[:, 1]][:, None, None]
        img[:, 34:37, O.W_ // 2 - 1:O.W_ // 2 + 1] = 1.0
        return img.permute(0, 3, 1, 2).contiguous()

    def worth(self):
        v = torch.full((self.n, O.K + 1), -(HARM or O.GAIN), device=O.DEV); v[:, O.K] = 0.
        v[torch.arange(self.n, device=O.DEV), self.due()] = O.GAIN
        return v

    def step(self, a):
        d = self.due(); al = self.alive.clone(); r, kind, died = super().step(a)
        self.phase = self.phase ^ ((kind == d) & al).long()
        return r, kind, died


def read(net, blank=False, lost=None, n=512, seed=26672):
    keep = C.BLANK; C.BLANK = blank
    g = torch.Generator(device=O.DEV).manual_seed(seed); R = Turns(n, g)
    h = torch.zeros(n, net.hid, device=O.DEV); felt = torch.zeros(n, device=O.DEV); last = torch.zeros(n, O.ACTS, device=O.DEV)
    ok, tch, alv = [], [], []; disc = torch.zeros(n, device=O.DEV)
    with torch.no_grad():
        for t in range(O.L):
            if lost is not None and t == lost:
                h = torch.zeros_like(h); felt = torch.zeros_like(felt); last = torch.zeros_like(last)
            h, lg, v, q = net(R.picture(), felt, R.store, last, h); a = lg.argmax(1)
            al = R.alive.clone(); d = R.due(); r, kind, died = R.step(a); disc += (.97 ** t) * r
            ok.append((kind == d) & al); tch.append((kind >= 0) & al); alv.append(al); felt = r * 10; last = F.one_hot(a, O.ACTS).float() * al[:, None]
    C.BLANK = keep; ok, tch = torch.stack(ok), torch.stack(tch); ar = torch.arange(n, device=O.DEV)

    def first_from(t0):
        tt = tch[t0:]; any_ = tt.any(0); t1 = tt.float().argmax(0)
        return round(float((ok[t0:][t1, ar] & any_).sum() / any_.sum().clamp(min=1)), 3), int(any_.sum())
    f0, n0 = first_from(0); fb, nb = first_from(BREAK); cnt = tch.sum(0).float()
    second = torch.zeros(n, dtype=torch.bool, device=O.DEV); c = torch.zeros(n, device=O.DEV); has2 = torch.zeros(n, dtype=torch.bool, device=O.DEV)
    for t in range(O.L):
        hit = tch[t] & (c == 1); second |= hit & ok[t]; has2 |= hit; c += tch[t].float()
    return dict(due_share=round(float(ok.sum() / tch.sum().clamp(min=1)), 3), first_due=f0, second_due=round(float(second.sum() / has2.sum().clamp(min=1)), 3),
                first_after_break_due=fb, lives_touching_after_break=nb, touches_per_life=round(float(cnt.mean()), 2),
                due_touches_per_life=round(float(ok.sum(0).float().mean()), 2), alive=round(float(R.alive.float().mean()), 3), discounted=round(float(disc.mean()), 3))


def cells(net):
    return dict(shown=read(net), blank=read(net, blank=True), lost_at_switch=read(net, lost=SHOW), lost_at_break=read(net, lost=BREAK))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--updates", type=int, default=1000); ap.add_argument("--seed", type=int, default=26671)
    ap.add_argument("--stop", type=int, default=500); ap.add_argument("--floor", type=float, default=.5); ap.add_argument("--src", default=str(OUT / "being_carry_shown_26541.pt")); ap.add_argument("--tag", default="")
    a = ap.parse_args(); assert not 7701 <= a.seed <= 7712
    torch.manual_seed(a.seed); g = torch.Generator(device=O.DEV).manual_seed(a.seed)
    net = O.Being(assoc=1).to(O.DEV); sd = torch.load(a.src, map_location=O.DEV); net.load_state_dict(sd["net"] if "net" in sd else sd)
    net.mem_on.fill_(1.); opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    if a.updates == 0:
        net.eval(); print(json.dumps(cells(net), indent=1)); raise SystemExit
    log = open(OUT / f"turns{a.tag}_{a.seed}.jsonl", "w"); t0 = time.time()
    for u in range(a.updates + 1):
        if u % EVAL == 0:
            net.eval(); row = dict(update=u, minutes=round((time.time() - t0) / 60, 1), **cells(net)); net.train()
            log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row), flush=True)
        if u == a.updates or (u == a.stop and row["shown"]["due_share"] < a.floor):                    # registered stop rule
            break
        C.BLANK = False; O.life(net, Turns(N, g), learn=True, opt=opt)
    torch.save(net.state_dict(), OUT / f"being_turns{a.tag}_{a.seed}.pt")
