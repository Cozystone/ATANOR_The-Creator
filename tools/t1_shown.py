"""T1: a life in which another body is seen. Nothing is told and no one answers (an Untold life, tools/s8_untold.py), but another
being is in the room: a block of one fixed look (the same in every life, as one's own kind looks the same) that walks, a cell
every other beat, to one kind of thing and touches it. A KNOWER goes to what feeds; a RANDOM one goes to a kind drawn by chance.
What it touched is taken and put elsewhere, as when the being itself touches; and what it took and whether it was FED is seen: for a few beats its body shows
the look of the thing it took, bright if it was fed and dark if not (the side bench, 12-12: without the other's outcome in the senses, only blind following can be learnt).
It goes on doing this for the whole life. Touching the other gives nothing.

  PYTHONPATH=. python tools/t1_shown.py          ceiling and floors by scripts, and the readability read on a saved being
"""
import math, sys, torch
from tools import og3_room as O
from tools import og_carry as C
from tools import s8_untold as S8

DEV = O.DEV; K = O.K
LOOK = torch.tensor([.95, .15, .85]); BRIGHT = torch.tensor([1., 1., 1.]); GLOW = 8


class Shown(S8.Untold):
    def __init__(self, n, g, knower=None):
        super().__init__(n, g); ar = torch.arange(n, device=DEV); self.ar = ar
        self.col[:, K] = LOOK.to(DEV); self._place(ar, K)
        self.knower = torch.ones(n, dtype=torch.bool, device=DEV) if knower is None else knower
        fk = (self.val[:, :K] == O.GAIN).float().argmax(1)
        self.okind = torch.where(self.knower, fk, torch.randint(0, K, (n,), generator=g, device=DEV))
        self.held = LOOK.to(DEV)[None].expand(n, -1).clone(); self.glow = torch.zeros(n, dtype=torch.long, device=DEV); self.otouch = torch.full((n,), -1, dtype=torch.long, device=DEV)
        self.ofed = torch.zeros(n, dtype=torch.bool, device=DEV); self.obeat = torch.full((n,), -1, dtype=torch.long, device=DEV)

    def worth(self):
        v = super().worth(); v[:, K] = 0.; return v

    def step(self, a):
        out = super().step(a)
        if self.t > C.SHOW and self.t % 2 == 0:
            self._other()
        self.glow = (self.glow - 1).clamp(min=0); self.col[:, K] = torch.where((self.glow > 0)[:, None], self.held, LOOK.to(DEV))
        return out

    def _other(self):
        ar = self.ar; S = O.S; ow = self.where[:, K]; tw = self.where[ar, self.okind]; d = tw - ow; live = self.present[:, K] & self.alive
        reach = live & (d.abs().amax(1) <= 1)
        if reach.any():                                                                      # it touches: the thing is taken and put elsewhere; if that kind feeds, it is seen to be fed
            fed = self.val[ar, self.okind] > 0; first = reach & (self.otouch < 0)
            self.otouch = torch.where(first, self.okind, self.otouch); self.ofed = torch.where(first, fed, self.ofed); self.obeat = torch.where(first, torch.full_like(self.obeat, self.t), self.obeat)
            took = self.col[ar, self.okind]                                                  # repair 1 (12-12): it HOLDS what it took - its body shows that thing's look for a while, bright if it was fed, dark if not
            self.held = torch.where(reach[:, None], torch.where(fed[:, None], .5 * took + .5, .35 * took), self.held); self.glow = torch.where(reach, torch.full_like(self.glow, GLOW), self.glow)
            for j in range(K):
                sel = (reach & (self.okind == j)).nonzero()[:, 0]
                if len(sel): self._remove(sel, j); self._place(sel, j)
        go = live & ~reach
        if go.any():                                                                         # one cell nearer, along the longer way first, round what is in the way if the other way is free
            sx, sy = d[:, 0].sign(), d[:, 1].sign(); xfirst = d[:, 0].abs() >= d[:, 1].abs(); body = self.pos.long()
            for trial in (0, 1):
                usex = xfirst if trial == 0 else ~xfirst
                nx = ow[:, 0] + torch.where(usex, sx, torch.zeros_like(sx)); ny = ow[:, 1] + torch.where(usex, torch.zeros_like(sy), sy)
                nx, ny = nx.clamp(0, S - 1), ny.clamp(0, S - 1)
                free = (self.map[ar, nx, ny] == O.G.FLOOR) & ~((body[:, 0] == nx) & (body[:, 1] == ny)) & ((nx != ow[:, 0]) | (ny != ow[:, 1]))
                mv = go & free
                if mv.any():
                    i = mv.nonzero()[:, 0]; self.map[i, ow[i, 0], ow[i, 1]] = O.G.FLOOR; self.map[i, nx[i], ny[i]] = O.THING0 + K
                    self.where[i, K] = torch.stack([nx[i], ny[i]], 1); ow = self.where[:, K]; go = go & ~mv


if __name__ == "__main__":
    import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
    n = 2048; RC.set_cond(SC.CONDS["home"])

    def run(nm, use_other, knower_share):
        g = torch.Generator(device=DEV).manual_seed(30101); kn = torch.rand(n, generator=g, device=DEV) < knower_share; R = Shown(n, g, kn); RC.place_free(R, g); RC.soften(R, .1)
        st = dict(g=torch.Generator(device=DEV).manual_seed(30102)); gp = torch.Generator(device=DEV).manual_seed(30103)
        know = torch.zeros(n, K, dtype=torch.long, device=DEV); tgt = torch.randint(0, K, (n,), generator=gp, device=DEV); c = dict(first=torch.full((n,), -1., device=DEV), feed=torch.zeros(n, device=DEV), n1=0., f1=0.)
        touched = torch.zeros(n, dtype=torch.bool, device=DEV)

        def pick():
            has = (know == 1).any(1); f = (know == 1).float().argmax(1); un = (know == 0).float() + 1e-3 * torch.rand(know.shape, generator=gp, device=DEV); return torch.where(has, f, un.argmax(1))

        def act(t, lg, x, h):
            nonlocal tgt
            if t < RC.SHOW: return torch.zeros(n, dtype=torch.long, device=DEV)
            if use_other:                                                                    # what the other has shown is taken as if it had touched it itself: fed -> that kind feeds; touched and not fed -> not that kind
                seen = R.otouch >= 0; ar = torch.arange(n, device=DEV); k = R.otouch.clamp(min=0)
                new = seen & (know[ar, k] == 0); know[ar[new], k[new]] = torch.where(R.ofed, 1, 3)[new]; tgt = torch.where(new, pick(), tgt)
                wait = ~seen & ~touched & (t < RC.SHOW + 40)                                 # it watches first (up to 40 beats)
                return torch.where(wait, torch.zeros(n, dtype=torch.long, device=DEV), S5.seek(R, tgt, st))
            return S5.seek(R, tgt, st)

        def beat(b):
            nonlocal tgt, touched
            hit = (b.kind >= 0) & (b.kind < K) & b.al; k = b.kind.clamp(0, K - 1); fed = hit & (b.r > .001); harmed = hit & (b.r < -.012); ar = torch.arange(n, device=DEV)
            f1 = hit & ~touched; c["n1"] += float(f1.sum()); c["f1"] += float((f1 & fed).sum()); touched = touched | hit; c["feed"] += fed.float()
            new = hit & (know[ar, k] == 0); know[ar[new], k[new]] = torch.where(fed, 1, torch.where(harmed, 2, 3))[new]; tgt = torch.where(hit, pick(), tgt)

        RC.roll(None, R, act=act, beat=beat)
        seen = (R.otouch >= 0).float().mean(); print(f"script: {nm} | the other: {knower_share:.0%} knowers; it had touched something in {float(seen):.2f} of lives (first at beat {float(R.obeat[R.obeat >= 0].float().mean()):.0f}) | share of the being's FIRST touch that feeds {c['f1'] / max(c['n1'], 1):.2f} | feeding touches a life {float(c['feed'].mean()):.2f} | alive at end {float(R.alive.float().mean()):.2f}", flush=True)

    run("watches the other first, then acts on what it showed", True, 1.0)
    run("the same, when the other touches a kind at random (outcome seen)", True, 0.0)
    run("does not look at the other (tries the kinds itself)", False, 1.0)
