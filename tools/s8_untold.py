"""S8: a life in which nothing is told and no one answers. The screen is blank (as an untold Ask life looks), a press brings no
answer, and what feeds can only be found by touching and be kept by remembering what the touch gave. For final-gate conditions 1
(learning a rule by living it, with less trial and error the next time in the same life) and 3 (leaving what stopped paying).

  PYTHONPATH=. python tools/s8_untold.py            the ceiling and the floors: scripts (reads only)
"""
import torch
from tools import og3_room as O
from tools import og_carry as C
from tools import og_panel as PN

DEV = O.DEV
DARK = __import__("os").environ.get("S5_UNTOLD_DARK", "0") == "1"


class Untold(C.Carry):
    """A Carry life whose screen tells nothing and shows that no one is there to ask."""
    def __init__(self, n, g):
        super().__init__(torch.zeros(n, dtype=torch.long, device=DEV), g)

    def picture(self):
        if self.t >= C.SHOW:
            return O.Room.picture(self)
        img = PN.BG.to(DEV)[None, None, None].expand(self.n, O.H_, O.W_, 3).clone(); img[:, :6] = 0. if DARK else PN.BAN0.to(DEV)                                      # no mark in the middle of the screen: no one is there to ask (every other screen has it). DARK (S8b): the banner itself is dark too - the mark alone is 6 pixels, which the averaged eye hardly senses
        return img.permute(0, 3, 1, 2).contiguous()

    def step(self, a):
        if hasattr(self, "turn"):                                                        # T0-7A: in the lives marked, at a beat drawn per life and without a sign, the kind that fed gives nothing from now on and the kind that gave nothing feeds (the harming kind stays)
            m = (self.turn == self.t).nonzero()[:, 0]
            if len(m):
                v = self.val[m, :O.K]; fed = v == O.GAIN; nul = v == 0; v = torch.where(fed, torch.zeros_like(v), torch.where(nul, torch.full_like(v, O.GAIN), v)); self.val[m, :O.K] = v
        if hasattr(self, "turns"):                                                       # T0-7G: at each of the beats drawn for this life (up to a few), without a sign, the kind that feeds changes places with one of the other two kinds, drawn by a coin (so what harms may move too)
            m = (self.turns == self.t).any(1).nonzero()[:, 0]
            if len(m):
                v = self.val[m, :O.K]; f = (v == O.GAIN).float().argmax(1); o = (f + 1 + torch.randint(0, O.K - 1, (len(m),), generator=self.g, device=DEV)) % O.K; i = torch.arange(len(m), device=DEV)
                vf, vo = v[i, f].clone(), v[i, o].clone(); v[i, f] = vo; v[i, o] = vf; self.val[m, :O.K] = v
        return super().step(a)


if __name__ == "__main__":
    import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
    n = 2048; RC.set_cond(SC.CONDS["home"]); K = O.K
    import sys; HARM = float(sys.argv[1]) if len(sys.argv) > 1 else 0.     # how much a harming touch takes (0 = as much as a feeding one gives, as the room is; .1 = S5-I's survivable harm)
    print(f"harm per touch: {HARM or O.GAIN}", flush=True)

    def run(nm, policy):
        g = torch.Generator(device=DEV).manual_seed(29801); R = Untold(n, g); RC.place_free(R, g); RC.soften(R, HARM); st = dict(g=torch.Generator(device=DEV).manual_seed(29802)); gp = torch.Generator(device=DEV).manual_seed(29803)
        know = torch.zeros(n, K, dtype=torch.long, device=DEV)                             # what a touch of each kind has given this life: 0 not touched, 1 fed, 2 harmed, 3 nothing
        tgt = torch.randint(0, K, (n,), generator=gp, device=DEV); c = dict(feed=torch.zeros(n, device=DEV), harm=torch.zeros(n, device=DEV), none=torch.zeros(n, device=DEV), first=torch.full((n,), -1., device=DEV), after=[0., 0.], seq=[])
        last_fed = torch.zeros(n, dtype=torch.bool, device=DEV)

        def act(t, lg, x, h):
            return torch.zeros(n, dtype=torch.long, device=DEV) if t < RC.SHOW else S5.seek(R, tgt, st)

        def beat(b):
            nonlocal tgt, know, last_fed
            hit = (b.kind >= 0) & b.al; k = b.kind.clamp(min=0); fed = hit & (b.r > .001); harmed = hit & (b.r < -.012); nothing = hit & ~fed & ~harmed
            c["feed"] += fed.float(); c["harm"] += harmed.float(); c["none"] += nothing.float(); c["first"] = torch.where((c["first"] < 0) & fed, torch.full_like(c["first"], float(b.t)), c["first"])
            c["after"][0] += float((hit & last_fed & fed).sum()); c["after"][1] += float((hit & last_fed).sum()); last_fed = torch.where(hit, fed, last_fed)
            ar = torch.arange(n, device=DEV); new = hit & (know[ar, k] == 0); know[ar[new], k[new]] = torch.where(fed, 1, torch.where(harmed, 2, 3))[new]   # the first touch of a kind says what it is (a full store takes nothing from what feeds)
            tgt = torch.where(hit, policy(know, k, fed, gp), tgt)

        RC.roll(None, R, act=act, beat=beat)
        print(f"script: {nm} | alive at end {float(R.alive.float().mean()):.2f} | touches a life: what feeds {float(c['feed'].mean()):.2f}, what harms {float(c['harm'].mean()):.2f}, what gives nothing {float(c['none'].mean()):.2f} | first feeding touch at beat {float(c['first'][c['first'] >= 0].mean()):.0f} (never {float((c['first'] < 0).float().mean()):.2f}) | after a feeding touch the next touch feeds {c['after'][0] / max(c['after'][1], 1):.2f}", flush=True)

    def try_and_stay(know, k, fed, gp):                                                     # stay with what fed; else an untouched kind; never again what harmed or gave nothing
        has = (know == 1).any(1); f = (know == 1).float().argmax(1); un = (know == 0).float() + 1e-3 * torch.rand(know.shape, generator=gp, device=DEV); return torch.where(has, f, un.argmax(1))

    def any_kind(know, k, fed, gp):
        return torch.randint(0, K, (len(k),), generator=gp, device=DEV)

    def first_only(know, k, fed, gp):
        return k

    run("tries the kinds, stays with what fed (knows the rule of this life)", try_and_stay)
    run("any kind after each touch", any_kind)
    run("stays with the first kind it touched whatever it gave", first_only)
