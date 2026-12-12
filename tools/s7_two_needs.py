"""S7: a life with two needs. The body has a second store that drains like the first; two kinds are told on the screen (as in a
Turns life: left colour, right colour); the left kind feeds the first store, the right kind feeds the second, at any time; the
third kind harms the first store. Its wholeness is as the founder fixed it (11-20): 1 - the mean squared deficit over its stores.
A life ends when either store is empty. Nothing here says which kind to go for: that is in the body's two numbers.

  PYTHONPATH=. python tools/s7_two_needs.py            the ceiling: scripts that know the world (reads only)
"""
import sys, torch
from tools import og3_room as O
from tools import og_carry as C
from tools import og_turns as T

DEV = O.DEV


class Two(T.Turns):
    def __init__(self, n, g):
        super().__init__(n, g); self.store2 = torch.full((n,), .5, device=DEV)

    def worth(self):                                                                    # what a touch gives the FIRST store: the left kind feeds it, the right kind gives it nothing, the third harms
        v = torch.full((self.n, O.K + 1), -O.GAIN, device=DEV); v[:, O.K] = 0.; ar = torch.arange(self.n, device=DEV)
        v[ar, self.two[:, 0]] = O.GAIN; v[ar, self.two[:, 1]] = 0.
        return v

    def due(self):                                                                      # the kind that feeds the emptier store (for scripts and counts; the being is not told this)
        return torch.where(self.store <= self.store2, self.two[:, 0], self.two[:, 1])

    def whole2(self):
        return 1 - ((1 - self.store) ** 2 + (1 - self.store2) ** 2) / 2

    def step(self, a):
        w0 = self.whole2(); al = self.alive.clone(); room = self.t >= C.SHOW
        r, kind, died = C.Carry.step(self, a)                                           # the room's step for the first store (and what a press on the screen costs, when that switch is on)
        water = (kind == self.two[:, 1]) & al & room
        self.store2 = (self.store2 + O.GAIN * water.float() - O.DRAIN * al.float()).clamp(0, 1) * al.float()
        d2 = self.alive & (self.store2 <= 0); self.alive = self.alive & ~d2; died = died | d2
        self.store = self.store * self.alive.float(); self.store2 = self.store2 * self.alive.float()
        return (self.whole2() - w0) * al.float(), kind, died


if __name__ == "__main__":
    import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
    n = 2048; RC.set_cond(SC.CONDS["home"])
    for nm, pick in (("goes for what feeds the emptier store", lambda R: R.due()), ("always the left kind (first store only)", lambda R: R.two[:, 0]), ("always the right kind (second store only)", lambda R: R.two[:, 1]),
                     ("takes them in turn whatever its stores say", None)):
        g = torch.Generator(device=DEV).manual_seed(29701); R = Two(n, g); RC.place_free(R, g); st = dict(g=torch.Generator(device=DEV).manual_seed(29702)); c = dict(f=torch.zeros(n, device=DEV), w=torch.zeros(n, device=DEV), ph=torch.zeros(n, dtype=torch.long, device=DEV))

        def act(t, lg, x, h):
            if t < RC.SHOW: return torch.zeros(n, dtype=torch.long, device=DEV)
            return S5.seek(R, pick(R) if pick is not None else R.two.gather(1, c["ph"][:, None])[:, 0], st)

        def beat(b):
            f = (b.kind == R.two[:, 0]) & b.al; w = (b.kind == R.two[:, 1]) & b.al; c["f"] += f.float(); c["w"] += w.float(); c["ph"] = c["ph"] ^ (f | w).long()

        RC.roll(None, R, act=act, beat=beat)
        print(f"script: {nm} | alive at end {float(R.alive.float().mean()):.2f} | touches a life: left kind {float(c['f'].mean()):.2f}, right kind {float(c['w'].mean()):.2f} | stores at end {float(R.store[R.alive].mean()) if R.alive.any() else 0:.2f} / {float(R.store2[R.alive].mean()) if R.alive.any() else 0:.2f}", flush=True)
