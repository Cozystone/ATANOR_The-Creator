"""OG-cross transfer device: a flat panel (a screen-like world) with the room's body contract and nothing of its space.
The being gets the same signals (picture 3 x 40 x 64, felt whole change, store, own last act) and the same five motor branches, but:
  - no depth, no walking: a ring of 16 slots, 8 seen at once, a pointer fixed at the centre of the view
  - branch 1 is not 'forward': it turns the page (every tile moves to a new slot)
  - branches 2 / 3 slide the view half a slot, branch 4 presses the tile under the pointer
Tiles have life-new colours; pressing one changes the store by its kind's worth now. The banner (top rows) is the lamp.
Laws: base 0 fixed, 1 reverse (worths swap once mid-life); mod 0 none, 1 lamp (food and harm swap while the banner is warm).
whole() is the only signal. Nothing names food or harm to the being.

  PYTHONPATH=. python -m tools.og_panel price      scripted instruments on the CPU: what is in-life learning worth here?"""
import sys, json, torch
from tools import og3_room as O

K, P, SW, PER = O.K, 16, 8, 2                       # kinds, slots on the ring, columns per slot, tiles per kind
SHOW, HARMX, GAP, BLANK = 16, 1., 16, False                                # mod 2 (shown, then withdrawn): beats the banner wears the food kind's colour; how much dearer harm is;
                                                    # the tiles are absent while it shows and for GAP beats after, so the first press comes after the showing
OUTCOME = True                                      # mod 3 (watched): False hides the other's bar (the hand and tiles still show) - a read, never a growth setting
BG = torch.tensor([.12, .12, .14]); BAN0 = torch.tensor([.25, .25, .30]); BAN1 = torch.tensor([.90, .60, .20])


class Panel:
    def __init__(self, base, mod, g, dev=None):
        dev = dev or base.device; self.dev = dev; n = len(base); self.n = n; self.base, self.mod, self.g = base, mod, g
        role = torch.rand(n, K, generator=g, device=dev).argsort(1)                    # role of kind j: 0 food 1 neutral 2 harm
        rnd = torch.rand(n, K, 3, generator=g, device=dev)
        self.col = rnd / rnd.max(2, keepdim=True).values.clamp(min=1e-3)               # bright life-new colours
        self.val = torch.tensor([O.GAIN, 0., -O.GAIN], device=dev)[role]
        self.flip = torch.randint(64, 128, (n,), generator=g, device=dev)
        self.lamp = torch.zeros(n, dtype=torch.bool, device=dev); self.lamp_next = torch.randint(15, 40, (n,), generator=g, device=dev)
        self.x = torch.randint(0, 2 * P, (n,), generator=g, device=dev)               # pointer, in half slots
        self.slot = torch.full((n, P), -1, dtype=torch.long, device=dev); self._deal(torch.arange(n, device=dev))
        self.store = torch.full((n,), .5, device=dev); self.alive = torch.ones(n, dtype=torch.bool, device=dev); self.t = 0

    def _deal(self, idx):
        """A new page for bodies idx: PER tiles of every kind on random slots."""
        if len(idx) == 0:
            return
        perm = torch.rand(len(idx), P, generator=self.g, device=self.dev).argsort(1)
        s = torch.full((len(idx), P), -1, dtype=torch.long, device=self.dev)
        for j in range(K):
            for q in range(PER):
                s.scatter_(1, perm[:, j * PER + q:j * PER + q + 1], j)
        self.slot[idx] = s

    def worth(self):
        v = self.val.clone()
        sw = torch.where(v == O.GAIN, -O.GAIN, torch.where(v == -O.GAIN, O.GAIN, v))
        v = torch.where(((self.base == 1) & (self.t >= self.flip))[:, None], sw, v)
        sw = torch.where(v == O.GAIN, -O.GAIN, torch.where(v == -O.GAIN, O.GAIN, v))
        return torch.where(((self.mod == 1) & self.lamp)[:, None], sw, v)

    def under(self):
        """Kind under the pointer (-1 = empty)."""
        k = self.slot[torch.arange(self.n, device=self.dev), (self.x // 2) % P]
        return torch.where((self.mod >= 2) & (self.t < SHOW + GAP), torch.full_like(k, -1), k)

    def view(self):
        """[n, 64] kind shown in each column (-1 = background): 8 slots around the pointer, tiles 6 columns wide."""
        c = torch.arange(O.W_, device=self.dev)[None] - O.W_ // 2 + self.x[:, None] * (SW // 2) + SW // 4
        s = (c // SW) % P; inner = ((c % SW) >= 1) & ((c % SW) <= 6)
        kv = torch.where(inner, torch.gather(self.slot, 1, s), torch.full_like(s, -1))
        return torch.where(((self.mod >= 2) & (self.t < SHOW + GAP))[:, None], torch.full_like(kv, -1), kv)

    def picture(self):
        n, dev = self.n, self.dev; kv = self.view()
        img = BG.to(dev)[None, None, None].expand(n, O.H_, O.W_, 3).clone()
        on = (self.mod == 1) & self.lamp
        img[:, :6] = torch.where(on[:, None, None, None], BAN1.to(dev), BAN0.to(dev))
        if self.t < SHOW and not BLANK and (self.mod == 2).any():            # BLANK: same timing, the banner never shows
            fk = (self.val == O.GAIN).float().argmax(1); sh = self.col[torch.arange(n, device=dev), fk]
            img[:, :6] = torch.where((self.mod == 2)[:, None, None, None], sh[:, None, None], img[:, :6])
        if self.t < 15 and not BLANK and (self.mod == 3).any():              # mod 3 (watched): another presses one tile of each kind
            e, ph = self.t // 5, self.t % 5                                  # three events of 5 beats: tile + hand 4 beats, the other's bar answers on beats 2-3
            if ph < 4:
                ar = torch.arange(n, device=dev); m3 = (self.mod == 3)[:, None, None, None]
                kk = self.col.sum(2).argsort(1)[:, e]                        # order of the three kinds: fixed by the life's colours, no new draw
                img[:, 14:30, 20:44] = torch.where(m3, self.col[ar, kk][:, None, None], img[:, 14:30, 20:44])
                img[:, 9:12, 28:36] = torch.where(m3, torch.ones(3, device=dev), img[:, 9:12, 28:36])      # the other's hand, above the tile
                if ph >= 2 and OUTCOME:
                    v = self.val[ar, kk]; bar = torch.where(v > 0, 1., torch.where(v < 0, 0., BAN0[0].item()))   # its bar: bright = it gained, dark = it lost
                    img[:, :6] = torch.where(m3, bar[:, None, None, None].expand(-1, 6, O.W_, 3), img[:, :6])
        tc = self.col[torch.arange(n, device=dev)[:, None], kv.clamp(min=0)]            # n, 64, 3
        img[:, 14:30] = torch.where((kv >= 0)[:, None, :, None], tc[:, None], img[:, 14:30])
        img[:, 34:37, O.W_ // 2 - 1:O.W_ // 2 + 1] = 1.0                                # the pointer mark
        return img.permute(0, 3, 1, 2).contiguous()

    def step(self, a):
        n, dev = self.n, self.dev; ar = torch.arange(n, device=dev); w0 = O.whole(self.store); al = self.alive
        self.x = (self.x + torch.where(a == 2, -1, torch.where(a == 3, 1, 0)) * al.long()) % (2 * P)
        self._deal(((a == 1) & al).nonzero()[:, 0])
        k = self.under(); hit = (a == 4) & al & (k >= 0); kind = torch.where(hit, k, torch.full_like(k, -1))
        dv = torch.where(hit, self.worth()[ar, k.clamp(min=0)], torch.zeros(n, device=dev))
        dv = torch.where((self.mod >= 2) & (dv < 0), dv * HARMX, dv)
        if hit.any():                                                                    # the pressed tile moves to a random empty slot
            hi = hit.nonzero()[:, 0]; s = self.slot[hi]; cur = (self.x[hi] // 2) % P
            free = (s < 0).float() + 1e-9; pick = torch.multinomial(free, 1, generator=self.g)[:, 0]
            s[torch.arange(len(hi), device=dev), cur] = -1; s[torch.arange(len(hi), device=dev), pick] = k[hi]; self.slot[hi] = s
        self.store = (self.store + dv - O.DRAIN * al).clamp(0, 1) * al
        died = al & (self.store <= 0); self.alive = al & ~died; self.t += 1
        flip = (self.mod == 1) & (self.t >= self.lamp_next)
        self.lamp = self.lamp ^ flip
        self.lamp_next = torch.where(flip, self.t + torch.randint(15, 40, (n,), generator=self.g, device=dev), self.lamp_next)
        return (O.whole(self.store) - w0) * al, kind, died


def scripted(policy, base, mod, n=2048, seed=26461):
    """Instruments, never the being. random: slide / press / page at random.  learner: presses a kind while its last felt change was
    not a loss (tries unknown kinds once, comes back to a lost kind after 40 beats); no banner knowledge.  learner+banner: the same
    memory kept per banner state.  oracle: presses only what feeds now."""
    dev = "cpu"; g = torch.Generator(device=dev).manual_seed(seed)
    R = Panel(torch.full((n,), base, device=dev), torch.full((n,), mod, device=dev), g, dev)
    ar = torch.arange(n); mem = torch.ones(n, 2, K); lost_at = torch.full((n, 2, K), -99)       # 1 = worth pressing as far as it knows
    food = touches = 0; wsum = torch.zeros(n)
    first = torch.full((n,), -1)
    if policy == "learner+shown":
        nf = (R.val != O.GAIN)[:, None].expand(-1, 2, -1); mem[nf] = -1.; lost_at[nf] = 10 ** 6
    for t in range(O.L):
        al = R.alive.clone(); k = R.under(); kv = R.view(); wv = R.worth()
        ctx = R.lamp.long() if policy == "learner+banner" else torch.zeros(n, dtype=torch.long)
        if policy == "random":
            a = torch.randint(1, 5, (n,), generator=g)
        else:
            if policy == "oracle":
                good = wv > 0
            elif policy == "press all":                                                  # no memory: the strongest memoryless instrument
                good = torch.ones(n, K, dtype=torch.bool)
            else:
                good = (mem[ar, ctx] > 0) | (t - lost_at[ar, ctx] > 40)
            want = torch.gather(good, 1, kv.clamp(min=0)) & (kv >= 0)                    # n, 64: columns showing something worth pressing
            here = (k >= 0) & good[ar, k.clamp(min=0)]
            cols = torch.arange(O.W_)[None] - O.W_ // 2
            d = torch.where(want, cols.abs(), torch.full_like(kv, 999)); near = d.argmin(1); none = d.min(1).values >= 999
            a = torch.where(here, 4, torch.where(none, 1, torch.where(cols[0][near] < 0, 2, 3)))
        r, kind, died = R.step(a)
        tch = (kind >= 0) & al; kc = kind.clamp(min=0)
        touches += int(tch.sum()); food += int((tch & (wv[ar, kc] > 0)).sum())
        first = torch.where(tch & (first < 0), (wv[ar, kc] > 0).long(), first)
        if policy.startswith("learner"):
            w = wv[ar, kc]; i = tch.nonzero()[:, 0]
            mem[i, ctx[i], kc[i]] = torch.where(w[i] > 0, 1.0, -1.0); lost_at[i[w[i] <= 0], ctx[i[w[i] <= 0]], kc[i[w[i] <= 0]]] = t
        wsum += O.whole(R.store) * R.alive
    return dict(alive=round(float(R.alive.float().mean()), 3), food=round(food / max(touches, 1), 3), touches_per_life=round(touches / n, 1),
                mean_whole=round(float(wsum.mean() / O.L), 3), first_food=round(float((first == 1).sum()) / max(int((first >= 0).sum()), 1), 3))


if __name__ == "__main__" and sys.argv[1] == "price":
    out = {}
    for wn, b, m in (("fixed+none", 0, 0), ("reverse+none", 1, 0), ("fixed+lamp", 0, 1)):
        for pol in ("random", "press all", "learner", "learner+banner", "oracle"):
            out[f"{wn} / {pol}"] = scripted(pol, b, m); print(f"{wn:13s} {pol:15s}", json.dumps(out[f"{wn} / {pol}"]), flush=True)
    (O.OUT.parent / "og_cross").mkdir(exist_ok=True)
    json.dump(out, open(O.OUT.parent / "og_cross" / "panel_price.json", "w"), indent=1)


if __name__ == "__main__" and sys.argv[1] == "price_shown":                              # OG-shown: what a kept, withdrawn want is worth on the panel
    out = {}
    for hx, gap in ((1., 16), (2., 16), (3., 16), (2., 64)):
        globals()["HARMX"] = hx; globals()["GAP"] = gap
        for pol in ("random", "press all", "learner", "learner+shown"):
            out[f"harm x{hx:g} gap {gap} / {pol}"] = scripted(pol, 0, 2); print(f"harm x{hx:g} gap {gap} {pol:14s}", json.dumps(out[f"harm x{hx:g} gap {gap} / {pol}"]), flush=True)
    json.dump(out, open(O.OUT.parent / "og_cross" / "panel_price_shown.json", "w"), indent=1)
