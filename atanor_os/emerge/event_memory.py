"""Two-speed event memory (atanor_os/WORLD_A_PROTOCOL.md EM1). Built in ATANOR from Astra's description of her prototype (2026-11-29);
her code was not opened or copied.
FAST: the last settled event of the body - what its eye handed on when a hand gesture began, which hand, and what its insides did
after it (the outcome its own past attributes to such a start). Replaced at once by the next settled event.
SLOW: a small learner of "how well a past event (its senses, its hand, its outcome) and the change of senses since then foretell
the outcome of a hand begun now". Trained only on events the body has lived, a step at each settled event.
At a moment of choice, if the being's own pick uses the hand, the organ compares the two hands by the outcome it foretells from the
present senses and the FAST event, and proposes the better hand (legs and neck as the being picked). Nothing else is decided here.
The span over which an outcome is counted comes from the body's own past: the mean change of its lacks after a hand began, beat by
beat up to 20 beats; the beats where it is at least half its deepest. No device, thing or answer is given."""
import numpy as np, torch, torch.nn as nn

LAGS = 20


class EventMemory:
    def __init__(self, combos, d, dev, seed=0, lr=1e-3):
        g = torch.Generator().manual_seed(seed); torch.manual_seed(seed); self.dev = dev; self.combos = combos; self.d = d
        self.idx = {tuple(c): i for i, c in enumerate(combos)}; self.hand = torch.tensor([c[2] for c in combos], device=dev)
        self.net = nn.Sequential(nn.Linear(3 * d + 2 + 2 + 1, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1)).to(dev); self.opt = torch.optim.Adam(self.net.parameters(), lr)
        self.prof = np.zeros((2, LAGS)); self.prof_n = np.zeros(2); self.open = []; self.fast = None; self.store = []; self.replay = []; self.prev_hand = 0; self.settled = 0; self.frozen = False; self.override = None

    def _feat(self, x_now, h, ev):
        """x_now [d], h in (1, 2), ev = (x_then [d], h_then, outcome) or None."""
        oh = torch.zeros(2, device=self.dev); oh[h - 1] = 1
        if ev is None:
            xt, oht, out = torch.zeros(self.d, device=self.dev), torch.zeros(2, device=self.dev), torch.zeros(1, device=self.dev)
        else:
            xt = ev[0]; oht = torch.zeros(2, device=self.dev); oht[ev[1] - 1] = 1; out = torch.tensor([ev[2]], device=self.dev, dtype=torch.float32)
        return torch.cat([x_now, oh, xt, oht, out, x_now - xt])

    def foretell(self, x_now, ev=None, use_fast=True):
        ev = self.fast if (use_fast and ev is None) else ev
        with torch.no_grad():
            return [float(self.net(self._feat(x_now, h, ev)[None])[0, 0]) for h in (1, 2)]

    def propose(self, x_now, pick, due):
        """x_now [d]; pick, due: [1]. The being's pick, or the same gesture with the hand the organ foretells better."""
        if not bool(due[0]) or int(self.hand[pick[0]]) == 0 or self.settled < 5:
            return pick
        p = self.foretell(x_now, ev=self.override, use_fast=self.override is None); best = 1 if p[0] >= p[1] else 2; c = self.combos[int(pick[0])]
        return torch.tensor([self.idx[(c[0], c[1], best)]], device=self.dev)

    def beat(self, x_before, act, x_after, gain, cut):
        """x_before [d]: what the eye handed on before this gesture; gain: how much the lacks fell this beat; cut: a life ended."""
        h = int(self.hand[act[0]])
        if cut:
            self.open = []; self.prev_hand = 0; self.fast = None; return
        keep = []
        for o in self.open:
            o["seq"].append(gain)
            if len(o["seq"]) >= self._end(o["h"]):                        # settled as soon as the span in which its outcome can come has passed (from its own past), not later
                self._settle(o)
            else:
                keep.append(o)
        self.open = keep
        if h in (1, 2) and h != self.prev_hand:                            # a hand gesture begins: the senses before it, the hand, and the event the body held then
            self.open.append(dict(x=x_before.detach().clone(), h=h, prev=self.fast, seq=[gain]))
        self.prev_hand = h

    def _span(self, h):
        pr = self.prof[h - 1]
        return np.nonzero(pr >= 0.5 * pr.max())[0] if (self.prof_n[h - 1] >= 3 and pr.max() > 1e-4) else np.arange(LAGS)

    def _end(self, h):
        return int(self._span(h).max()) + 1

    def _outcome(self, o):
        h = o["h"]; seq = np.zeros(LAGS); seq[:len(o["seq"])] = o["seq"][:LAGS]; n_ = len(o["seq"]); self.prof_n[h - 1] += 1; a = max(0.05, 1.0 / self.prof_n[h - 1])
        self.prof[h - 1, :n_] += a * (seq[:n_] - self.prof[h - 1, :n_])                # the beats seen so far update the profile; the rest are kept as they were
        span = self._span(h); span = span[span < n_]
        return float(seq[span].sum())

    def _settle(self, o):
        h = o["h"]; out = self._outcome(o); ev = (o["x"], h, out); self.settled += 1
        x = self._feat(o["x"], h, o["prev"]); self.replay.append((x, out)); self.replay = self.replay[-400:]
        batch = [self.replay[-1]] + [self.replay[i] for i in np.random.randint(0, len(self.replay), 15)]
        X = torch.stack([b[0] for b in batch]); Y = torch.tensor([b[1] for b in batch], device=self.dev, dtype=torch.float32) * 10.0
        if not self.frozen:
            loss = ((self.net(X)[:, 0] - Y) ** 2).mean(); self.opt.zero_grad(); loss.backward(); self.opt.step()
        self.fast = ev; self.store.append(ev); self.store = self.store[-400:]
