"""XP2 (atanor_os/WORLD_A_PROTOCOL.md): one memory rule, beside the record and not inside it. The long record ("this hand restored me")
is kept as it is. What is updated is how far that relation is trusted NOW: when the body has felt its hand take hold of the device
and what followed such a hold before makes it expect recovery within a span of beats, the end of that span settles one expectation -
it came, or it did not - and the trust in that hand moves toward that outcome. Applied only when the record is read for a choice:
the hand's lead over resting the hand is scaled by its trust. Nothing here says which hand to take; the chooser is untouched."""
import numpy as np, torch

ALPHA, THETA, LAGS = 1.0 / 3.0, 0.05, 20


class Trust:
    def __init__(self, n):
        self.n = n; self.tr = np.ones((n, 2)); self.P = np.zeros((n, 2, LAGS + 1)); self.Pn = np.zeros((n, 2)); self.trace = [[] for _ in range(n)]; self.pend = [[None, None] for _ in range(n)]
        self.settled = np.zeros((n, 2, 2), int)                           # judge-side count only: [body, hand, came / did not]

    def beat(self, t, feel, hand, dsum, cut):
        """feel: the touch at the hand this beat; hand: the hand gesture made; dsum: the change of the body's lacks this beat (both, summed); cut: a life ended."""
        for i in range(self.n):
            if cut[i]:
                self.trace[i] = []; self.pend[i] = [None, None]; continue
            keep = []
            for tr_ in self.trace[i]:                                      # what followed each hold, beat by beat: the body's own past results after the felt cue
                tr_[2].append(dsum[i])
                if len(tr_[2]) == LAGS:
                    h = tr_[0]; self.Pn[i, h] += 1; a = max(0.1, 1.0 / self.Pn[i, h]); self.P[i, h, 1:] += a * (np.array(tr_[2]) - self.P[i, h, 1:])
                else:
                    keep.append(tr_)
            self.trace[i] = keep
            for h in (0, 1):
                p = self.pend[i][h]
                if p is not None:
                    lag = t - p["t0"]
                    if lag in p["lags"]:
                        p["acc"] += dsum[i]
                    if lag >= p["end"]:                                    # the span in which it could still come is over: one expectation is settled, once
                        came = p["acc"] <= 0.5 * p["E"]; self.tr[i, h] += ALPHA * (float(came) - self.tr[i, h]); self.settled[i, h, 0 if came else 1] += 1; self.pend[i][h] = None
            if abs(feel[i] - 0.5) < 0.01 and hand[i] in (1, 2):           # the hand took hold (the give felt at the skin)
                h = int(hand[i]) - 1; self.trace[i].append([h, t, []])
                if self.Pn[i, h] >= 3 and self.pend[i][h] is None:
                    prof = self.P[i, h, 1:]; m = prof.min()
                    if m < 0:
                        lags = np.nonzero(prof <= 0.5 * m)[0] + 1; E = float(prof[lags - 1].sum())
                        if E < -THETA:                                     # only where recovery was expected enough is there a chance for the expectation to miss
                            self.pend[i][h] = dict(t0=t, lags=set(int(v) for v in lags), end=int(lags.max()), E=E, acc=0.0)

    def read(self, i, q, fn):
        """Run fn() with body i's record read under its present trust: each hand's lead over resting the hand scaled by the trust in that hand. The record itself is restored after."""
        G = q.groups.shape[1]; rest, hs = G - 3, (G - 2, G - 1); keep = q.total[:, [hs[0], hs[1]], :].clone(); cnt = q.count.clamp_min(1); mean_rest = q.total[:, rest, :] / cnt[:, rest, None]
        for k, g in enumerate(hs):
            mean_h = q.total[:, g, :] / cnt[:, g, None]; q.total[:, g, :] = (mean_rest + float(self.tr[i, k]) * (mean_h - mean_rest)) * cnt[:, g, None]
        try:
            return fn()
        finally:
            q.total[:, [hs[0], hs[1]], :] = keep
