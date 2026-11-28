"""The situated gesture candidate (WORLD_A_PROTOCOL.md SC2; scene 2 of the three scenes). One question, asked at a re-choice beat:
"in a situation like this, after I made this gesture, what became of my wholeness?" - Astra's movement candidate with a cue.
Per body (nothing of another body enters unless share=True, a diagnostic). The only reward is the change of the body's own wholeness.
A cue is a small integer handed in by the body's senses (which side something stands on, how near); with one cue it is the cue-less
organ. A late outcome is tied to earlier gestures by a fading trace; the value of a cue (V) lets "what this led to" count before the
insides change. No rule about where to turn is in here."""
import torch
import torch.nn.functional as F


class CueChain:
    def __init__(self, combos, n, cues, dev, gamma=0.95, lam=0.9, lr=0.1, need=3.0, share=False):
        codes = torch.as_tensor(combos, device=dev).long()
        self.groups = torch.cat([F.one_hot(c).float() for c in codes.T], 1)             # [M gestures, K components]
        self.n, self.C, self.K, self.dev = n, cues, self.groups.shape[1], dev; self.g, self.lam, self.lr, self.need = gamma, lam, lr, need
        m = 1 if share else n; self.share = share
        self.A = torch.zeros(m, cues, self.K, device=dev)                               # what a component brought, in a cue (beyond the cue's own value)
        self.V = torch.zeros(m, cues, device=dev)                                       # what a cue is worth
        self.N = torch.zeros(m, cues, self.K, device=dev)                               # how often it has done this here
        self.e = torch.zeros(n, cues, self.K, device=dev); self.ev = torch.zeros(n, cues, device=dev)
        self.changed = 0; self.opportunities = 0

    def _b(self):
        return torch.zeros(self.n, dtype=torch.long, device=self.dev) if self.share else torch.arange(self.n, device=self.dev)

    @torch.no_grad()
    def propose(self, cue, pick, due, allowed=None):
        b = self._b(); sc = self.A[b, cue] @ self.groups.T                               # [n, M] the gesture's worth here = the sum of its components'
        ok = ((self.N[b, cue] < self.need).float() @ self.groups.T) == 0                 # every component of the gesture tried here often enough
        if allowed is not None:
            ok = ok & (allowed if allowed.dim() == 2 else allowed[None])
        best = sc.masked_fill(~ok, -1e9).argmax(1)
        better = sc.gather(1, best[:, None])[:, 0] > sc.gather(1, pick[:, None])[:, 0] + 1e-6
        switch = due & better & ok.gather(1, best[:, None])[:, 0]
        self.changed += int(switch.sum()); self.opportunities += int(due.sum())
        return torch.where(switch, best, pick)

    @torch.no_grad()
    def record(self, cue, act, r, cue2, cut):
        """cue: the situation in which `act` was made; r: change of wholeness over the beat; cue2: the situation after; cut: the life or trial ended."""
        b = self._b(); ar = torch.arange(self.n, device=self.dev); live = (~cut).float()
        delta = r + self.g * self.V[b, cue2] * live - self.V[b, cue]
        self.e *= self.g * self.lam; self.ev *= self.g * self.lam
        self.e[ar, cue] += self.groups[act]; self.ev[ar, cue] += 1.0
        self.N.index_put_((b, cue), self.groups[act], accumulate=True)
        if self.share:
            self.A[0] += self.lr * (delta[:, None, None] * self.e).mean(0); self.V[0] += self.lr * (delta[:, None] * self.ev).mean(0)
        else:
            self.A += self.lr * delta[:, None, None] * self.e; self.V += self.lr * delta[:, None] * self.ev
        self.e[cut] = 0; self.ev[cut] = 0

    def state(self):
        return dict(A=self.A.cpu(), V=self.V.cpu(), N=self.N.cpu())
