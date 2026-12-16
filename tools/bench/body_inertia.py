"""A body with turning inertia (2026-12-16; from the founder's viewer remarks and Gemini's note): env INERTIA=k (decay, e.g. .5).
A turn act no longer jumps the head 30 deg at once: it adds to an angular velocity that decays by `k` each beat, and the head turns
by that velocity. One turn act -> 15 deg, then 7.5, 3.75 ... (30 in all); turning on in one direction settles at 30 deg a beat; a turn
the other way cancels the velocity first (back-and-forth no longer jumps). Physics of the body, no rule about what to do.
Applied once, by class patch of the room's step (before any world is made). Nothing in the being changes."""
import os

DECAY = float(os.environ.get("INERTIA", "0"))


def apply(R, O, C):
    if not DECAY or getattr(R, "_inertia_applied", False):
        return
    R._inertia_applied = True
    step0 = O.Room.step

    def step(self, a):
        h0 = self.head.clone(); out = step0(self, a)
        import math, torch
        d = (self.head - h0 + math.pi) % (2 * math.pi) - math.pi                         # the jump the act would have made
        w = getattr(self, "omega", torch.zeros_like(d))
        w = DECAY * w + (1 - DECAY) * d
        self.omega = w; self.head = (h0 + w) % (2 * math.pi)
        return out
    O.Room.step = step
