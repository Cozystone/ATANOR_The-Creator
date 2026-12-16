"""Finer time for the room world (founder 2026-12-16: "it lives a slide show"). env FINE=2 -> every beat is half as long:
beat 0.1 s, a turn 15 deg (via the world condition `turn`, already varied in growth), a forward step half as far, the store drains
half as fast per beat, a life has twice the beats (384) and the dark start twice the beats; the peer walks half as far per beat and
stays twice the beats. The body's speeds in real time are unchanged. Applied by import (before any world is made).
Nothing in the being changes."""
import os

FINE = int(os.environ.get("FINE", "1"))


def apply(R, O, C):
    if FINE == 1 or getattr(R, "_fine_applied", False):
        return
    R._fine_applied = True
    O.L = R.L = 192 * FINE
    C.SHOW = R.SHOW = C.SHOW * FINE
    R.HOME = dict(R.HOME, turn=30 / FINE, drain=R.HOME["drain"] / FINE)
    R.set_cond(R.HOME)
    step0 = O.Room.step
    if getattr(O.Room.step, "_fine", False):
        return

    def step(self, a):
        p0 = self.pos.clone(); out = step0(self, a)
        self.pos = p0 + (self.pos - p0) / FINE          # the same path, a FINE-th of it per beat
        return out
    step._fine = True
    O.Room.step = step
