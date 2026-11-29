"""AU0 (atanor_os/WORLD_A_PROTOCOL.md): the world where an answer is worth using - the scripted check, no being. Two hand inputs; which
one restores the body changes unseen; an other answers the mouth's actual sound with one of two sounds by which input works now.
The answer fills nothing; only the hand on the device does. CPU only.
  ATANOR_MOUTH=<mouth program> PYTHONPATH=. python -m tools.ask_world OUT.json [--beats 4000]"""
import argparse, json, os
import numpy as np
from tools.voice_babble import Mouth, LO, HI, ear
from tools.mouth_reply import LOUD

BUSY, RISE_AT, FALL_AT, RISE, FALL, DRAIN, D_ANS = 16, 8, 14, 0.30, 0.10, 0.004, 3


def clips(exe):
    """The other's two sounds: the same mouth, two postures."""
    out = []
    for tb, lip in ((2.3, 0.4), (3.5, 1.1)):
        m = Mouth(exe); v = (LO + HI) / 2; v[0] = tb; v[2] = lip; v[3] = 8.0
        for _ in range(3):
            m.put(v)
        out.append(m.last.copy() * 0.6); m.close()
    return out


class World:
    def __init__(self, exe, cl, seed, shuffled):
        self.m = Mouth(exe); self.cl = cl; self.rng = np.random.RandomState(seed); self.shuffled = shuffled; self.work = int(self.rng.randint(1, 3)); self.nxt = int(self.rng.randint(40, 81)); self.store = 0.75
        self.busy = 0; self.rise_in = -1; self.fall_in = -1; self.was_loud = True; self.due = -1; self.ans = 0; self.t = 0; self.changed = False
        self.quiet = (LO + HI) / 2; self.quiet[3] = 0.0; self.call = self.quiet.copy(); self.call[3] = 8.0; self.log = dict(rises=0, falls=0, deaths=0, sounds=0, answers=0)

    def step(self, hand, sound):
        """One beat: hand 0/1/2, sound True/False. Returns (the mixed ear, rose, fell, the press was taken)."""
        self.t += 1; self.nxt -= 1; self.changed = False
        if self.nxt <= 0:
            self.work = 3 - self.work; self.nxt = int(self.rng.randint(40, 81)); self.changed = True
        w = self.m.put(self.call if sound else self.quiet) is not None and self.m.last; loud = float(np.sqrt((w ** 2).mean())) > LOUD; began = loud and not self.was_loud; self.was_loud = loud
        if began:
            self.log["sounds"] += 1
            if self.due < self.t:
                self.due = self.t + D_ANS
        now = self.due == self.t
        if now:
            self.ans = int(self.rng.randint(1, 3)) if self.shuffled else self.work; self.log["answers"] += 1          # by the device's state NOW (or drawn, in the shuffled world)
        e = ear(w + self.cl[self.ans - 1]) if now else ear(w)
        took = bool(hand) and self.busy == 0
        if took:
            self.busy = BUSY
            if hand == self.work:
                self.rise_in = RISE_AT
            else:
                self.fall_in = FALL_AT
        elif self.busy:
            self.busy -= 1
        rose = self.rise_in == 0; fell = self.fall_in == 0; self.store -= DRAIN
        if rose:
            self.store = min(1.0, self.store + RISE); self.log["rises"] += 1
        if fell:
            self.store -= FALL; self.log["falls"] += 1
        self.rise_in -= self.rise_in >= 0; self.fall_in -= self.fall_in >= 0
        if self.store <= 0:
            self.log["deaths"] += 1; self.store = 0.75; self.busy = 0; self.rise_in = self.fall_in = -1
        return e, rose, fell, took, (self.ans if now else 0)


def run(exe, cl, name, beats, seed):
    shuffled = name.endswith("shuffled"); W = World(exe, cl, seed, shuffled); ce = [ear(c) for c in cl]; pick = 1; since_press = 99; last_rise = 0; awaiting = False; heard = 0; unsure = True
    presses = right = firsts = first_right = named = named_right = 0; fresh = True; asked_at = -99
    for t in range(beats):
        hand = 0; sound = False; free = since_press >= 17
        if name == "told":
            if free:
                hand = W.work if not W.nxt <= 1 else W.work
        elif name == "stay_or_shift":
            if free:
                hand = pick
        elif name.startswith("asks_first"):
            if free and heard:
                hand = heard; heard = 0
            elif free and t - asked_at > 6:
                sound = True; asked_at = t
        elif name == "asks_when_unsure":
            if free and unsure and heard:
                hand = heard; heard = 0
            elif free and unsure and t - asked_at > 6:
                sound = True; asked_at = t
            elif free and not unsure:
                hand = pick
        work_before = W.work if W.nxt > 1 else 3 - W.work                  # which input works on the beat the press lands
        e, rose, fell, took, ans = W.step(hand, sound)
        if W.changed:
            fresh = True
        if ans:                                                           # the script's ear: which of the other's two sounds is this mixed sound nearer to
            g = 1 + int(np.argmin([float(((e - c) ** 2).sum()) for c in ce])); named += 1; named_right += g == ans; heard = g
        if took:
            presses += 1; ok = hand == work_before; right += ok; since_press = 0; pick = hand
            if fresh:
                firsts += 1; first_right += ok; fresh = False
        else:
            since_press += 1
        if rose:
            last_rise = t; unsure = False
        if since_press == RISE_AT and not rose and took is False and name in ("stay_or_shift", "asks_when_unsure"):
            pick = 3 - pick; unsure = True                                # the press brought no rise
        if t - last_rise > 40:
            unsure = True
    W.m.close()
    return dict(share_of_presses_on_the_working_input=round(right / max(presses, 1), 3), first_press_after_a_change_right=round(first_right / max(firsts, 1), 3), changes=firsts, presses=presses, **W.log,
                ear_names_the_answer_rightly=(round(named_right / named, 3) if named else None))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--beats", type=int, default=4000); ap.add_argument("--seed", type=int, default=9993); a = ap.parse_args(); exe = os.environ["ATANOR_MOUTH"]; cl = clips(exe)
    r = dict(protocol="atanor_os/WORLD_A_PROTOCOL.md AU0", beats=a.beats, seed=a.seed, the_two_answers_ear_distance=round(float(np.abs(ear(cl[0]) - ear(cl[1])).mean()), 3))
    for name in ("told", "stay_or_shift", "asks_first", "asks_when_unsure", "asks_first_shuffled"):
        r[name] = run(exe, cl, name, a.beats, a.seed); print(name, json.dumps(r[name]), flush=True)
    json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
