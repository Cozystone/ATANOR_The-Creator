"""Run any probe on a saved being with its FAST SHARE switched on at read time (12-14, a read; no growth).
The fast share (R1, 12-12): within a life, what it foretells as the felt of each act is corrected at once by how wrong it
just was, in states like this one (no gradient, empty at birth, its rate set by the size of the surprise against its usual
miss). It needs no growing, so a being that never had it can be read with it.
  PYTHONPATH=. python tools/s5_probes/with_fast.py tools/s5_probes/rung7_all.py core_x.pt [...]     (env switches as the probe)
"""
import sys, runpy
import tools.s5_room_core as RC

_being = RC.being


def being(path):
    n = _being(path); n.fs.fill_(1.); return n


RC.being = being
probe = sys.argv[1]; sys.argv = [probe] + sys.argv[2:]
runpy.run_path(probe, run_name="__main__")
