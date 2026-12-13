"""Run any probe in another condition of the room (12-14; a read). The probes set the home condition by name; this puts the
named condition in its place for the run (room size, field of view, turn per act, drain - tools/s5_conditions.py).
HELD_between and HELD_beyond were never in growth.
  PYTHONPATH=. python tools/s5_probes/in_cond.py HELD_beyond tools/s5_probes/rung56.py core_x.pt [...]     (env switches as the probe)
"""
import sys, runpy
import tools.s5_conditions as SC

cond, probe = sys.argv[1], sys.argv[2]
SC.CONDS["home"] = SC.CONDS[cond]
import math, tools.s5_ceilings as S5
S5.TOL = math.radians(SC.CONDS[cond]["turn"] / 2)                       # the leader of the led probes turns by this room's own turn
print(f"condition {cond}: {SC.CONDS[cond]}", flush=True)
sys.argv = [probe] + sys.argv[3:]
runpy.run_path(probe, run_name="__main__")
