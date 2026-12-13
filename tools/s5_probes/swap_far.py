"""Which part swings within the round of lives? (12-13, a read.) Two files of one being a few updates apart: A and B.
Reads rungs 5 and 6 (rung56.py as it is) on two hybrids:
  core_farB_on_A : A's state and foretelling, B's far head (what it foretells beyond the next beat for each act)
  core_farA_on_B : B's state and foretelling, A's far head
  PYTHONPATH=. python tools/s5_probes/swap_far.py core_A.pt core_B.pt      (the env switches as rung56.py)
"""
import sys, runpy
import tools.s5_room_core as RC

A, B = sys.argv[1], sys.argv[2]
_being = RC.being


def being(path):
    if path == "core_farB_on_A.pt":
        n, m = _being(A), _being(B)
    elif path == "core_farA_on_B.pt":
        n, m = _being(B), _being(A)
    else:
        return _being(path)
    n.far.load_state_dict(m.far.state_dict())
    return n


RC.being = being
sys.argv = ["rung56.py", "core_farB_on_A.pt", "core_farA_on_B.pt"]
runpy.run_path("tools/s5_probes/rung56.py", run_name="__main__")
