"""READ AID (no learning): a copy of a being whose outcome-reading far head is still being grown (fo = .5: it acts by the old,
name-reading head), set to ACT by the new head (fo = 1). Nothing else is touched. The copy is written beside it with `sw` after
its tag, so the usual reads (far_price.py, ask_need.py, s5_conditions.py) show how it would live if it changed judges now.
  PYTHONPATH=. python tools/s5_probes/swap_judge.py core_x_128_1.pt [...]"""
import sys, torch
from pathlib import Path
import tools.s5_room_core as RC

for core in sys.argv[1:]:
    p = Path(core); p = p if p.exists() else RC.OUT / core; sd = torch.load(p, map_location="cpu")
    assert any(k.startswith("far2.") for k in sd), "no outcome-reading head in this being"
    assert float(sd["fo"]) == .5, f"it is not in warm-up (fo = {float(sd['fo'])})"
    sd["fo"] = torch.tensor(1.); parts = p.name.split("_"); parts[1] = parts[1] + "sw"; q = p.with_name("_".join(parts)); torch.save(sd, q); print(q.name, flush=True)
