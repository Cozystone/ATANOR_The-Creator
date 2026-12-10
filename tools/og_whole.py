"""OG-whole (registered in OUTER_LOOP_THEORY.md): one being that holds the ordered job AND what the colleague could do.
Growing the ordered job alone erased asking and the swapped-turns correction (read after OG-turns-2nd). Here the same growth,
but every second update is a colleague life (untold or told, turns unchanged or swapped) - the being's old life lived beside
the new one. Nothing else changes.
  PYTHONPATH=. python -m tools.og_whole [--updates 1500] [--seed 26701]"""
import json, time, argparse, torch
from tools import og3_room as O
from tools import og_carry as C
from tools import og_ask as A
from tools import og_turns as T
from tools import og_colleague as K

N, EVAL = 256, 250
OUT = C.OUT


def colleague(net, n=512):
    row = {}
    for nm, told in (("untold", False), ("told", True)):
        A.COST, A.ANSWER = K.COST, True; R = K.Life(n, torch.Generator(device=O.DEV).manual_seed(K.SEED + 1), told)
        kinds, alive, worth = [], [], []; K.run(net, R, 0, O.L, *K.zero(net, n), kinds, alive, worth); own = K.first(R, kinds, alive, n); sw = R.perm[:, 2] == 3
        row[nm] = dict(asked=round(float(R.asked.float().mean()), 3), alive_unchanged=round(float(R.alive[~sw].float().mean()), 3),
                       alive_swapped=round(float(R.alive[sw].float().mean()), 3), first_own=round(float(own.float().mean()), 3))
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--updates", type=int, default=1500); ap.add_argument("--seed", type=int, default=26701)
    ap.add_argument("--stop", type=int, default=750); ap.add_argument("--src", default=str(OUT / "being_colleague_26631.pt"))
    a = ap.parse_args(); assert not 7701 <= a.seed <= 7712
    torch.manual_seed(a.seed); g = torch.Generator(device=O.DEV).manual_seed(a.seed)
    net = K.load(a.src); opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    log = open(OUT / f"whole_{a.seed}.jsonl", "w"); t0 = time.time()
    for u in range(a.updates + 1):
        if u % EVAL == 0:
            net.eval(); row = dict(update=u, minutes=round((time.time() - t0) / 60, 1), turns=T.cells(net), colleague=colleague(net)); net.train()
            log.write(json.dumps(row) + "\n"); log.flush(); s = row["turns"]["shown"]; c = row["colleague"]
            print(u, row["minutes"], "due", s["due_share"], "first", s["first_due"], "blank", row["turns"]["blank"]["first_due"], "second", s["second_due"],
                  "afterbreak", s["first_after_break_due"], "lost", row["turns"]["lost_at_break"]["first_after_break_due"], "| untold asked", c["untold"]["asked"],
                  "told asked", c["told"]["asked"], "alive sw", c["untold"]["alive_swapped"], "unch", c["untold"]["alive_unchanged"], flush=True)
        if u == a.updates or (u == a.stop and (row["turns"]["shown"]["due_share"] < .5 or row["colleague"]["untold"]["asked"] < .5)):   # registered stop rule
            break
        if u % 2 == 0:
            C.BLANK = False; R = T.Turns(N, g)
        else:
            A.COST, A.ANSWER = K.COST, True; R = K.Life(N, g)
        O.life(net, R, learn=True, opt=opt)
    torch.save(net.state_dict(), OUT / f"being_whole_{a.seed}.pt")
