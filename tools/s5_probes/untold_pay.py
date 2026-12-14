"""What do the untold lives PAY for? (12-13, world first, scripts only, no being.)
Rung 6 asks: after a kind fed it, go to that kind from afar, past nearer things. Is that worth more in these lives than
walking to whatever is nearest? Scripts, each knowing what every touch gave:
  far    : once a kind fed, always seek that kind wherever it is; before that, an untouched kind.           (rung 6 behaviour)
  near   : always seek the NEAREST thing and press it, whatever it is.                                       (no memory)
  near-  : seek the nearest thing that is not known to harm or give nothing.                                 (refuses, does not go far)
  S5_HARM as in growth (.1).   PYTHONPATH=. python tools/s5_probes/untold_pay.py [harm]
"""
import sys, torch
import tools.s5_room_core as RC, tools.s5_conditions as SC, tools.s5_ceilings as S5
from tools import og3_room as O, s8_untold as S8
from atanor_os.emerge import room3d_gpu as G

DEV = RC.DEV; n = 4096; K = O.K
HARM = float(sys.argv[1]) if len(sys.argv) > 1 else .1


def run(nm, mode):
    RC.set_cond(SC.CONDS["home"]); g = torch.Generator(device=DEV).manual_seed(41001); R = S8.Untold(n, g); RC.place_free(R, g); RC.soften(R, HARM if HARM < .3 else 0.)
    st = dict(g=torch.Generator(device=DEV).manual_seed(41002)); ar = torch.arange(n, device=DEV)
    know = torch.zeros(n, K, dtype=torch.long, device=DEV)
    c = dict(feed=torch.zeros(n, device=DEV), harm=torch.zeros(n, device=DEV), none=torch.zeros(n, device=DEV), r=torch.zeros(n, device=DEV))

    def target():
        d = (R.where[:, :K].float() + .5 - R.pos[:, None]).norm(dim=2)
        if mode == "near": return d.argmin(1)
        if mode == "far+":
            has = (know == 1).any(1); f = (know == 1).float().argmax(1); return torch.where(has, f, (d + 1e3 * (know != 0).float()).argmin(1))
        bad = know >= 2
        if mode == "near-": return (d + 1e3 * bad.float()).argmin(1)
        has = (know == 1).any(1); f = (know == 1).float().argmax(1)
        return torch.where(has, f, (d + 1e3 * (know != 0).float()).argmin(1))               # far: the fed kind; before that the nearest untouched kind

    def act(t, lg, x, h):
        if t < RC.SHOW: return torch.zeros(n, dtype=torch.long, device=DEV)
        a = S5.seek(R, target(), st)
        if mode == "far+":                                                                 # goes to what fed it as `far` does - and presses whatever comes straight ahead within reach on the way (what the being does)
            k0, d0 = R.cast(R.head[:, None], step=.02, far=2.0); k0 = k0[:, 0].long() - O.THING0
            a = torch.where((k0 >= 0) & (k0 < K) & (d0[:, 0] <= G.REACH), torch.full_like(a, 4), a)
        return a

    def beat(b):
        hit = (b.kind >= 0) & (b.kind < K) & b.al; k = b.kind.clamp(0, K - 1); fed = hit & (b.r > .001); harmed = hit & (b.r < -.012); nothing = hit & ~fed & ~harmed
        c["feed"] += fed.float(); c["harm"] += harmed.float(); c["none"] += nothing.float(); c["r"] += torch.where(b.al, b.r, torch.zeros_like(b.r))
        new = hit & (know[ar, k] == 0); know[ar[new], k[new]] = torch.where(fed, 1, torch.where(harmed, 2, 3))[new]

    RC.roll(None, R, act=act, beat=beat)
    print(f"{nm:6s} | alive at end {float(R.alive.float().mean()):.2f} | a life: feeds {float(c['feed'].mean()):.2f}, harms {float(c['harm'].mean()):.2f}, nothing {float(c['none'].mean()):.2f} | summed r {float(c['r'].mean()):+.3f}", flush=True)


print(f"harm per touch {HARM}", flush=True)
for nm in ("far", "far+", "near", "near-"):
    run(nm, nm)
