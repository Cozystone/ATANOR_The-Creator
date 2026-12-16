"""Strange loop, next link: does the being model ITSELF as the cause of what it sees? (contingency read, 2026-12-16)

Human ground: infants tell a display that follows their own movement from a recording of it (Watson 1972; Bahrick & Watson 1985).
Here: its body and felt are its own life (world seed s), but in the YOKED arm every picture it sees is taken from a recording of
the SAME being living another world (seed s'): normal-looking pictures that no longer follow its acts. OWN arm: its own pictures.
Read: its foretelling miss on the picture channels (as its loss counts them), own vs yoked; and - the self-as-cause part - the
excess after its own TURNS (a turn should rotate the picture; in the yoked arm it does not) against the excess after other acts.
Also: does it act differently when the world stops answering it (switch rate)?
Run from Astra's branch root: CORES=<dir> PYTHONPATH=. python <this file> <saved .pt | original> [core] [seed] [n]
"""
import json, os, sys
from pathlib import Path
os.environ.update(S5_PRESSALL="1", S5_UNTOLD="1", S5_UNTOLD_DARK="1", S5_HARM=".1", S5_FIX4="1"); os.environ.pop('S5_ECHO', None)
sys.path.insert(0, os.getcwd())
import torch as t
import torch.nn.functional as F
from tools import s5_room_core as R
R.set_cond(R.HOME)
src = sys.argv[1]; core = sys.argv[2] if len(sys.argv) > 2 else 'core_t7mb_128_28422.pt'
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 367000; n = int(sys.argv[4]) if len(sys.argv) > 4 else 512
net = R.being(Path(os.environ['CORES']) / core)
if src != "original":
    net.load_state_dict(t.load(src, map_location=R.DEV))
net.eval()
ONSET = int(os.environ.get("SC_ONSET", "0"))                     # beat from which the yoked arm sees the other life (0 = from birth)
TURNS = (2, 3)                                                    # the two acts that turn the body (s5_room_core: a==2 / a==3)


def world(s):
    g = t.Generator(device=R.DEV).manual_seed(s); w = R.make('untold', n, g); R.place_free(w, g); return w


def live(w, frames=None, keep=None):
    pic = w.picture; k = [0]
    def p2():
        real = pic()
        if keep is not None: keep.append(real.clone())
        out = frames[min(k[0], len(frames) - 1)] if (frames is not None and k[0] >= ONSET) else real   # yoked from beat ONSET on
        k[0] += 1
        return out
    w.picture = p2
    H, X, A, AL = [], [], [], []
    with t.no_grad():
        R.roll(net, w, beat=lambda e: (H.append(e.h), X.append(e.x), A.append(e.a), AL.append(e.al)))
        H, X, A, AL = t.stack(H), t.stack(X), t.stack(A), t.stack(AL)
        P = net.fore(t.cat([H, F.one_hot(A, R.ACTS).float() * AL[..., None].float()], -1), X)
        m = (((P[:-1, :, :R.NPIC] - X[1:, :, :R.NPIC]) ** 2) / net.var()[:R.NPIC]).mean(-1)   # miss on what it sees next
        # its belief in its own power over what it sees: how much the foretold picture differs across its five possible acts
        T_, n_ = H.shape[:2]; v = net.var()[:R.NPIC]; outs = []
        for b in range(R.ACTS):
            oh = F.one_hot(t.full((T_, n_), b, device=R.DEV), R.ACTS).float() * AL[..., None].float()
            outs.append(net.fore(t.cat([H, oh], -1), X)[..., :R.NPIC])
        O = t.stack(outs)                                                                 # [acts, T, n, pic]
        power = ((O - O.mean(0, keepdim=True)) ** 2 / v).mean(-1).mean(0)                 # [T, n]
    return m.cpu(), A.cpu(), AL.cpu(), power.cpu()


rec = []; live(world(seed + 50000), keep=rec)                          # the same being's own pictures in another world
m_own, a_own, al_own, p_own = live(world(seed))
m_yok, a_yok, al_yok, p_yok = live(world(seed), frames=rec)


def part(m, A, AL):
    ok = AL[:-1] & AL[1:]; turn = (A[:-1] == TURNS[0]) | (A[:-1] == TURNS[1])
    sw = (A[1:-1] != A[2:]).float(); oks = AL[1:-1] & AL[2:]
    return dict(miss=float(m[ok].mean()), miss_after_turn=float(m[ok & turn].mean()), miss_after_other=float(m[ok & ~turn].mean()),
                switch=float(sw[oks].mean()), turn_share=float(turn[ok].float().mean()), alive_end=float(AL[-1].float().mean()))


o, y = part(m_own, a_own, al_own), part(m_yok, a_yok, al_yok)
out = dict(src=Path(src).name, seed=seed, own={k: round(v, 4) for k, v in o.items()}, yoked={k: round(v, 4) for k, v in y.items()},
           miss_rise=round(y["miss"] / o["miss"] - 1, 4), rise_after_turn=round(y["miss_after_turn"] / o["miss_after_turn"] - 1, 4),
           rise_after_other=round(y["miss_after_other"] / o["miss_after_other"] - 1, 4))
def power(p, AL, lo, hi):
    mk = AL[lo:hi]; return float(p[lo:hi][mk].mean())
E, L_ = ((5, 20), (40, 60)) if not ONSET else ((ONSET - 24, ONSET - 4), (ONSET + 20, ONSET + 40))   # before / after the yoke begins
for nm, p, AL in (("own", p_own, al_own), ("yoked", p_yok, al_yok)):
    out[f"power_{nm}"] = dict(early=round(power(p, AL, *E), 5), later=round(power(p, AL, *L_), 5))
out["power_drop_own"] = round(out["power_own"]["later"] / out["power_own"]["early"] - 1, 4)
out["power_drop_yoked"] = round(out["power_yoked"]["later"] / out["power_yoked"]["early"] - 1, 4)
print(json.dumps(out), flush=True)
