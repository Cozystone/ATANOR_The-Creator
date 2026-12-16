"""Is "surprise turns it" useful for living? (causal read, 2026-12-16)

Rounds push world (env PUSH_ROUNDS=1, PUSH_STING as grown). Three arms on the same lives:
  free      - its own choice (argmax) every beat
  block_sur - on beats right after its own foretelling missed in its top quarter (threshold from the free arm), it must repeat
              its last act (its turn after surprise is taken away)
  block_rnd - the same number of repeats forced on beats drawn at random (control for "any forced repeat costs")
Measured: meals per life (felt > 0 beats), deaths, key-first in rounds 2+ (different-colour lives).
Useful if block_sur costs more than block_rnd. Diagnostic only.
Run from Astra's branch root: CORES=<dir> PYTHONPATH=. PUSH_ROUNDS=1 PUSH_STING=.3 python <this file> <saved .pt|original> [core] [seed] [n]
"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import push_mainline_read as P
t, R = P.t, P.R
F = t.nn.functional
os.environ.pop('S5_ECHO', None)
src = sys.argv[1]; core = sys.argv[2] if len(sys.argv) > 2 else 'core_t7mb_128_28422.pt'
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 362000; n = int(sys.argv[4]) if len(sys.argv) > 4 else 512
net = R.being(Path(os.environ['CORES']) / core)
if src != "original":
    net.load_state_dict(t.load(src, map_location=R.DEV))
net.eval()


HOME = os.environ.get("USE_WORLD") == "home"   # home world: what feeds changes once in EVERY life, at a beat in 64-128 (staying on the old one starves)


def make(s):
    if not HOME:
        return P.push_world(s, n)
    gg = t.Generator(device=R.DEV).manual_seed(s); w = R.make('untold', n, gg); R.place_free(w, gg)
    w.turn = t.randint(64, 128, (n,), generator=gg, device=R.DEV)
    return w, None


def run(s, mode, thr=None, rate=None, dthr=None):
    r, key = make(s); st = dict(hp=None, xp=None, ap=None, forced=0, beats=0)
    g = t.Generator(device=R.DEV).manual_seed(s + 7)
    misses = []; dxs = []; log = []; rl = []; fl = []

    def act(tt, lg, x, h):
        a = lg.argmax(1)
        if st['hp'] is not None:
            oh = F.one_hot(st['ap'], R.ACTS).float()
            was = net.fore(t.cat([st['hp'], oh], 1), st['xp'])
            m = (((was - x) ** 2) / net.var()).mean(-1)
            dx = (((x - st['xp']) ** 2) / net.var()).mean(-1)                                   # how much the scene changed
            misses.append(m.cpu()); dxs.append(dx.cpu())
            calm = dx <= dthr if dthr is not None else t.ones(n, dtype=t.bool, device=R.DEV)
            alive = r.alive
            if mode == "block_sur":
                f = (m > thr) & alive & calm
            elif mode == "block_rnd":
                f = (t.rand(n, generator=g, device=R.DEV) < rate) & alive & calm
            else:
                f = t.zeros(n, dtype=t.bool, device=R.DEV)
            a = t.where(f, st['ap'], a); st['forced'] += int(f.sum()); st['beats'] += int(alive.sum()); st['calm'] = st.get('calm', 0) + int((calm & alive).sum())
        st['hp'], st['xp'], st['ap'] = h.detach(), x.detach(), a
        return a
    with t.no_grad():
        R.roll(net, r, act=act, beat=lambda e: (log.append((e.kind.clone(), e.al.clone())), rl.append(r.rnd_act.clone() if not HOME else e.al.long()), fl.append(e.felt.clone())), beats=None if HOME else R.L - R.SHOW)
    kd = t.stack([k for k, _ in log], 1).cpu(); al = t.stack([x for _, x in log], 1).cpu(); FL = t.stack(fl, 1).cpu()
    if HOME:
        T = FL.shape[1]; after = t.arange(T)[None] >= r.turn.cpu()[:, None]
        row = dict(diff_key_first=None, alike_key_first=None, meals_after_change=round(float(((FL > 0) & after).float().sum(1).mean()), 3))
        hit = (FL > 0) & after; first = t.where(hit.any(1), hit.float().argmax(1), t.full((n,), T)) - r.turn.cpu().clamp(max=T)
        reached = r.turn.cpu() < T
        row.update(found_new=round(float(hit.any(1)[reached].float().mean()), 4), latency_median=float(first[reached & hit.any(1)].float().median()) if (reached & hit.any(1)).any() else None)
    else:
        row = P.read_rounds(kd, al, t.stack(rl, 1).cpu(), key.cpu(), r.la.cpu())
    row.update(meals=round(float((FL > 0).float().sum(1).mean()), 3), alive_end=round(float(r.alive.float().mean()), 4),
               forced_share=round(st['forced'] / max(st['beats'], 1), 4))
    row['forced_calm'] = st['forced'] / max(st.get('calm', 0), 1)
    return row, t.cat(misses), t.cat(dxs)


out = dict(src=Path(src).name)
for s in (seed, seed + 1):
    free, ms, ds = run(s, "free")
    CALM = os.environ.get("USE_CALM") == "1"   # block only where the scene changed little (the marker's own beats); random blocks drawn among those same beats
    dthr = float(t.quantile(ds[ds > 0][:200000], .5)) if CALM else None
    sel = (ds <= dthr) if CALM else t.ones_like(ms, dtype=t.bool)
    thr = float(t.quantile(ms[(ms > 0) & sel][:200000], .75))
    bs, _, _ = run(s, "block_sur", thr=thr, dthr=dthr)
    share_calm = float(((ms > thr) & sel & (ms > 0)).float().sum() / ((ms > 0) & sel).float().sum().clamp(min=1))
    rate = (bs['forced_calm'] if os.environ.get("USE_MATCH") == "1" else share_calm) if CALM else bs['forced_share']   # USE_MATCH: random blocks at the share of calm beats block_sur actually forced (its own run, not the free run)
    br, _, _ = run(s, "block_rnd", rate=rate, dthr=dthr)
    out[s] = {k: {kk: v[kk] for kk in (("meals", "meals_after_change", "found_new", "latency_median", "alive_end", "forced_share") if HOME else ("meals", "alive_end", "diff_key_first", "alike_key_first", "forced_share"))} for k, v in (("free", free), ("block_sur", bs), ("block_rnd", br))}
print(json.dumps(out), flush=True)
