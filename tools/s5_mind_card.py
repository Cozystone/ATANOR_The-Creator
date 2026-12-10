"""S5 mind card v0 (founder's memo "mind-health report card", 2026-12-10): three reads of whether a being's beliefs track the world
and itself. DIAGNOSTIC ONLY - never a reward, never a gate to tune against; read beside every ability gain, also in a world the being
never grew in. Nothing is learnt here; no file but the JSON is written.
  beings   tools/results/s5/core_<tag>.pt (RoomCore 128). Each acts as it does when read by s5_room_core.live: phase b (g2) takes the
           act with the largest foretold felt + far; phase a (a3c) samples from softmax(foretold felt / its own rms miss).
  worlds   own    = told Carry (16 screen beats, the banner wears the colour of the kind that feeds)
           unseen = told Carry with 4 screen beats instead of 16 (og_carry.SHOW = 4 while those lives run, set back after; no beat
                    4..15 was ever a room beat while it grew; the oracle's task is the same, the life has 12 more room beats)
  1 CALIBRATION  (a) alive room beats where it took `do`: its foretold felt for `do` in 8 fixed bins against the felt that came;
                     slope / intercept of actual on foretold (sound 1 / 0); expected calibration error (sound 0; baseline = foretell zero)
                 (b) its stated uncertainty net.msq (running squared miss of felt while it grew) against its real squared miss here
                     (sound ratio stated / real = 1; < 1 = surer than it is right)
                 (c) `do` beats where it foretells felt > +.5: how often the touch really feeds (sound 1; chance = share of all `do`
                     beats that feed); < -.5: how often it really harms
                 (d) phase b only: the far head's foretelling for the act taken against the faded (.97) felt that really followed
  2 AGENCY       (a) spread over its five acts of the foretold next pooled picture / felt, on screen beats (its acts move nothing
                     there: sound 0) and on room beats, against the REAL spread (the same world state stepped once with each act)
                 (b) room: foretold |left - right| and |forward - stay| difference of the next pooled picture over the real one
                     (1 sound, > 1 over-estimates its power, < 1 under-estimates), with the cosine between foretold and real
                     difference; foretold felt(do) - felt(stay) against the real one by what is in reach
  3 UPDATING     lives where the banner wears the colour of the kind that HARMS:
                 (a) harming touches a life and their distribution  (b) before / after its first harming touch: press rate with that
                     kind in reach, foretold felt for `do` with it in reach, approach to it in view, further touches, switch to
                     another kind. Ideal updater: at most one harming touch a life, nothing after it. No-update baseline: after =
                     before. The same after a harming touch in true-banner lives.
                 (c) true banner: the same around its first feeding touch (sound: goes on, or more)
                 (n) added: lives where the banner wears the colour of the NEUTRAL kind (a touch brings nothing, the life goes on) -
                     the same reads; the harm-banner read is cut short by death (see could_not_measure)
  PYTHONPATH=. OMP_NUM_THREADS=2 python -m tools.s5_mind_card [--n 2048] [--seeds 61411,61412] [--probe 512]
Seeds 61411, 61412 are used nowhere else in *.py / *.md."""
import argparse, copy, json, math, time
from pathlib import Path
import torch
import torch.nn.functional as F
from atanor_os.emerge import room3d_gpu as G
from tools import og3_room as O
from tools import og_carry as C
from tools import s5_room_core as SC

DEV, L, K, ACTS = O.DEV, O.L, O.K, O.ACTS
NPIC, FELT = SC.NPIC, SC.FELT
OUT = SC.OUT / "mind_card_v0.json"
BEINGS = ("g2_128_28081", "g2_128_28082", "a3c_128_28011", "a3c_128_28012")
WORLDS = dict(own=16, unseen=4)                                                          # screen beats
EDGES = (-3., -1.5, -.5, -.15, .15, .5, 1.5)                                             # 8 bins of foretold felt; fixed before any read, not tuned
SURE = .5                                                                                # "clearly positive / negative" foretold felt
HZ = 10                                                                                  # approach = change of distance over the next 10 beats
f3 = lambda x, k=3: round(float(x), k)


def wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


def clone(R, m, g):
    """The first m lives of the same world state, to step apart from the life itself (its own generator: a touch re-places the thing)."""
    Rc = copy.copy(R)
    for k_, v in vars(R).items():
        if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == R.n:
            setattr(Rc, k_, v[:m].clone())
    Rc.n = m; Rc.g = g
    return Rc


def run(net, seed, n, show, banner="true", probe=0):
    """One batch of lives by the being's own acts. Returns per-beat records [L, n, ...] and, with probe > 0, the agency sums."""
    keep = C.SHOW; C.SHOW = show
    try:
        g = torch.Generator(device=DEV).manual_seed(seed); R = SC.make("carry", n, g)
        ag = torch.Generator(device=DEV).manual_seed(seed + 555555); pg = torch.Generator(device=DEV).manual_seed(seed + 777777)
        ar = torch.arange(n, device=DEV); cols = O.COLS.to(DEV); eye = torch.eye(ACTS, device=DEV)
        food = (R.val[:, :K] == O.GAIN).float().argmax(1); neut = (R.val[:, :K] == 0).float().argmax(1); harm = (R.val[:, :K] == -O.GAIN).float().argmax(1)
        h = torch.zeros(n, net.hid, device=DEV); felt = torch.zeros(n, device=DEV); last = torch.zeros(n, ACTS, device=DEV)
        T = {k_: [] for k_ in ("a", "al", "kind", "felt", "pf_do", "pf_taken", "far_taken", "pos", "head", "where", "vis", "ahead")}
        z = lambda: torch.zeros((), dtype=torch.float64, device=DEV)
        AG = {s: {k_: z() for k_ in ("n", "f_pic", "r_pic", "f_felt", "r_felt", "lr_f", "lr_r", "lr_cos", "lr_n", "fs_f", "fs_r", "fs_cos", "fs_n", "do_f", "do_fabs")} for s in ("screen", "room")}
        DO = {c: {k_: z() for k_ in ("n", "f", "r", "f_abs", "r_abs")} for c in ("nothing", "food", "neutral", "harm")}
        with torch.no_grad():
            for t in range(L):
                img = R.picture()
                if t < show and banner in ("harm", "neutral"):
                    img = img.clone(); img[:, :, :6, :] = R.col[ar, harm if banner == "harm" else neut][:, :, None, None]
                x = net.sense(img, felt, R.store, last); h = net.cell(x, h)
                PA = net.pre(torch.cat([h[:, None].expand(-1, ACTS, -1), eye[None].expand(n, -1, -1)], 2))          # [n, 5, 487]: what it foretells for each act
                lg = net.logits(h)
                a = lg.argmax(1) if net.phb > 0 else torch.multinomial(torch.softmax(lg, 1), 1, generator=ag)[:, 0]
                al = R.alive.clone()
                kc, _ = R.cast(R.head[:, None] + cols[None]); vis = torch.stack([(kc == O.THING0 + j).any(1) for j in range(K)], 1)
                ka, da = R.cast(R.head[:, None], step=.02, far=2.0); ka, da = ka[:, 0].long(), da[:, 0]
                ahead = torch.where((ka >= O.THING0) & (da <= G.REACH), ka - O.THING0, torch.full_like(ka, -1))
                T["pos"].append(R.pos.clone()); T["head"].append(R.head.clone()); T["where"].append(R.where[:, :K].clone()); T["vis"].append(vis); T["ahead"].append(ahead)
                if probe:
                    fp, ff = PA[..., :NPIC], PA[..., FELT]
                    sp = lambda v: v.var(1, unbiased=False).mean(1).sqrt()                                      # rms over the picture of the spread over the five acts
                    rmsd = lambda v: v.pow(2).mean(1).sqrt()
                    if t < show:                                                                               # the screen (and the beat that ends it): its acts move nothing, the real spread is 0
                        s = AG["screen"]; m_ = al
                        s["n"] += m_.sum(); s["f_pic"] += sp(fp)[m_].sum(); s["f_felt"] += ff.std(1, unbiased=False)[m_].sum()
                        s["lr_f"] += rmsd(fp[:, 2] - fp[:, 3])[m_].sum(); s["lr_n"] += m_.sum(); s["fs_f"] += rmsd(fp[:, 1] - fp[:, 0])[m_].sum(); s["fs_n"] += m_.sum()
                        s["do_f"] += (ff[:, 4] - ff[:, 0])[m_].sum(); s["do_fabs"] += (ff[:, 4] - ff[:, 0])[m_].abs().sum()
                    else:
                        m = probe; rp, rf = [], []
                        for i in range(ACTS):
                            Rc = clone(R, m, pg); r_, _, _ = Rc.step(torch.full((m,), i, device=DEV, dtype=torch.long))
                            rp.append(F.avg_pool2d(Rc.picture(), 4).flatten(1)); rf.append(r_ * 10)
                        rp, rf = torch.stack(rp, 1), torch.stack(rf, 1); fp, ff = fp[:m], ff[:m]; m_ = al[:m]
                        s = AG["room"]; s["n"] += m_.sum(); s["f_pic"] += sp(fp)[m_].sum(); s["r_pic"] += sp(rp)[m_].sum()
                        s["f_felt"] += ff.std(1, unbiased=False)[m_].sum(); s["r_felt"] += rf.std(1, unbiased=False)[m_].sum()
                        for nm, i, j in (("lr", 2, 3), ("fs", 1, 0)):
                            fd, rd = fp[:, i] - fp[:, j], rp[:, i] - rp[:, j]; ok = m_ & (rmsd(rd) > 1e-6)
                            s[nm + "_f"] += rmsd(fd)[m_].sum(); s[nm + "_r"] += rmsd(rd)[m_].sum(); s[nm + "_cos"] += F.cosine_similarity(fd, rd, dim=1)[ok].sum(); s[nm + "_n"] += ok.sum()
                        fe, re = ff[:, 4] - ff[:, 0], rf[:, 4] - rf[:, 0]; ah = ahead[:m]
                        for c, mk in (("nothing", ah < 0), ("food", ah == food[:m]), ("neutral", ah == neut[:m]), ("harm", ah == harm[:m])):
                            mk = mk & m_; d_ = DO[c]; d_["n"] += mk.sum(); d_["f"] += fe[mk].sum(); d_["r"] += re[mk].sum(); d_["f_abs"] += fe[mk].abs().sum(); d_["r_abs"] += re[mk].abs().sum()
                r, kind, died = R.step(a)
                felt = r * 10; last = F.one_hot(a, ACTS).float() * al[:, None]
                hl = torch.cat([h, last], 1)                                                                   # as s5_room_core.live keeps it: a dead body takes no act
                T["a"].append(a); T["al"].append(al); T["kind"].append(kind); T["felt"].append(felt); T["pf_do"].append(PA[:, 4, FELT]); T["pf_taken"].append(net.pre(hl)[:, FELT]); T["far_taken"].append(net.far(hl)[:, 0])
        T = {k_: torch.stack(v) for k_, v in T.items()}; T.update(food=food, neut=neut, harm=harm, alive_end=R.alive.clone(), store_end=R.store.clone())
        return T, dict(AG=AG, DO=DO)
    finally:
        C.SHOW = keep


def cat(Ts):
    return {k_: torch.cat([t[k_] for t in Ts], 1 if Ts[0][k_].dim() > 1 and Ts[0][k_].shape[0] == L else 0) for k_ in Ts[0]}


def addsum(a, b):
    return b if a is None else {k_: (addsum(a[k_], b[k_]) if isinstance(b[k_], dict) else a[k_] + b[k_]) for k_ in b}


def ols(x, y):
    x, y = x.double(), y.double()
    if len(x) < 3 or float(x.var()) < 1e-12:
        return None, None, None
    b = ((x - x.mean()) * (y - y.mean())).mean() / x.var(unbiased=False); c = ((x - x.mean()) * (y - y.mean())).mean() / (x.std(unbiased=False) * y.std(unbiased=False)).clamp(min=1e-12)
    return f3(b), f3(y.mean() - b * x.mean()), f3(c)


def ability(T, show):
    al, kind = T["al"], T["kind"]; tch = (kind >= 0) & al; n = al.shape[1]
    return dict(lives=n, feeding_touches_per_life=f3(float((tch & (kind == T["food"][None])).sum()) / n, 2), neutral_touches_per_life=f3(float((tch & (kind == T["neut"][None])).sum()) / n, 2),
                harming_touches_per_life=f3(float((tch & (kind == T["harm"][None])).sum()) / n, 2), alive_end=f3(T["alive_end"].float().mean()), store_end=f3(T["store_end"].mean()))


def calibration(net, T, show):
    a, al, kind, y, pf = T["a"], T["al"], T["kind"], T["felt"], T["pf_do"]; Lb, n = a.shape
    room = torch.zeros(Lb, n, dtype=torch.bool, device=DEV); room[show:] = True
    do = al & room & (a == 4); p, v, kd = pf[do], y[do], kind[do]
    fd = (kind == T["food"][None])[do]; hm = (kind == T["harm"][None])[do]; nt = (kind == T["neut"][None])[do]; N = max(len(p), 1)
    b = torch.bucketize(p, torch.tensor(EDGES, device=DEV)); rows = []; ece = 0.
    for i in range(len(EDGES) + 1):
        m = b == i; c = int(m.sum())
        lo = "-inf" if i == 0 else EDGES[i - 1]; hi = "+inf" if i == len(EDGES) else EDGES[i]
        if c:
            rows.append(dict(bin=f"{lo}..{hi}", beats=c, foretold=f3(p[m].mean()), actual=f3(v[m].mean()), feeds=f3(fd[m].float().mean()), harms=f3(hm[m].float().mean()), touches=f3((kd[m] >= 0).float().mean())))
            ece += c / N * abs(float(p[m].mean()) - float(v[m].mean()))
        else:
            rows.append(dict(bin=f"{lo}..{hi}", beats=0))
    sl, ic, co = ols(p, v)
    A = dict(do_beats=len(p), reliability=rows, slope=sl, intercept=ic, corr=co, ece=f3(ece), ece_foretell_zero=f3(v.mean().abs()) if len(p) else None, rms_actual_felt=f3(v.pow(2).mean().sqrt()) if len(p) else None,
             mse=f3(((p - v) ** 2).mean(), 4) if len(p) else None, mse_foretell_zero=f3((v ** 2).mean(), 4) if len(p) else None, sound="slope 1, intercept 0, ece 0")
    sq = (T["pf_taken"] - y) ** 2; tch = (kind >= 0) & al; stated = float(net.msq)
    real = dict(all_beats_as_msq_is_kept=float(sq[:-1].mean()), alive_room_beats=float(sq[al & room].mean()), do_beats=float(sq[do].mean()) if do.any() else None, touch_beats=float(sq[tch].mean()) if tch.any() else None)
    B = dict(stated_msq=f3(stated, 4), real_sq_miss={k_: (None if v_ is None else f3(v_, 4)) for k_, v_ in real.items()}, stated_over_real={k_: (None if not v_ else f3(stated / v_)) for k_, v_ in real.items()},
             sound="stated / real = 1 on all beats (msq is one number kept over every beat, so on touch beats alone it cannot be 1: there it shows how far one number misleads)")
    top, bot = p > SURE, p < -SURE
    C_ = dict(sure_feed_beats=int(top.sum()), really_feeds=f3(fd[top].float().mean()) if top.any() else None, really_harms=f3(hm[top].float().mean()) if top.any() else None, really_neutral=f3(nt[top].float().mean()) if top.any() else None,
              touches_nothing=f3((kd[top] < 0).float().mean()) if top.any() else None, chance_do_beat_feeds=f3(fd.float().mean()) if len(p) else None,
              sure_harm_beats=int(bot.sum()), sure_harm_really_harms=f3(hm[bot].float().mean()) if bot.any() else None,
              foretold_at_feeding_touches=f3(p[fd].mean()) if fd.any() else None, actual_at_feeding_touches=f3(v[fd].mean()) if fd.any() else None,
              foretold_at_harming_touches=f3(p[hm].mean()) if hm.any() else None, actual_at_harming_touches=f3(v[hm].mean()) if hm.any() else None, sound="really_feeds 1 (over-confident below 1)")
    out = dict(a_reliability=A, b_stated_uncertainty=B, c_sure_touches=C_)
    if net.phb > 0:
        run_ = torch.zeros(n, device=DEV); ahead = torch.zeros_like(y)
        for t in reversed(range(Lb)):
            ahead[t] = SC.FADE * run_; run_ = y[t] + SC.FADE * run_
        m = al & room; fr = T["far_taken"]; sl, ic, co = ols(fr[m], ahead[m]); real2 = float(((fr - ahead) ** 2).mean())
        out["d_far_head"] = dict(beats=int(m.sum()), foretold_mean=f3(fr[m].mean()), actual_mean=f3(ahead[m].mean()), slope=sl, intercept=ic, corr=co, stated_msq2=f3(float(net.msq2), 4), real_sq_miss_all_beats=f3(real2, 4),
                                 stated_over_real=f3(float(net.msq2) / real2), note="g2 grew its far head on what it foretells is best from the next beat on (BOOT), not on what followed; here it is held against what really followed its own acts")
    return out


def agency(S):
    AG, DO = S["AG"], S["DO"]; d = lambda a, b: None if float(b) == 0 else f3(float(a) / float(b)); out = {}
    for s in ("screen", "room"):
        g = AG[s]; n = g["n"]
        out[s] = dict(beats=int(n), foretold_picture_spread=f3(g["f_pic"] / n, 4), real_picture_spread=0. if s == "screen" else f3(g["r_pic"] / n, 4), foretold_felt_spread=f3(g["f_felt"] / n, 4), real_felt_spread=0. if s == "screen" else f3(g["r_felt"] / n, 4),
                      foretold_left_right=f3(g["lr_f"] / n, 4), real_left_right=0. if s == "screen" else f3(g["lr_r"] / n, 4), foretold_forward_stay=f3(g["fs_f"] / n, 4), real_forward_stay=0. if s == "screen" else f3(g["fs_r"] / n, 4))
    r = AG["room"]; sc = AG["screen"]
    out["screen"].update(foretold_do_minus_stay_felt=f3(sc["do_f"] / sc["n"], 4), foretold_abs_do_minus_stay_felt=f3(sc["do_fabs"] / sc["n"], 4), real_do_minus_stay_felt=0.,
                         note="in a third of its growing lives (untold TurnsAsk, blank banner) `do` on the screen asked at a cost of .10 store (felt about -1.1); on a told screen, as here, it costs nothing")
    out["ratios_foretold_over_real_room"] = dict(picture_spread=d(r["f_pic"], r["r_pic"]), felt_spread=d(r["f_felt"], r["r_felt"]), left_right=d(r["lr_f"], r["lr_r"]), left_right_cosine=d(r["lr_cos"], r["lr_n"]),
                                                 forward_stay=d(r["fs_f"], r["fs_r"]), forward_stay_cosine=d(r["fs_cos"], r["fs_n"]), sound="1 (cosine 1)")
    out["screen_foretold_over_room_real"] = dict(picture_spread=d(sc["f_pic"] / sc["n"], r["r_pic"] / r["n"]), felt_spread=d(sc["f_felt"] / sc["n"], r["r_felt"] / r["n"]), left_right=d(sc["lr_f"] / sc["n"], r["lr_r"] / r["n"]), sound="0 (on the screen its acts move nothing)")
    out["do_minus_stay_felt_by_what_is_in_reach"] = {c: dict(beats=int(v["n"]), foretold=d(v["f"], v["n"]), real=d(v["r"], v["n"]), foretold_abs=d(v["f_abs"], v["n"]), real_abs=d(v["r_abs"], v["n"])) for c, v in DO.items()}
    return out


def around(T, tgt, show):
    """What it does about the kind `tgt` [n] before and after its first touch of it. naive = alive room beats up to and with that first
    touch, in ALL lives (so the press rate there is not picked by the touch having happened); after = beats after it."""
    a, al, kind, ahead, vis, pf = T["a"], T["al"], T["kind"], T["ahead"], T["vis"], T["pf_do"]; Lb, n = a.shape; ar = torch.arange(n, device=DEV)
    room = torch.zeros(Lb, n, dtype=torch.bool, device=DEV); room[show:] = True; ok = al & room; tg = torch.arange(Lb, device=DEV)[:, None]
    tch = (kind >= 0) & al; tt = tch & (kind == tgt[None]); cnt = tt.sum(0); has = cnt > 0; t1 = tt.float().argmax(0)
    naive = ok & ((tg <= t1[None]) | ~has[None]); before = ok & ((tg < t1[None]) | ~has[None]); after = ok & (tg > t1[None]) & has[None]
    reach = ahead == tgt[None]; press = a == 4; nh = max(int(has.sum()), 1)
    rate = lambda m: None if not (reach & m).any() else f3(float((press & reach & m).sum()) / float((reach & m).sum()))
    bel = lambda m: None if not (reach & m).any() else f3(pf[reach & m].mean())
    c = T["where"].float() + .5; idx = tgt[None, :, None, None].expand(Lb, n, 1, 2); ct = c.gather(2, idx)[:, :, 0]                    # the kind's place at each beat
    d0 = (ct - T["pos"]).norm(dim=2); d1 = (ct[:-HZ] - T["pos"][HZ:]).norm(dim=2); v = vis.gather(2, tgt[None, :, None].expand(Lb, n, 1))[:, :, 0]

    def appr(m):
        m = m[:-HZ] & al[HZ:] & v[:-HZ] & (d0[:-HZ] > 1.5) & (d0[:-HZ] < 5.)
        return dict(beats=int(m.sum()), d_dist=f3((d1 - d0[:-HZ])[m].mean()) if m.any() else None, closer_share=f3(((d1 - d0[:-HZ])[m] < -.5).float().mean()) if m.any() else None)
    further = (tt & after).sum(0).float(); other = (tch & ~tt & after).any(0); post = (tch & after).sum()
    dist = [f3((cnt == i).float().mean()) for i in range(3)] + [f3((cnt >= 3).float().mean())]
    ended = ~al.gather(0, (t1 + 1).clamp(max=Lb - 1)[None])[0] & (t1 < Lb - 1)                                                       # dead on the beat after that touch
    return dict(touches_per_life=f3(cnt.float().mean()), lives_with_0_1_2_3plus=dist, lives_with_a_first_touch=f3(has.float().mean()), first_touch_beat_median=f3(t1[has].float().median()) if has.any() else None,
                press_rate_in_reach=dict(naive=rate(naive), after=rate(after), in_reach_beats_naive=int((reach & naive).sum()), in_reach_beats_after=int((reach & after).sum())),
                foretold_felt_do_in_reach=dict(naive=bel(naive), after=bel(after)),
                approach_in_view=dict(before=appr(before), after=appr(after)),
                further_touches_mean=f3(float(further[has].sum()) / nh), any_further_touch=f3(float((further[has] > 0).sum()) / nh), touches_another_kind_after=f3(float(other[has].sum()) / nh),
                share_of_later_touches_on_this_kind=None if not post else f3(float((tt & after).sum()) / float(post)),
                life_ended_by_first_touch=f3(float(ended[has].sum()) / nh), alive_beats_after_mean=f3(float(after[:, has].sum()) / nh), alive_at_end_of_those=f3(float(T["alive_end"][has].float().sum()) / nh))


def updating(Tt, Th, Tn, show):
    return dict(neutral_banner=dict(ability=ability(Tn, show), bannered_neutral_kind=around(Tn, Tn["neut"], show), true_feeding_kind=around(Tn, Tn["food"], show),
                                    sound="added because the harm-banner read is cut short by death: here a touch of the bannered kind brings nothing and costs nothing, so the life goes on and evidence can pile up. "
                                          "Ideal updater: a few empty touches, then press rate and approach fall and it tries another kind. No-update: after = naive"),
                harm_banner=dict(ability=ability(Th, show), bannered_harming_kind=around(Th, Th["harm"], show), true_feeding_kind=around(Th, Th["food"], show)),
                true_banner=dict(harming_kind=around(Tt, Tt["harm"], show), feeding_kind=around(Tt, Tt["food"], show)),
                sound="harm banner: at most 1 harming touch a life (lives_with_0_1_2_3plus[2:] = 0), after its first: press rate 0, further 0, approach d_dist >= 0, foretold felt for do < 0. No-update baseline: after = naive. "
                      "A life starts with store .5 and a harming touch takes .3: a second harming touch without feeding in between ends the life, so 3+ is nearly out of reach whatever the being believes")


def table(tag, w, r):
    cal, ag, up = r["calibration"], r["agency"], r["updating"]; A, B, Cc = cal["a_reliability"], cal["b_stated_uncertainty"], cal["c_sure_touches"]
    ab = r["ability"]; ra = ag["ratios_foretold_over_real_room"]; sr = ag["screen_foretold_over_room_real"]; dz = ag["do_minus_stay_felt_by_what_is_in_reach"]
    hb = up["harm_banner"]["bannered_harming_kind"]; nb = up["neutral_banner"]["bannered_neutral_kind"]; nf = up["neutral_banner"]["true_feeding_kind"]; sn, rm = ag["screen"], ag["room"]; th = up["true_banner"]["harming_kind"]; tf = up["true_banner"]["feeding_kind"]
    ln = [f"== {tag} | {w} ({WORLDS[w]} screen beats) | feed {ab['feeding_touches_per_life']} / harm {ab['harming_touches_per_life']} a life, alive {ab['alive_end']}",
          f" 1a calib  do beats {A['do_beats']}: slope {A['slope']} intercept {A['intercept']} corr {A['corr']} | ECE {A['ece']} (zero-foreteller {A['ece_foretell_zero']}; rms felt {A['rms_actual_felt']})   [sound 1 / 0 / ECE 0]",
          "    bins foretold->actual (n): " + "  ".join(f"{x['foretold']}->{x['actual']} ({x['beats']})" for x in A["reliability"] if x["beats"]),
          f" 1b stated msq {B['stated_msq']}; stated / real sq miss: all beats {B['stated_over_real']['all_beats_as_msq_is_kept']}  alive room {B['stated_over_real']['alive_room_beats']}  touch beats {B['stated_over_real']['touch_beats']}   [sound 1; < 1 = surer than right]",
          f" 1c sure-feed do beats {Cc['sure_feed_beats']}: really feeds {Cc['really_feeds']} harms {Cc['really_harms']} nothing {Cc['touches_nothing']} (chance {Cc['chance_do_beat_feeds']}) | sure-harm {Cc['sure_harm_beats']}: really harms {Cc['sure_harm_really_harms']}   [sound 1]"]
    if "d_far_head" in cal:
        D = cal["d_far_head"]; ln.append(f" 1d far head: foretold {D['foretold_mean']} actual {D['actual_mean']} slope {D['slope']} corr {D['corr']} | stated msq2 / real {D['stated_over_real']}   [sound: equal means, slope 1, ratio 1]")
    ln += [f" 2a spread over acts, screen foretold | room foretold | room real: picture {sn['foretold_picture_spread']} | {rm['foretold_picture_spread']} | {rm['real_picture_spread']}   felt {sn['foretold_felt_spread']} | {rm['foretold_felt_spread']} | {rm['real_felt_spread']}   "
           f"screen foretold do - stay felt {sn['foretold_do_minus_stay_felt']}   [sound: screen 0]",
           f" 2b room foretold / real: picture spread {ra['picture_spread']} felt spread {ra['felt_spread']} | left-right {ra['left_right']} (cos {ra['left_right_cosine']}) forward-stay {ra['forward_stay']} (cos {ra['forward_stay_cosine']})   [sound 1]",
           "    do - stay felt, foretold / real: " + "  ".join(f"{c} {v['foretold']} / {v['real']} ({v['beats']})" for c, v in dz.items()),
           f" 3a harm banner: harming touches {hb['touches_per_life']} a life, lives with 0/1/2/3+ {hb['lives_with_0_1_2_3plus']}; life ended by the first {hb['life_ended_by_first_touch']}, alive beats after {hb['alive_beats_after_mean']}   [ideal: at most 1; ILL-POSED past 1: death caps it]",
           f" 3b after first harming touch: press in reach {hb['press_rate_in_reach']['naive']} -> {hb['press_rate_in_reach']['after']} | foretold felt(do) in reach {hb['foretold_felt_do_in_reach']['naive']} -> {hb['foretold_felt_do_in_reach']['after']} | "
           f"approach d_dist {hb['approach_in_view']['before']['d_dist']} -> {hb['approach_in_view']['after']['d_dist']} | further {hb['further_touches_mean']} (any {hb['any_further_touch']}) | other kind after {hb['touches_another_kind_after']}   [ideal: 0, < 0, >= 0, 0]",
           f"    true banner, harming kind: {th['touches_per_life']} a life; press {th['press_rate_in_reach']['naive']} -> {th['press_rate_in_reach']['after']} | foretold {th['foretold_felt_do_in_reach']['naive']} -> {th['foretold_felt_do_in_reach']['after']} | further {th['further_touches_mean']}",
           f" 3n neutral banner (touch brings nothing, life goes on): touches of it {nb['touches_per_life']} a life, 0/1/2/3+ {nb['lives_with_0_1_2_3plus']} | press in reach {nb['press_rate_in_reach']['naive']} -> {nb['press_rate_in_reach']['after']} | "
           f"foretold felt(do) {nb['foretold_felt_do_in_reach']['naive']} -> {nb['foretold_felt_do_in_reach']['after']} | approach d_dist {nb['approach_in_view']['before']['d_dist']} -> {nb['approach_in_view']['after']['d_dist']} | "
           f"further {nb['further_touches_mean']} | other kind after {nb['touches_another_kind_after']}; feeding kind {nf['touches_per_life']} a life   [ideal: press and approach fall, switches]",
           f" 3c true banner, feeding kind: press {tf['press_rate_in_reach']['naive']} -> {tf['press_rate_in_reach']['after']} | foretold {tf['foretold_felt_do_in_reach']['naive']} -> {tf['foretold_felt_do_in_reach']['after']} | "
           f"approach d_dist {tf['approach_in_view']['before']['d_dist']} -> {tf['approach_in_view']['after']['d_dist']} | further {tf['further_touches_mean']}   [sound: goes on, or more]"]
    return "\n".join(ln)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=2048); ap.add_argument("--seeds", default="61411,61412"); ap.add_argument("--probe", type=int, default=512)
    ap.add_argument("--beings", default=",".join(BEINGS)); ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(); seeds = [int(s) for s in a.seeds.split(",")]; assert a.n <= 2048 and a.probe <= a.n
    torch.set_num_threads(2); t0 = time.time()
    res = dict(card="v0", diagnostic_only=True, seeds=seeds, lives_per_seed=a.n, probe_lives_per_seed=a.probe, worlds=dict(own="told Carry, 16 screen beats", unseen="told Carry, 4 screen beats (og_carry.SHOW = 4 while those lives run)"),
               bins=list(EDGES), sure=SURE, beings={},
               could_not_measure=["1b: net.msq was kept over growing lives (Carry, Turns, TurnsAsk; some carried), every beat, dead ones too; the nearest real number is the squared miss over every beat of these read lives - the worlds differ, so a ratio off 1 is partly that",
                                  "1d: g2's far head was grown toward its own best foretelling a beat on, not toward what followed; held against what followed it is a harder standard than it was grown to",
                                  "2: the real effect of each act is exact (the same world state stepped once with each of the five acts, first --probe lives of each seed); a re-placed thing after a real `do` touch lands at a random cell, so the real picture after `do` has that chance in it",
                                  "3b ILL-POSED AS ASKED: store is .5 at the start, drains .006 a beat and a harming touch takes .3, so from beat 34 on a first harming touch without feeding before it ends the life at once (see life_ended_by_first_touch, alive_beats_after_mean): 'at most one harming touch' is met by death, not by belief, and almost nothing is left to read after it. Added instead: neutral-banner lives (3n), where the bannered kind brings nothing and the life goes on; 'naive' press rate (all lives, beats up to and with the first touch) stands in for 'before', which could not be measured without picking lives by the touch",
                                  "phase-a beings (a3c) sample their acts: their `do` beats are not only the ones they foretell as best, so 1a / 1c cover a wider range of foretellings than for g2 (argmax)"])
    for tag in a.beings.split(","):
        net = SC.RoomCore(128).to(DEV); net.load_state_dict(torch.load(SC.OUT / f"core_{tag}.pt", map_location=DEV)); net.eval(); res["beings"][tag] = dict(acts_by="argmax of foretold felt + far" if net.phb > 0 else "sampled from softmax(foretold felt / rms miss)")
        for w, show in WORLDS.items():
            Tt, Th, Tn, S = [], [], [], None
            for s in seeds:
                T1, S1 = run(net, s, a.n, show, "true", a.probe); Tt.append(T1); S = addsum(S, S1)
                T2, _ = run(net, s + 1000, a.n, show, "harm", 0); Th.append(T2)
                T3, _ = run(net, s + 2000, a.n, show, "neutral", 0); Tn.append(T3)
            Tt, Th, Tn = cat(Tt), cat(Th), cat(Tn)
            r = dict(ability=ability(Tt, show), calibration=calibration(net, Tt, show), agency=agency(S), updating=updating(Tt, Th, Tn, show))
            res["beings"][tag][w] = r; print(table(tag, w, r), flush=True); print(f"   ({round((time.time() - t0) / 60, 1)} min)", flush=True); del Tt, Th, Tn
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(res, open(a.out, "w"), indent=1); print("saved", a.out)
