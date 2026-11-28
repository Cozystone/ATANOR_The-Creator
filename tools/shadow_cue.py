"""SH2 (atanor_os/WORLD_A_PROTOCOL.md): Astra's cue-that-outlasts-sight and lived record, READ beside a life - nothing here reaches the
being's choice. One tracker and one record a body (her classes, imported at run time from `src`). The eye handed to the tracker is the
judge's: the food's bearing while it is in the picture and nothing stands between, else nothing. The tracker carries that direction by
the body's own felt turning once the food is out of view; the record keeps, per cue and gesture component, what the two lacks did after.
At the beats a body stands beside the food lacking, three things are written down: where the cue stood against where the food is,
whether the record read at that cue favours the turn toward it, and what the body did."""
import importlib.util, math
import numpy as np, torch
from atanor_os.emerge.room3d_gpu import FOOD


class Shadow:
    def __init__(self, src, B, n, G, dev, place_src=""):
        self.pcA = self.pcB = None
        if place_src:                                                    # SH2c: Astra's place cue, fed true bearing + true distance (A) and true bearing + the being's depth eye (B)
            sp2 = importlib.util.spec_from_file_location("place_src", place_src); m2 = importlib.util.module_from_spec(sp2); sp2.loader.exec_module(m2)
            from atanor_os.emerge.mc_depth import DepthEye, PH, PW, H0, CROP
            from tools.need_fork import DEPTH
            from atanor_os.emerge.room_body import FY, W
            self.pcA = [m2.PlaceCue() for _ in range(n)]; self.pcB = [m2.PlaceCue() for _ in range(n)]; self.DE = DepthEye(DEPTH, dev); self.geom = (PH, PW, int(H0 / 2 * PH / (H0 - CROP)), FY, W)
            self.dA = np.zeros((n, 2)); self.dB = np.zeros((n, 2)); self.pairs = np.zeros(n); self.was_in = np.zeros(n, bool)
        sp = importlib.util.spec_from_file_location("clean_src", src); mm = importlib.util.module_from_spec(sp); sp.loader.exec_module(mm)
        self.n, self.dev, self.G = n, dev, G; codes = np.array(B.combos); M = len(codes)
        self.comps = np.zeros((M, 14), np.float32); self.comps[np.arange(M), codes[:, 0]] = 1; self.comps[np.arange(M), 6 + codes[:, 1]] = 1; self.comps[np.arange(M), 11 + codes[:, 2]] = 1
        self.neck = codes[:, 1]; self.hand = codes[:, 2]
        self.trk = [mm.TurningCue() for _ in range(n)]; self.fld = [mm.OutcomeField(2, 14, 2) for _ in range(n)]
        self.cue = np.zeros((n, 2)); self.prev = -np.ones(n, int); self.saw = np.zeros(n, bool); self.fovh = float(B.cols.abs().max())
        self.rot = np.full(n, np.nan); self.vec = np.full((n, 2), np.nan)       # SH2b: the judge's two ideal carries (bearing by turning alone; a place by steps and turning)
        z = lambda: np.zeros(n); self.a = dict(pA_n=z(), pA=z(), pA_ok=z(), pB_n=z(), pB=z(), pB_ok=z(), i_n=z(), i_rot=z(), i_rot_ok=z(), i_vec=z(), i_vec_ok=z(), beats=z(), saw=z(), alive=z(), err=z(), err_ok=z(), pref=z(), pref_to=z(), t_to=z(), t_aw=z(), hand=z(), lev=z())

    def defi(self, x):
        return (1 - x[:, [self.G.ins[2], self.G.ins[1]]].clamp(0, 1)).cpu().numpy()

    def food_view(self, w):
        fc = w.src[:, 1].float() + 0.5; v = fc - w.pos; to = torch.atan2(v[:, 1], v[:, 0]); bear = torch.remainder(to - w.head + math.pi, 2 * math.pi) - math.pi
        k, _ = w.cast(to[:, None], step=0.05); inview = (k[:, 0] == FOOD) & (bear.abs() < self.fovh)
        return bear.cpu().numpy(), inview.cpu().numpy()

    def turn_vec(self, neck_code):
        m = np.zeros(14, np.float32); m[0] = 1; m[6 + neck_code] = 1; m[11] = 1; return m

    def read(self, mask, w, act, d_now):
        """Called before the world's step, at beats where `mask` bodies stand beside the food lacking."""
        ix = np.nonzero(mask)[0]
        if not len(ix):
            return
        bear, _ = self.food_view(w); a = self.a
        for i in ix:
            c = self.cue[i]; rel = float(np.linalg.norm(c)); to = 2 if bear[i] > 0 else 1; nk = int(self.neck[act[i]])
            if not np.isnan(self.rot[i]):
                wr = lambda q: abs((q - bear[i] + math.pi) % (2 * math.pi) - math.pi); e1 = wr(self.rot[i]); e2 = wr(math.atan2(self.vec[i, 1], self.vec[i, 0]))
                a["i_n"][i] += 1; a["i_rot"][i] += e1; a["i_rot_ok"][i] += e1 < math.pi / 4; a["i_vec"][i] += e2; a["i_vec_ok"][i] += e2 < math.pi / 4
            if self.pcA is not None:
                for nm, dv in (("pA", self.dA[i]), ("pB", self.dB[i])):
                    if np.linalg.norm(dv) > 0:
                        e3 = abs((math.atan2(dv[1], dv[0]) - bear[i] + math.pi) % (2 * math.pi) - math.pi); a[nm + "_n"][i] += 1; a[nm][i] += e3; a[nm + "_ok"][i] += e3 < math.pi / 4
            a["beats"][i] += 1; a["saw"][i] += self.saw[i]; a["t_to"][i] += nk == to; a["t_aw"][i] += nk == 3 - to; a["hand"][i] += self.hand[act[i]] == 2
            if rel > 0.05:
                e = abs((math.atan2(c[1], c[0]) - bear[i] + math.pi) % (2 * math.pi) - math.pi); a["alive"][i] += 1; a["err"][i] += e; a["err_ok"][i] += e < math.pi / 4
                d_to, _, lev = self.fld[i].read(c, self.turn_vec(to)); d_aw, _, _ = self.fld[i].read(c, self.turn_vec(3 - to))
                cost = lambda d: float(np.square(np.clip(d_now[i] + d, 0, 1)).mean())
                a["pref"][i] += 1; a["pref_to"][i] += cost(d_to) < cost(d_aw); a["lev"][i] += lev

    def update(self, w, act, turn, d0, d1, died, felt=None, body=None):
        """Called once a beat after the world's step, with the executed gesture and the body's own felt turn."""
        bear, inview = self.food_view(w); dist = ((w.src[:, 1].float() + 0.5) - w.pos).norm(dim=1).cpu().numpy()
        if self.pcA is not None and felt is not None:
            PH, PW, cy, FY, W = self.geom; edep = None
            if body is not None:
                import torch.nn.functional as F_
                small = F_.interpolate(body.render().float().permute(0, 3, 1, 2) / 255.0, size=(PH, PW), mode="bilinear", align_corners=False); dm = self.DE.depth(small)[:, max(cy - 4, 0):cy + 4].median(1).values.cpu().numpy()
                cols = np.clip(np.round((W / 2 + FY * np.tan(np.clip(bear, -1.2, 1.2))) * PW / W).astype(int), 0, PW - 1); edep = dm[np.arange(self.n), cols]
            for i in range(self.n):
                if died[i]:
                    self.pcA[i].cut(); self.pcB[i].cut(); self.dA[i] = 0; self.dB[i] = 0; self.was_in[i] = False; continue
                eye = np.array([math.cos(bear[i]), math.sin(bear[i])]) if inview[i] else None
                self.dA[i] = self.pcA[i].update(eye, float(dist[i]) if inview[i] else None, felt[i])
                self.dB[i] = self.pcB[i].update(eye, float(edep[i]) if (inview[i] and edep is not None) else None, felt[i])
                self.pairs[i] += bool(inview[i] and self.was_in[i]); self.was_in[i] = bool(inview[i])
        for i in range(self.n):
            if died[i]:
                self.rot[i] = np.nan; self.vec[i] = np.nan
            elif inview[i]:
                self.rot[i] = bear[i]; self.vec[i] = dist[i] * math.cos(bear[i]), dist[i] * math.sin(bear[i])
            elif not np.isnan(self.rot[i]) and felt is not None:              # out of view: carry by the body's own felt motion (forward, side, turn - in its frame before the turn)
                fw, sd, tn = felt[i]; self.rot[i] -= tn; vx, vy = self.vec[i, 0] - fw, self.vec[i, 1] - sd; c_, s_ = math.cos(-tn), math.sin(-tn); self.vec[i] = c_ * vx - s_ * vy, s_ * vx + c_ * vy
        for i in range(self.n):
            if died[i]:
                self.trk[i].cut(); self.fld[i].cut(); self.cue[i] = 0; self.prev[i] = -1; self.saw[i] = False; continue
            eye = np.array([math.cos(bear[i]), math.sin(bear[i])]) if inview[i] else np.zeros(2); self.saw[i] |= bool(inview[i])
            ca = self.trk[i].update(eye, float(turn[i]))
            self.fld[i].update(self.cue[i], ca, self.comps[act[i]], d1[i] - d0[i], bool(act[i] != self.prev[i]))
            self.cue[i] = ca; self.prev[i] = act[i]

    def summary(self, groups):
        a = self.a; out = {}
        for name, m in groups.items():
            ix = [i for i in np.nonzero(m)[0] if a["beats"][i] > 0]
            if not ix:
                out[name] = dict(bodies=0); continue
            b = a["beats"][ix]; al = a["alive"][ix]; sh = lambda v, d: round(float(v.sum() / max(d.sum(), 1)), 3); cls = dict(never_saw_it_this_life=0, saw_it_cue_gone_or_wrong=0, cue_right_record_not_for_the_turn=0, cue_right_record_for_it_never_turned_toward=0, cue_right_record_for_it_turned_toward=0)
            for i in ix:
                if a["saw"][i] == 0:
                    cls["never_saw_it_this_life"] += 1
                elif a["alive"][i] < 0.5 * a["beats"][i] or a["err"][i] / max(a["alive"][i], 1) >= math.pi / 4:
                    cls["saw_it_cue_gone_or_wrong"] += 1
                elif a["pref_to"][i] < 0.5 * max(a["pref"][i], 1):
                    cls["cue_right_record_not_for_the_turn"] += 1
                elif a["t_to"][i] == 0:
                    cls["cue_right_record_for_it_never_turned_toward"] += 1
                else:
                    cls["cue_right_record_for_it_turned_toward"] += 1
            out[name] = dict(bodies=len(ix), beside_lacking_beats=int(b.sum()), beats_having_seen_it_this_life=sh(a["saw"][ix], b), beats_with_a_live_cue=sh(al, b),
                             cue_error_deg_mean=round(float(np.degrees(a["err"][ix].sum() / max(al.sum(), 1))), 1), cue_within_45deg_of_live=sh(a["err_ok"][ix], al),
                             record_favours_turn_toward_of_live=sh(a["pref_to"][ix], a["pref"][ix]), leverage_mean=round(float(a["lev"][ix].sum() / max(a["pref"][ix].sum(), 1)), 3),
                             ideal_turn_only_error_deg=round(float(np.degrees(a["i_rot"][ix].sum() / max(a["i_n"][ix].sum(), 1))), 1), ideal_turn_only_within_45=sh(a["i_rot_ok"][ix], a["i_n"][ix]),
                             ideal_place_by_steps_error_deg=round(float(np.degrees(a["i_vec"][ix].sum() / max(a["i_n"][ix].sum(), 1))), 1), ideal_place_by_steps_within_45=sh(a["i_vec_ok"][ix], a["i_n"][ix]),
                             place_cue_true_distance_error_deg=round(float(np.degrees(a["pA"][ix].sum() / max(a["pA_n"][ix].sum(), 1))), 1), place_cue_true_distance_within_45=sh(a["pA_ok"][ix], a["pA_n"][ix]), place_cue_true_distance_beats=sh(a["pA_n"][ix], b),
                             place_cue_eye_depth_error_deg=round(float(np.degrees(a["pB"][ix].sum() / max(a["pB_n"][ix].sum(), 1))), 1), place_cue_eye_depth_within_45=sh(a["pB_ok"][ix], a["pB_n"][ix]),
                             seen_pairs_to_learn_from_median=(float(np.median(self.pairs[ix])) if self.pcA is not None else None),
                             turned_toward=sh(a["t_to"][ix], b), turned_away=sh(a["t_aw"][ix], b), hand=sh(a["hand"][ix], b), body_classes=cls)
        return out
