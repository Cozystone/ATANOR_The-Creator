# S5 room core: wiring map and divergences (read-only audit, 2026-12-11)

Files: `tools/s5_room_core.py` (RC), `tools/og3_room.py` (O), `tools/og_carry.py` (C), `tools/og_turns.py` (T), `tools/og_ask.py` (A),
`tools/j3_dev3.py` (J), `tools/s5_ceilings.py` (S5), `tools/s5_conditions.py` (SC), `tools/s5_probes/*.py`, `tools/s5_golden.py`.
Line numbers are those of the working tree on 2026-12-11. Nothing in the repository was changed.
CPU confirmations: `tools/s5_probes/audit_check1.py` (8 lives a batch, no GPU).

---------------------------------------------------------------------------------------------------------------------

## A. WIRING MAP

### A1. One beat of life (`RC.live`, RC:176-222)

| # | step | where | exact content |
|---|---|---|---|
| 0 | world change at the switch | RC:183-184 -> `untell` RC:143-150 | only at `t == SHOW` (16), only Carry lives with `R.wrong` set: told kind -> 0, neutral kind -> GAIN |
| 1 | picture | screen: C:18-25 (Carry), T:26-33 (Turns), J:35-44 (TurnsAsk); room: O:99-116 | `[n,3,40,64]`; screen while `R.t < SHOW`. `SHOW` is copied by value into C, T, A, J, S5, RC (six names) |
| 2 | sense | RC:82-83 | `x = [avg_pool 4x4 -> 480, felt, store, last(5)]` = 487. `felt` = previous beat's `r*10`; `store` = `R.store` now; `last` = previous act one-hot x alive-before-that-act |
| 3 | state | RC:185 | `h = GRUCell(x, h)`; h starts at zeros (RC:178) |
| 4 | foretelling per act | RC:93-99, `fore` RC:85-91 | `ha = [h, eye(5)]`; `near_a = pre[2](tanh(pre[0](ha) (+ prex(x) if skp)))[FELT]` |
| 5 | logits | RC:100-102 | phase b (`phb > 0`): `near + far(ha)`; phase a: `near / sqrt(msq)` |
| 6 | act | RC:186 | phase b: argmax; phase a: `multinomial(softmax(lg))` with generator `g` (also at read time) |
| 6a | growth sampling | RC:187-189 | if `(MIX or SAMPLE) and learn and phb`: `multinomial(softmax(lg / sqrt(msq2)))`; `ASIS` share (first rows of the batch) put back to argmax. With `--asis 1` the draw is made and thrown away (it still advances `g`) |
| 6b | slow self leads | RC:190-192 | `ACTOR` (the slow copy) with its own state `hA`; replaces `a` |
| 6c | forced ask | RC:193-196 | worlds with `.asked` only; `fa`, `tb` drawn from `og` at t == 0; `tb` in 1..14; sets `a = 4`. Told lives are NOT excluded |
| 6d | carrier | RC:197-206 | `S5.p_oracle` / `S5.seek` (reads world state), zero on screen beats, SPLIT, MIX; `a = where(carried, oa, a)` |
| 7 | world step | RC:207 -> C:27-29 / T:40-43 / J:46-52 -> O:118-141 | `al = alive before`; `d = due before`; screen: act replaced by zeros, `_act` keeps the real one for ACTCOST; TurnsAsk screen: first `do` costs `A.COST` (.10) and sets `asked`; room: turn 30 deg, 4 x 0.1 forward, `do` -> ray, `worth()`, re-place; `store += dv - DRAIN - DRAIN*ACTCOST*(act != 0)`; death at store <= 0; `r = (whole(new) - whole(old)) * al` |
| 8 | extra turn | RC:208-209 | `head += (right - left) * al * TURN_EXTRA` AFTER the step - also on screen beats |
| 9 | feedback | RC:210 | `felt = r * 10`; `last = one_hot(a) * al` (the act as finally taken: forced / carried acts included) |
| 10 | record | RC:211-214 | `xs[t] = x_t`, `hs[t] = [h_t, last_t]`, `rs[t] = felt after act t`, `als[t] = alive before act t`; touch counters with `al` |
| 11 | read only: G1 | RC:215-221 | `p = fore(hs[-1], xs[-1])`; next pooled picture rendered a second time; masks use alive-BEFORE |

Indexing is consistent (no off-by-one found): `fore([h_t, a_t], x_t)` is trained on `x_{t+1}`, whose FELT channel is `rs[t]`; `logits` asks the same
function the same question with each act in turn; the far target for `(h_t, a_t)` starts at `rs[t+1]`.

### A2. One growth update (RC:223-266)

| part | where | target | mask | optimizer / what it changes |
|---|---|---|---|---|
| foretelling `P = fore(H[:-1], X[:-1])` | RC:224 | `tg = X[1:]` (next senses) | `mk = als[1:]` = alive AFTER the act (RC:233) - the beat of dying is masked out | `opt` (Adam 1e-3, all weights): cell, pre (, prex if skp) |
| channel variance `m1`, `m2` | RC:226-230 | mean / mean-square of `tg` | none (dead beats in) | buffers, EMA .99, first batch sets |
| `msq` | RC:231 | squared felt miss | none | buffer; used only by phase-a acting (RC:102) and the mind card |
| logged `pic_mse`, `felt_mse`, `store_mse` | RC:232 | raw miss | none | log only |
| weighting | RC:233-237, `var` RC:76-80 | `e_ = (P - tg)^2 / var`; STREAMS: `PICW*(pic + act)/485 + mean(felt, store)`; else mean over 487 | | |
| loss | RC:238 | `sum(per * mk) / sum(mk)` | alive-after | |
| far `fr = far(H.detach())` | RC:241 | no `--boot`: `sum_{k>=1} .97^k rs[t+k]` (RC:241-244); `--boot`: `.97 * vmax[t+1] * alv[t+1]` (RC:247-248); `--lam`: `lam_target` (RC:167-173, 250); `--gap` (RC:251-252) | none: plain mean over all beats and lives (RC:255) | `opt`: far only (H detached). Added to the loss with weight 1 |
| `msq2` | RC:253-254 | far miss | none | buffer; used only as growth sampling temperature (RC:188) and by probes that sample |
| step | RC:256 | | | ONE `clip_grad_norm_(all, 1.)` over foretelling + far together, then `opt.step()` |
| second far pass | RC:257-266 | `vmax` recomputed with the weights AFTER the step; `tgt2` as above | `alv` = alive BEFORE the act (RC:266) | `net.opt_far` (a second Adam on the same far weights, made in `__main__` RC:310, not saved, no clip), FARSTEPS steps |
| slow copy | RC:349-354 | weights EMA `--slow`; buffers copied | | not an optimizer |
| level | RC:358-361 | mean due touches of own lives over 50 updates >= 1.0 | | `lev` (a local; not saved) |

### A3. The same quantity computed more than once

| quantity | places | same result? |
|---|---|---|
| logits of every beat | RC:185 (acting), RC:247 (`vmax`), RC:252 (GAP), RC:260 / 264 (second pass) | 185 = 247 exactly (192 forward calls repeated each update); 260 differs (weights have moved) |
| far target under `--boot --lam 1` | RC:241-244 then RC:250 | identical to 5e-7 (checked): `--boot --lam 1` is the plain lived sum; `vmax` is computed and not used |
| alive mask | `als[t]` (before act), `als[1:]` (after act), none | three conventions in one update: foretelling loss after, second far pass before, first far pass / statistics none |
| next pooled picture | RC:83 (as next beat's x) and RC:217 (G1) | same; rendered twice per beat in reads |
| due kind | `S5.due_of` S5:30-31; `fk` in C:23, A:28; `toldk` in probes; `R.due()` | same until `untell` changes `val`: then banner kind != `due_of` (intended), but `near()` (RC:159) is called before `untell` and uses the told kind |
| change of `whole` | O:141; again in A:36-39 and J:49-52 (screen) | wrapper recomputes because the ask cost is taken before the inner step |
| channel variance | `net.var()` (running, population) vs `Xtr[1:].var(0)` in hold_live:47, hold_learn:21, gradcos:8 (fixed, unbiased, from recorded lives) | different numbers by construction |
| faded sum of felt | RC:241-244; `lam_target`; parts.py:16-18; hold_live.py:73-75; ask_price.py:18-19; ask_need.py:18-19; afterstate.py:21-22; inflate.py:22-24; T:56 (.97); J:66 (.99) | see B |

---------------------------------------------------------------------------------------------------------------------

## B. DIVERGENCES (the same concept, written differently)

Verdict: I = intended, H = harmless, B = bug / can change a reported number.

| concept | variants (file:line) | verdict | numbers affected |
|---|---|---|---|
| act at read time | phase-aware (argmax in b, sampled in a): RC:186, mind card. Always argmax: SC:23 and every probe. Sampled with `msq2`: hold_live:20, price_near:11. Sampled plain: probe_job:18 | H for phase-b beings; B for phase-a beings (a3c etc.) read by SC or probes | any SC / probe number of a phase-a being |
| body placement at home | no `place_free` (13-14% of lives start inside the wall ring and die; 43 of 320 checked): growth without `--vary`, `RC.read` at home (RC:277), S5 ceilings (S5:95 counts them), mind card, curve, diag_act, fqi, handover(2), price_near, price_revise, read_revise(2), twin, probe_*, timing. With `place_free`: growth with `--vary`, SC:16, the 18 newer probes | B | every alive / due / store of `RC.read` and the logged rows against SC and newer probes; `of_oracle` is consistent only because the ceilings share the same wall starts (fixing one side alone breaks the ratio; `mean_store_end` has no floor-start twin) |
| TURN_EXTRA | applied after the step, also on screen beats: RC:208, SC:25, acts, dither(2), hold_learn, hold_live, holdview, inflate, locate(2). Absent: afterstate.py (it draws varied conditions at line 13, so its lives say turn 20/45 but turn 30), far_price, ask_*, parts, margin, effect, imagine, dark, S5 ceilings (home only) | screen beats: B (known); afterstate: B (its "varied rooms" never vary the turn); the rest H (home) | afterstate's price; anything read at turn != 30 |
| the carrier's turning tolerance | fixed 15 deg in `S5.seek` S5:57; `locate2.py:27-30` monkey-patches `S5.math` to follow the turn | B: at turn 45 the unpatched script swings for ever (checked: 0 due touches in 8 of 8 lives, all dead, 36% of beats reverse the last turn) | `locate.py` "script" rows at big_turn / mixed_a / HELD_beyond; any carried life under `--vary` (dormant while `--carried 0`); `--read_carried` off home |
| told wrong (`untell`) | RC:183, far_price:14, margin:14, price_revise / read_revise(2):11. Not called: SC, `RC.read` path has it via `live` but never sets `R.wrong` | I | - |
| `--harm` softening | `soften` changes `R.val` (RC:137-140); Turns / TurnsAsk `worth()` ignores `val` (T:35-38) -> no effect in 7 of 10 growth worlds (checked); reads never soften | B (flag does less than its name) + growth/read difference | `--harm` runs: only Carry lives were softened; reads are in the unsoftened world |
| told / asked | `A.Ask.told` = half the lives (A:21); `J.TurnsAsk.told` = all untold (J:32); `--asktold` overwrites after `make` (RC:342-343); probes set `R.told` by hand; forced ask ignores `told` (RC:195) | I, except forced asks in told lives (comment at RC:193 says untold) | share of told lives with a (forced) costly press in `--askshare --asktold` runs |
| alive mask on "really followed" | growth: `rs` unmasked, includes the felt of the dying beat (RC:241-244). ask_price:17, ask_need:17, afterstate:20, inflate:21: `felt * alive-before` (same thing). parts.py:16 and hold_live.py:73: `X[1:,FELT] * AL[1:]` = alive-AFTER -> the dying beat's felt is dropped | B in parts / hold_live arm v | parts.py "really followed", rms miss and correlation of the far head; hold_live arm v's far loss |
| faded sum: what it starts with | beyond the next beat (RC, parts, hold_live v); from the act's own beat on (ask_price from beat 2, ask_need whole life, afterstate, inflate, compared with `lg` = near + far, consistent); fade .97 everywhere except J:66 (.99) | I, but six hand-written loops | - |
| mask on foretelling miss | growth loss: alive-after (drops the dying beat). G1 in `RC.live`: alive-before (keeps it). parts / holdview / hold_live reads: `AL[1:] & AL[:-1]` | B (growth) / H | G1 felt miss on `do` beats includes dying beats that growth never trained on |
| `felt = r * 10` | O:210, C:49, T:57, A:52, J:67, J:93, RC:210, SC:27, S5:104 and every probe (about 45 copies) | H, one constant missing | - |
| hidden size 128 | `RoomCore(128)` + `torch.zeros(n, 128)` in SC:17, 36 and every probe; `net.hid = 128` forced in hold_live:9; the pre head's width is also 128 (RC:68, 70) - a different 128 | H today (loud failure on another size) | - |
| `logits(h)` without the senses, `net.pre(...)` directly | curve, dark, locate2, price_near, price_revise, read_revise(2), twin, probe_job / diag_act, handover(2), probe_in, twin | H for the beings on disk that were checked (skp = 0); stale | would be wrong / crash for an S5-L being |
| loading | `load_state_dict(..., strict=False)` everywhere | H, hides a wrong file | - |
| seeds | growth guards only 27933, 27934 and 90000-99999 (RC:301). Probe seeds 27981-29602, SC 28501/2, golden 4242, mind card 61411/2 are unguarded. `aa1` grew on seed 28321 = handover(2).py's world seed (and its `og` 128321) | B (small) | handover(2) lives are lives `aa1` grew on |
| world switches set from outside | `C.BLANK`, `A.ANSWER`, `A.COST` reset by `RC.make` (RC:111); `O.S / FY / COLS / DRAIN` by `set_cond`; `O.ACTCOST` from the shell at import (O:22); `C.SHOW` patched by the mind card | B (ACTCOST: every reader, ceiling and old OG script silently changes world with the shell; nothing records it) | everything run in a shell that still has `S5_ACTCOST` set |
| output files | growth log opened with "w" (RC:319): a restart with the same tag and seed erases the log; the being is saved only at the end (RC:366): a stopped run leaves no being; SC overwrites `conditions_read.json` each run | B (loss of records) | - |

---------------------------------------------------------------------------------------------------------------------

## C. Notes behind the ranked list in the report

1. Dying beat left out of the foretelling loss. RC:233 `mk = als[1:]`. The fall of `whole` on the beat a body dies (checked: felt -0.4 to -1.5 at
   plain starvation; up to about -5 for a harming touch below store .3) is in `X[t+1]` but masked. The near head is the only place where the act at
   that beat could be charged with it (the far target for that same beat is 0 by construction: RC:172). It is charged one beat earlier only.
2. `--boot --lam 1`: first-pass target identical to no `--boot`; second pass repeats the same regression target FARSTEPS times with a second Adam and a
   different mask; `vmax` (2 x 192 calls of pre + far over 5 acts per update) is unused.
3. Golden test: 6 updates live Carry x 3, Turns x 3 (MODES RC:60) - the Ask world is never lived, so `--askshare`, `--asktold`, the screen
   ACTCOST path and `TurnsAsk.step` are outside every case. `--carried 0` and phase b only: carrier, phase a, `--read_carried` are outside too.
   Read numbers are rounded to 3 places before comparison; the being's weights are deleted unhashed.
4. `price_revise.py` / `read_revise.py` / `read_revise2.py` line 16: `isharm = tch & (r < -1e-4)` - an empty touch has r = -(drain) < -1e-4, so every
   touch that does not feed is counted as harm.
5. `near()` with `--wrongtold`: starts are placed beside the TOLD kind (RC:159 before `untell`), which gives nothing in those lives.
6. `RC.make` (RC:112): any name other than "carry" / "turns" gives TurnsAsk; `--only turn` would silently grow on Ask lives. `--jobs` with no
   valid name -> division by zero at RC:338.
7. `net.phb.fill_` at RC:307 follows `--phase` (default a): a read-only run of a phase-b being without `--phase b` acts as phase a and saves
   that under the new tag. (The beings checked - g3 / g3read, h, n2, s1, x4, y1 - all carry phb = 1.)
8. One clip over foretelling and far gradients (RC:256): the size of the state's step depends on the far loss (msq2 went from about .06 to 1.6 when
   the target became the lived sum).
9. hold_live.py runs 1,536 lives at import; gradcos / units / idle / s6_price / back_oracle import it through `spec_from_file_location` after
   rewriting `sys.argv`; `patch_lam.py` and `patch_skip.py` rewrite the text of `s5_room_core.py`.
