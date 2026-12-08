# Review 1208: why the glasses being does not improve across nights

Independent reviewer (an agent that read only the code and data, not the developer's theories), 2026-12-08. Device code snapshot:
`glasses/device_snapshot_1208/`. Data: `backups/20261208_snap` and the saved beings. Diagnostic scripts in this folder (CPU, <2 min
each). Ratio = L1 miss / L1 miss of "nothing changes" in the report card's own target space. Test pieces p % 5 == 0.

## Ranked findings
1. **The foreteller cannot see neighbouring columns** (being_core.py:114-116, night_np.py:172). A head turn shifts the view ~3
   columns a beat; walking spreads it. f sees only its own column plus h and the turn. Fixed shift from yaw, nothing learned: 0.948
   (0.903 on turning beats); the device's f retrained 2000 steps: ~0.99; a 17-shift mixture driven by the turn, trained like the
   night: 0.958 at 300 steps, 0.900 at 1000. Explains most of the flat foretell.
2. **The eye learns only "be slow" and loses dimensions.** The LN(c_t) residual carries 8x the gradient of f and 12x the GRU path;
   the slow eye is ~0.5% from the online eye (asymmetry does little). Original -> night 21: effective dimension per column 3.96 ->
   2.60 (pooled 2.71 -> 2.27), one-beat change/variance .037 -> .027, dead channels 7 -> 10 of 24, total variance x3. Explains the
   probes getting worse.
3. **The collapse guard watches raw spread** (glass_life.py:311/381, night_np_run.py) - flat or rising while dimensions collapse;
   never fired. Hid finding 2.
4. **Dead ReLU channels**: 7 of 24 dead at inheritance, 10 now; 71% of c entries zero; layer_norm over all 24 includes the constants.
5. **The sync head cannot show growth as built**: no current turn in its inputs, labels thresholded differently (0.2 vs 1 rad/s),
   scored in-sample, night labels with dt=.25 vs real dt by day (dt not stored). Logistic test: device inputs .752 vs always-still
   .749; + current turn .788; current turn alone .793.
6. **The turn is smeared over two beats and tiny in scale**: view shift t->t+1 correlates .43 with turn[t+1], .36 with turn[t];
   raw radians (std .10) against O(1) inputs. Both beats: no-learning shift .948 -> .935.
7. **The GRU adds little** (no gradient through time; visual input only centre-4 and global means).
8. L1 and one piece a step are not the blocker (the shift mixture learns under exactly these).
9. Learning rates, 300 steps, Adam reset, clipping are not the bottleneck (f fails even at 2000 x 8; clip never acts).
10. Data is rich but barely refreshed (reservoir keep ~8.7% at seen 2949; ~1.2 passes a night; report-card test pieces were
    training pieces on the glasses).
Checked fine: day/night weight handover, jepa/sync saving, PC night = device night, memory alignment, no night thrown away,
night_np = torch maths.

## Smallest confirming tests (reviewer's)
1: shift-mixture predictor, 3 PC nights, report card. 2/4: layer_norm(c.detach()) in predict or a VICReg term; reinit dead col rows
or leaky ReLU. 3: log effective dimension and dead channels per night. 5: turn[t] into SyncHead, store dt, held-out scoring.
6: ablate the two-beat turn input.

## Developer's follow-up (2026-12-08 01:40)
Finding 1 tested in glasses/wall1_recipes.py (f1) with glasses/wall1_nights.py: foretell on never-learnt pieces 1.00 -> .967 ->
.960 -> .957 over 3 nights (control .999 / .993 / 1.005); hand probe .732 -> .745. First accumulation across nights; gate (.90)
not yet met - 8-night runs of f1 and f1 + variance/covariance (f1v) running.
