# Health check 2026-12-07 night (founder: «전체 디버깅 한번 돌리고 호환성이나 효율 측정도 해보고»)

## Debugging
- Syntax: 1,694 Python files compiled. Only failures were 9 old `ronata_g*.py` files with a UTF-8 BOM (Python itself runs
  them; the strict check flagged the mark) and 2 one-off patch scripts under `atanor_os/runs/_scripts/` (history, unused).
- `python -m tools.smoke_main`: 6/6 PASS (room line, GPU, ~12 s). It must be run as a module (`-m`); run as a file it
  cannot find `atanor_os` - the docstring's `PYTHONPATH=.` says so.
- `python -m pytest tests -q`: 366 passed in 56 s.
- Glasses core: `check_one.py` (OneBeing port, difference 0.0), `check_ear.py` (ear organ, unchanged without sound),
  `check_core.py` (40 beats, 0.0) - all pass.
- Fixed tonight: GPT-SoVITS Korean (eunjeon imported `distutils`, gone in Python 3.12 - patched to `sysconfig`); the
  TTS's accelerated decoding stopped after 0.7 s (turned off); the TS2 download waiter expected > 90 GB (TS2 is 79 GB).
- Found tonight: after a `mouth_test` launch the being's link to the eye app came back only after a second launch
  (`phone_gone` for ~70 s). Not fixed; a normal launch reconnects.

## Glasses: memory, CPU, compatibility (Rokid, Android 14, 4 cores, 1.88 GB RAM)
| what | measured |
|---|---|
| RAM total / used / available | 1,880 / 1,322 / 560-720 MB; zram swap 1,536 MB (280 MB used) |
| the being (python, Termux) | 230 MB PSS, peak 249 MB; 2.6% CPU while dozing |
| eye app v0.45 (eye, fine ear, mouth) | 44.8 MB PSS (0.44 was 33.7 + 8.3 MB swapped) |
| Termux | 13 MB; settings helper app 37.5 MB (closed, not needed) |
| Rokid's own assistant | 67 + 38 MB (kept by the founder's decision) |
| eye frames to the being | 3.5-3.7 per second, 290 ms apart (p90 315 ms) |
| mouth (Kotlin) | 1 s of sound in 34 ms (cold first render 130 ms) |
| heat on the charger | CPU 42 C resting, ~56 C steady under continuous learning (tau 40 s); battery flat |
Ours is about 300 MB of 1,880. The OOM kills seen outdoors came from the whole phone's pressure, not from our growth.
Fuse now: save at once below 160 MB available; night pause below 220 MB (to be priced - glasses/WANTS_BODY.md).

## PC
- Disk: C 54 GB free, D ~139 GB free during the TS2 download (79 GB, deleted after shrinking).
- Worktrees: 5 -> 2 (main + this dev worktree); three merged ones removed (branches kept; trackA's uncommitted
  2026-10-27 home-world work committed first). 302 loose root logs moved to `D:/ATANOR-experiments/old_root_logs/`.
- Git: model files (`*.pt`) and device copies are ignored from now on; working tree clean.

## 04:25 - the eye app's core stopped (open)
At 03:03 the being logged `phone_gone` and has waited since (alive, blind; nights barely ran: 4 steps). All the app's local
ports (8790 being link, 8793 fine ear) are closed, wireless debugging is off (no mDNS), and `am start` from Termux does not
bring it back - Android blocks activity starts from a background app. Nothing is lost (the being saved at 02:51), but it
cannot be fixed from here. Morning: the founder opens the ATANOR eye app once (or turns wireless debugging on); then I read
the app's log (`adb logcat`) for why EyeCore stopped - the suspect is the v0.45 install/`mouth_test` relaunch at 02:50,
after which the link already needed a second launch once.
Prepared, not installed: eye app v0.46 (babble player, off by default) and `glasses/patch_babble.py` for the being.
