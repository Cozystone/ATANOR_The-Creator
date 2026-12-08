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

## 06:40 - morning: cause found, keep-alive added and tested (founder: «무의미하게 중단되거나 하지 않게 테스트 해봐»)
- **03:03 cause:** not memory and not our code. The events log shows `am_kill ... stop com.atanor.glasseye due to from pid
  1978`, and pid 1978 is Rokid's own assistant (`com.rokid.os.sprite.assistserver`, a system app); the screen woke 3 s later.
  The Rokid assistant force-stops our app on some wake events.
- Eye app v0.46 installed (0.45 kept in relay-android/rollback/). The being reconnected after one launch (2 s).
- **My mistake:** the first babble patch named a variable `prev`, which is also the being's previous-view variable; the being
  died on its first beat. The copy test had no frames, so it never ran that line. Fixed (`bprev`, `bg`), re-applied from the
  backup. Twice an ssh command carrying `pkill -f`/`pgrep -f` patterns killed its own shell: device control now goes only
  through `~/atanor/life_ctl.sh status|start|stop|restart`.
- **Keep-alive** `glasses/life_loop.sh` (outside the being, like the fuses): restarts glass_life.py 10 s after any exit;
  copies code that ran 10+ minutes to `glass_life_good.py`; after 3 quick deaths it keeps the failing file and returns to
  the good copy. `start_life.sh` now calls `life_ctl.sh restart`.
- Tests: `kill -9` of the being -> back in 10 s, woke from its save, eye link in 26 s. PASS. Broken code in a test folder ->
  3 quick exits -> rollback -> good copy runs. PASS. Eye app force-stopped -> Termux's `am start` is refused by Android
  (`BAL_BLOCK`, uid 10086). FAIL: an app the Rokid assistant kills stays dead until someone opens it. The fix needs one
  permission for Termux ("display over other apps", which lets a background app open an activity) - asked of the founder.
- On the charger the being runs its night (100% CPU) and redials the eye app after it - by design, not a stop.

## 07:25 - eye app self-reopen, Tailscale (founder: «다 해도돼», «밖에서도 집 pc에 닿게 해줘»)
- Termux holds "display over other apps" (appops SYSTEM_ALERT_WINDOW allow). `life_loop.sh` now runs a watcher: every 30 s,
  if the eye app is gone it reopens it. Test: app force-stopped at 07:15:40, reopened at 07:15:54. PASS.
- Tailscale 1.106.4 (official package, sha256 checked) installed on the glasses, VPN allowed, founder logged in:
  glasses2-1312 = <device-address>. ssh and adb (TLS port from `getprop service.adb.tls.port` via Termux) both work over it.
  The PC was already on the tailnet (<device-address>), Remote Desktop on and reachable over it, no sleep on AC.
- `sync_glasses.sh` now uses ssh (home address, then Tailscale) instead of wireless debugging; also copies life.out.
- 08:05 outside: after the network change the glasses' Tailscale stayed offline until the founder opened its app. Fixed:
  Tailscale is Android's always-on VPN (`settings secure always_on_vpn_app`, no lockdown) and the loop's watcher reopens it if
  gone. The eye app was reopened 4 times by the watcher between 07:15 and 08:00 (Rokid kills it often). Settings helper 0.3
  (Wi-Fi panel buttons) installed.
- 08:20 Wi-Fi independence (founder: «WIFI 네트워크 항상 켜져있게 ... 앱 의존도를 좀 낮춰야겠는데»): the Wi-Fi log shows
  CMD_WIFI_TOGGLED from Rokid's assistant (com.rokid.os.sprite.assistserver) several times. Settings helper 0.6 (targetSdk 28,
  so the legacy WifiManager calls still work) has a no-screen `WifiKeepActivity` that turns Wi-Fi back on; the loop's watcher
  starts it when wlan0 is not up (at most every 5 min). Test: Wi-Fi disabled at 08:18:16 -> watcher at +16 s -> reachable
  over Tailscale at +25 s. PASS.
- Join without typing: helper 0.6 "Wi-Fi by reading": pick a network, look at the written password; on-device OCR (ML Kit
  bundled Latin, offline) offers each read line as a button; a Wi-Fi QR joins at once. 16:9 preview, 2x digital zoom.
  A device tool outside the being. Not yet tried by the founder.
- 08:30 reading screen fixes after the founder's try («카메라 화면이 안뜨는데»): the eye app took the camera straight back.
  Eye app 0.47 lends the camera on a broadcast (`com.atanor.glasseye.LEND_CAMERA`, seconds; at most 30 s per ask, reopens by
  itself); helper 0.9 asks every 5 s while reading, keeps the screen on (the glasses sleep after 10 s), ends its process 3 s
  after closing; the watcher does not reopen the eye app while the helper lives. Seen in the log: "camera lent for 10 s" and
  the helper holding camera 0. Not yet seen by me: the preview picture itself and a read password (founder's try).
- The being now runs at nice 10 (founder: wide screens stutter) so the display comes first. A CRLF copy of life_loop.sh
  once failed to start (syntax error) and left the being down ~1 min: always `sed -i 's/\r$//'` and `bash -n` before copying.
- 08:45 reading screen, founder's tries: 0.9 showed a washed-out blank (forced 1280x720 on two surfaces). 0.11 takes one
  4:3 YUV stream the camera lists, shows the middle half (2x) as a grey picture; 0.12 turns it upright by SENSOR_ORIENTATION
  (the picture lay on its side, so OCR read a ruler instead of the password); 0.13 live picture only, one tap captures and
  reads that still (founder's idea); 0.14 shows the real join result (the QR join had worked - HD_S209, net 5, connected
  at 08:36 - but the screen only said "joining", so it looked failed).

## 08:40-09:00 battery death, boot fix, battery fuse, night on the PC, memory price
- The glasses died of an empty battery at ~08:40 (100% at 07:27, 68% at 08:05: ~50%/hour with camera, Wi-Fi keeping, OCR
  tests, screen on). The being reads no battery level at all; no homeostasis on the glasses (whole() lives only in the
  room/OG line). Loss: ~2 minutes (woke from 08:38).
- Boot script `~/.termux/boot/start-atanor` started glass_life without the loop and with `> life.out` (wiped the day's
  log on every boot; the PC copy to 08:25 survives). Now it runs `life_ctl.sh start` (loop, appends).
- Battery fuse (`glasses/patch_batt_fuse.py`, in place): minute records carry `batt`; below 10% off the charger it saves
  at once (at most every 5 min).
- Night on the PC (founder: «연결되었으면 밤학습은 PC로»): `glasses/patch_pc_night.py` (in place) + `glasses/night_host.py`
  (PC, running). The PC renews `pc_night` every minute; a due night is handed over (save -> night_req), the PC runs the
  glasses' own night() on their own code (body guards replaced by the PC's), sends back the new being; the glasses sleep
  meanwhile and fall back to a local night if the PC goes quiet. Dry run on a copy: 5 steps, 93 s mostly the 63 MB memory
  copy. First real PC night: waiting for the being to live 8 new pieces.
- Memory price on the glasses (founder: «경량화»): python 10 MB, +numpy 24 MB, **+torch 211 MB**, the being's whole state
  0.5 MB. With nights on the PC, the day loop needs no gradients: a numpy-only day loop could drop ~200 MB. Next: port the
  day forward pass to numpy with an equality check (difference ~0) before switching.
- 09:20 lighter glasses, priced: `glasses/being_np.py` (the day being, Jepa predict/target and sync head in numpy, same
  weights) vs the glasses' own torch being_core on 192 real lived beats: worst |difference| 1.8e-5 (state 3e-6) -> MET
  (bar 1e-4, `glasses/check_np.py`). On the glasses: 27 MB (anon 17 + file 10) and 30.8 ms per beat at nice 10, torch not
  loaded - against ~376 MB RSS for the torch being. Not switched yet: the day loop still runs torch. Next: day loop on
  being_np, nights in torch only on the PC or in a separate night process that exits (so no function is lost: local
  nights stay possible away from the PC).

## 09:10-09:45 watcher bugs found by a full keeper test (founder: «이런식의 디버깅 좀 해»)
- After the 08:40 reboot `pidof` from Termux no longer sees other apps, so the watcher reopened the eye app AND Tailscale
  every 30 s (09:03-09:08): the screens kept jumping to the front, the founder's touches hit Tailscale's switch. Now the
  eye app counts as alive when its glance port 8791 listens (/proc/net/tcp6), Tailscale when a `tun<N>` exists; Tailscale
  is brought back with its own CONNECT_VPN broadcast (no screen, probed: tunnel back in <15 s).
- Second bug: the tunnel check matched `tunl0` (an always-present IPIP device), so a stopped Tailscale was never asked to
  reconnect - the vpn case of the test failed and the founder had to switch it on by hand. Fixed: `^tun[0-9]+$`.
- `glasses/keeper_test.sh` (idle / eye / vpn / being / wifi, bars written in it, log in glasses/keeper_test.log):
  idle PASS (nothing opened in 3 min), eye PASS (+29 s, being back +30 s), being PASS (+21 s); vpn and wifi rerun now.
  Disruptive cases only while the founder is not wearing the glasses (they froze his gaze view once).
- 09:29:42 Termux and the eye app were force-stopped together (no loop_exit, memory 650 MB free, battery 42%, founder did
  nothing). Same shape as 03:03 (Rokid's assistant). The reboot cleared the system log; next time read `logcat -b events`
  over adb before any reboot. The being's start script now also starts sshd, so the eye app's wake brings the way in back.
- Night only with the glasses off (`glasses/patch_night_not_worn.py`): charging AND no frame for 2 min. Charging while
  worn keeps the being awake.
- Icons: both apps now carry the eye app's boot orb (green orb, two tilted orbits; settings adds a small Wi-Fi mark), built
  as eye 0.49 / settings 0.16, not installed yet. GPT-SoVITS installer archive deleted (founder's yes; trained weights kept).

## 09:50 keepers all pass; the glasses' day runs without torch
- keeper test rerun after the two watcher fixes: vpn PASS (tunnel back +41 s, no Tailscale screen), wifi PASS (reachable
  again +48 s). With idle / eye / being from before: 5 / 5.
- Lighter glasses, switched: `glass_day.py` (the day, numpy being; same beats, surprise, fovea, gaze, wearer sync, memory,
  fuses, babble line, display line), `glass_body.py` (the torch-free body, taken unchanged from glass_life.py),
  `night_run.py` (the night as its own process: PC night when it listens, else the same night() here; writes .pt + .npz +
  being_meta.json, then exits). The loop runs glass_day.py and falls back to glass_life.py after 3 quick deaths.
  PC tests first: day loop against `glasses/fake_eye.py` (lived frames at 4/s): 4 beats/s, display and babble lines sent,
  no error; night_run 5 steps: new being, nights 12 -> 13, meta kept.
  On the glasses: **the being 32 MB RSS (anon 22) instead of ~250-380 MB; MemAvailable 861 MB** (was 560-720). It woke at
  26,468 beats, 13 nights, no error.
- The 09:06 night ran on the glasses, not the PC: the being had just been restarted (08:51) and the PC's first mark came
  ~40 s later. The mark is fresh now; the next night goes to the PC.

## 10:17-10:50 the being down again; cause found; eye app 0.50-0.52
- 10:17:39-40 Android's low-memory killer (lmkd `killinfo`) took, in order: keychain, ext services, permission controller,
  settings, our settings helper, **Termux (the being)**, Tailscale, the eye app. Not our memory (the being was 32 MB); it
  coincides with the founder trying Rokid's camera. The eye app came back by itself (sticky service) but Termux did not, and
  the eye app's wake only fired after a lost connection - so nothing woke the being for ~1 h. Revived by hand at 10:48.
- Eye app 0.51: every 2 min, if no being is connected, wake it through Termux (the start of a Termux foreground service from
  the eye app is allowed: "Background started FGS: Allowed"); `am start --activity-single-top ... --es wake_being 1` wakes it on
  demand (without --activity-single-top the extra is dropped when the app is already up).
- Eye app 0.50: calibration takes DIST live from the eye's parallax distance and starts at LEFT-RIGHT. 0.52: holding a button
  in calibration measures the middle third of the view (3 s, head turning a little; the camera is fixed-focus, no AF
  distance); SIZE left out of the tap cycle; every key in calibration is logged to learn the right button's hold.
- Calibration points: the founder's wrong P6 and test P7 removed (backups in the app's files/); his new 3.0 m point kept.
- Rokid's assistant cannot be disabled as a package: it is also the glasses' default input method (keyboard). Not done.
