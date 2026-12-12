# Cleanup inventory (read-only), generated 2026-12-11 22:33

Repository: D:\ATANOR-experiments\2026-09-19\developmental-research

## 1. Import closure of the main line

Roots: tools/s5_room_core.py, tools/s5_conditions.py, tools/s5_ceilings.py, tools/smoke_main.py, tools/creator/export.py, tools/og3_room.py, tools/og_carry.py, tools/og_turns.py, tools/og_ask.py, tools/j3_dev3.py + 41 files in tools/s5_probes/

### 1a. Hard closure (python import statements), tools/ files: 55
- tools/__init__.py  (via tools/og_carry.py)
- tools/creator/export.py  (root)
- tools/j3_dev.py  (via tools/j3_dev3.py)
- tools/j3_dev3.py  (via tools/s5_room_core.py)
- tools/j3_price.py  (via tools/j3_dev.py)
- tools/og3_room.py  (via tools/og_panel.py)
- tools/og_ask.py  (via tools/s5_room_core.py)
- tools/og_carry.py  (via tools/s5_room_core.py)
- tools/og_panel.py  (via tools/og_carry.py)
- tools/og_turns.py  (via tools/s5_ceilings.py)
- tools/s5_ceilings.py  (via tools/s5_room_core.py)
- tools/s5_conditions.py  (via tools/s5_probes/parts.py)
- tools/s5_probes/acts.py  (root)
- tools/s5_probes/afterstate.py  (root)
- tools/s5_probes/ask_need.py  (root)
- tools/s5_probes/ask_price.py  (root)
- tools/s5_probes/back_oracle.py  (root)
- tools/s5_probes/curve.py  (root)
- tools/s5_probes/dark.py  (root)
- tools/s5_probes/diag_act.py  (root)
- tools/s5_probes/dither.py  (root)
- tools/s5_probes/dither2.py  (root)
- tools/s5_probes/effect.py  (root)
- tools/s5_probes/far_price.py  (root)
- tools/s5_probes/fqi.py  (root)
- tools/s5_probes/gradcos.py  (root)
- tools/s5_probes/handover.py  (root)
- tools/s5_probes/handover2.py  (root)
- tools/s5_probes/hold_learn.py  (root)
- tools/s5_probes/hold_live.py  (root)
- tools/s5_probes/holdview.py  (root)
- tools/s5_probes/idle.py  (root)
- tools/s5_probes/imagine.py  (root)
- tools/s5_probes/inflate.py  (root)
- tools/s5_probes/locate.py  (root)
- tools/s5_probes/locate2.py  (root)
- tools/s5_probes/margin.py  (root)
- tools/s5_probes/parts.py  (root)
- tools/s5_probes/patch_lam.py  (root)
- tools/s5_probes/patch_skip.py  (root)
- tools/s5_probes/price_near.py  (root)
- tools/s5_probes/price_revise.py  (root)
- tools/s5_probes/probe_bearing.py  (root)
- tools/s5_probes/probe_col.py  (root)
- tools/s5_probes/probe_in.py  (root)
- tools/s5_probes/probe_job.py  (root)
- tools/s5_probes/probe_mlp.py  (root)
- tools/s5_probes/read_revise.py  (root)
- tools/s5_probes/read_revise2.py  (root)
- tools/s5_probes/s6_price.py  (root)
- tools/s5_probes/timing.py  (root)
- tools/s5_probes/twin.py  (root)
- tools/s5_probes/units.py  (root)
- tools/s5_room_core.py  (via tools/s5_probes/units.py)
- tools/smoke_main.py  (root)

### 1b. Hard closure, atanor_os/ modules: 18
- atanor_os/emerge/__init__.py  (via atanor_os/emerge/room_body.py)
- atanor_os/emerge/body_contract.py  (via atanor_os/emerge/room_body.py)
- atanor_os/emerge/body_gpu.py  (via atanor_os/emerge/room3dwatch.py)
- atanor_os/emerge/common_senses.py  (via atanor_os/emerge/body_contract.py)
- atanor_os/emerge/core.py  (via atanor_os/emerge/room3dwatch.py)
- atanor_os/emerge/eye_gpu.py  (via atanor_os/emerge/body_contract.py)
- atanor_os/emerge/eyewm.py  (via tools/smoke_main.py)
- atanor_os/emerge/inner.py  (via atanor_os/emerge/room3dwatch.py)
- atanor_os/emerge/life_gpu.py  (via atanor_os/emerge/room3dwatch.py)
- atanor_os/emerge/mc_depth.py  (via atanor_os/emerge/body_contract.py)
- atanor_os/emerge/plastic.py  (via atanor_os/emerge/room3dwatch.py)
- atanor_os/emerge/room3d.py  (via atanor_os/emerge/room3dwatch.py)
- atanor_os/emerge/room3d_gpu.py  (via atanor_os/emerge/room_body.py)
- atanor_os/emerge/room3d_live.py  (via atanor_os/emerge/room3dwatch.py)
- atanor_os/emerge/room3d_map.py  (via atanor_os/emerge/room3d_live.py)
- atanor_os/emerge/room3dwatch.py  (via tools/smoke_main.py)
- atanor_os/emerge/room_body.py  (via tools/og3_room.py)
- atanor_os/emerge/routes.py  (via atanor_os/emerge/room3d_live.py)

### 1c. Added by name mentions in strings / shell scripts (subprocess, `python -m`, comments): 1
These are not imports; a mention can be a comment. Treat as 'check before archiving'.
- tools/core_c0.py  (mentioned in tools/s5_room_core.py)

### 1d. smoke_main.py own closure: 14 files
- atanor_os/emerge/__init__.py
- atanor_os/emerge/body_gpu.py
- atanor_os/emerge/core.py
- atanor_os/emerge/eyewm.py
- atanor_os/emerge/inner.py
- atanor_os/emerge/life_gpu.py
- atanor_os/emerge/plastic.py
- atanor_os/emerge/room3d.py
- atanor_os/emerge/room3d_gpu.py
- atanor_os/emerge/room3d_live.py
- atanor_os/emerge/room3d_map.py
- atanor_os/emerge/room3dwatch.py
- atanor_os/emerge/routes.py
- tools/smoke_main.py

### 1e. export.py copy list (TOOLS): 110 python files named, 0 named paths missing on disk
export.py copies a listed file only if it exists, so a move does not raise; it silently drops the file from the public copy.
Listed .py files OUTSIDE the main-line closure (97): an archive move must update these paths in export.py or they vanish from the public repo.
- tools/a1_channel.py
- tools/a1_greedy.py
- tools/a1_hold.py
- tools/a1_horizon.py
- tools/a1_many.py
- tools/a1_option.py
- tools/a1_relief.py
- tools/a1_sf.py
- tools/a2_moving_food.py
- tools/a2_view.py
- tools/a3_rooms.py
- tools/ask_body.py
- tools/ask_cost.py
- tools/ask_read.py
- tools/ask_turns_diag.py
- tools/ask_world.py
- tools/beacon_read.py
- tools/core_s2_read.py
- tools/core_s4.py
- tools/cost_cpu.py
- tools/d25_grain.py
- tools/d26_map.py
- tools/d27_confuse.py
- tools/d27_place.py
- tools/d28_shortcut.py
- tools/d29_landmarks.py
- tools/d30_travel.py
- tools/d31_travel_value.py
- tools/d32_reach.py
- tools/d32b_reach_map.py
- tools/d33_play_reach.py
- tools/d33b_map_reach.py
- tools/d33c_far_diag.py
- tools/d34_where_lost.py
- tools/d34b_organ_parts.py
- tools/d37_ledge.py
- tools/d38_agent.py
- tools/d39_choice.py
- tools/depth_read.py
- tools/device_fault.py
- tools/device_move.py
- tools/device_pair.py
- tools/device_probe.py
- tools/drive_test.py
- tools/e1_roam.py
- tools/em_diag.py
- tools/em_life.py
- tools/em_read.py
- tools/em_upper_read.py
- tools/expect_fork.py
- tools/expect_split.py
- tools/expect_trust.py
- tools/fq0_after_outcome.py
- tools/k1_knowing.py
- tools/k2_j3_own.py
- tools/k_width_price.py
- tools/l1_life.py
- tools/lever2.py
- tools/lever_watch.py
- tools/lever_world.py
- tools/loki/__init__.py
- tools/loki/mock_laptop.py
- tools/loki/room_effect.py
- tools/loki/test_loki_bridge.py
- tools/mouth_choose.py
- tools/mouth_reply.py
- tools/n1_nurture.py
- tools/need_fork.py
- tools/og_ask_turns.py
- tools/og_colleague.py
- tools/og_controls.py
- tools/og_whole.py
- tools/open_life.py
- tools/open_read.py
- tools/p1a_place_value.py
- tools/pair_eye.py
- tools/pair_gru.py
- tools/pair_life.py
- tools/pair_read.py
- tools/pair_world.py
- tools/room_live_view.py
- tools/s0_roundtrip.py
- tools/s3_worlds.py
- tools/s4_kin.py
- tools/s5_chain.py
- tools/s5_mind_card.py
- tools/s5_space.py
- tools/sense_anchor.py
- tools/shadow_cue.py
- tools/tele_view.py
- tools/time_rule.py
- tools/touch_check.py
- tools/v2_view.py
- tools/voice_babble.py
- tools/walk_diag.py
- tools/wp_gru.py
- tools/wp_life.py

## 2. tools/*.py by family

| family | files | size KB | tracked | first commit | last commit | mtime range | in closure | imported by closure |
|---|---|---|---|---|---|---|---|---|
| ronata | 589 | 1630 | 589 | 2026-12-01 | 2026-12-01 | 12-01..12-01 | 0 | no |
| og | 70 | 392 | 70 | 2026-12-01 | 2026-12-11 | 12-01..12-11 | 5 | yes |
| hs | 61 | 198 | 61 | 2026-11-30 | 2026-12-01 | 11-30..11-30 | 0 | no |
| he | 31 | 79 | 31 | 2026-11-30 | 2026-12-01 | 11-30..12-01 | 0 | no |
| a | 20 | 173 | 20 | 2026-11-23 | 2026-11-30 | 11-23..11-30 | 0 | no |
| d | 19 | 122 | 19 | 2026-11-24 | 2026-12-07 | 11-24..12-07 | 0 | no |
| nd | 17 | 56 | 17 | 2026-11-30 | 2026-12-01 | 11-30..12-01 | 0 | no |
| j | 15 | 74 | 15 | 2026-11-30 | 2026-12-11 | 11-30..12-11 | 3 | yes |
| open | 13 | 38 | 13 | 2026-11-29 | 2026-11-30 | 11-29..11-30 | 0 | no |
| au | 9 | 22 | 9 | 2026-11-29 | 2026-11-30 | 11-30..11-30 | 0 | no |
| sense | 8 | 30 | 8 | 2026-11-29 | 2026-11-30 | 11-29..11-30 | 0 | no |
| serial | 7 | 17 | 7 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| s5 | 7 | 113 | 6 | 2026-11-27 | 2026-12-11 | 11-29..12-11 | 3 | yes |
| ol | 7 | 18 | 7 | 2026-11-30 | 2026-12-07 | 11-30..11-30 | 0 | no |
| bp | 7 | 19 | 7 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| s | 6 | 46 | 6 | 2026-11-24 | 2026-11-28 | 11-24..11-28 | 0 | no |
| pair | 6 | 39 | 6 | 2026-11-29 | 2026-11-30 | 11-29..11-30 | 0 | no |
| mr | 6 | 19 | 6 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| lesson | 6 | 43 | 6 | 2026-12-01 | 2026-12-01 | 12-01..12-01 | 0 | no |
| touch | 5 | 14 | 5 | 2026-11-29 | 2026-11-30 | 11-29..11-30 | 0 | no |
| forward | 5 | 8 | 5 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| ask | 5 | 38 | 5 | 2026-11-29 | 2026-12-07 | 11-29..12-07 | 0 | no |
| rs | 4 | 13 | 4 | 2026-11-30 | 2026-12-01 | 11-30..12-01 | 0 | no |
| g | 4 | 16 | 4 | 2026-12-07 | 2026-12-07 | 12-07..12-07 | 0 | no |
| free | 4 | 14 | 4 | 2026-11-30 | 2026-12-01 | 11-30..12-01 | 0 | no |
| em | 4 | 26 | 4 | 2026-11-29 | 2026-11-29 | 11-29..11-30 | 0 | no |
| device | 4 | 46 | 4 | 2026-11-29 | 2026-12-07 | 11-29..12-07 | 0 | no |
| space | 3 | 5 | 3 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| shared | 3 | 8 | 3 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| nr | 3 | 12 | 3 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| lever | 3 | 38 | 3 | 2026-11-28 | 2026-11-29 | 11-28..11-29 | 0 | no |
| k | 3 | 15 | 3 | 2026-11-26 | 2026-12-08 | 11-26..12-08 | 0 | no |
| full | 3 | 9 | 3 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| expect | 3 | 25 | 3 | 2026-11-29 | 2026-11-29 | 11-29..11-29 | 0 | no |
| event | 3 | 10 | 3 | 2026-11-29 | 2026-11-30 | 11-30..11-30 | 0 | no |
| dc | 3 | 7 | 3 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| core | 3 | 39 | 3 | 2026-12-08 | 2026-12-10 | 12-09..12-10 | 1 | yes |
| wp | 2 | 16 | 2 | 2026-11-29 | 2026-11-29 | 11-29..11-29 | 0 | no |
| v | 2 | 7 | 2 | 2026-11-24 | 2026-11-24 | 11-24..11-24 | 0 | no |
| smoke | 2 | 12 | 2 | 2026-11-22 | 2026-11-22 | 11-22..11-22 | 1 | yes |
| rolling | 2 | 4 | 2 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| replay | 2 | 12 | 2 | 2026-11-23 | 2026-11-30 | 11-23..11-30 | 0 | no |
| recurrent | 2 | 5 | 2 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| rb | 2 | 6 | 2 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| online | 2 | 5 | 2 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| nonverbal | 2 | 6 | 2 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| mouth | 2 | 26 | 2 | 2026-11-29 | 2026-11-29 | 11-29..11-29 | 0 | no |
| ml | 2 | 26 | 2 | 2026-11-23 | 2026-11-27 | 11-23..11-27 | 0 | no |
| mc | 2 | 4 | 2 | 2026-11-22 | 2026-11-23 | 11-22..11-23 | 0 | no |
| matched | 2 | 12 | 2 | 2026-11-30 | 2026-12-01 | 11-30..12-01 | 0 | no |
| i | 2 | 18 | 2 | 2026-11-26 | 2026-11-26 | 11-26..11-26 | 0 | no |
| credit | 2 | 3 | 2 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| checkpoint | 2 | 6 | 2 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| witness | 1 | 5 | 1 | 2026-11-27 | 2026-11-27 | 11-27..11-27 | 0 | no |
| walk | 1 | 8 | 1 | 2026-11-27 | 2026-11-27 | 11-27..11-27 | 0 | no |
| voice | 1 | 7 | 1 | 2026-11-28 | 2026-11-28 | 11-28..11-28 | 0 | no |
| verify | 1 | 1 | 1 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| time | 1 | 9 | 1 | 2026-11-29 | 2026-11-29 | 11-29..11-29 | 0 | no |
| test | 1 | 1 | 1 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| tele | 1 | 5 | 1 | 2026-11-27 | 2026-11-28 | 11-28..11-28 | 0 | no |
| t | 1 | 4 | 1 | 2026-11-26 | 2026-11-26 | 11-26..11-26 | 0 | no |
| shadow | 1 | 10 | 1 | 2026-11-29 | 2026-11-29 | 11-29..11-29 | 0 | no |
| sealed | 1 | 0 | 1 | 2026-12-06 | 2026-12-06 | 12-06..12-06 | 0 | no |
| room | 1 | 3 | 1 | 2026-11-23 | 2026-11-30 | 11-30..11-30 | 0 | no |
| rank | 1 | 2 | 1 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| p | 1 | 5 | 1 | 2026-11-24 | 2026-11-24 | 11-24..11-24 | 0 | no |
| one | 1 | 2 | 1 | 2026-12-06 | 2026-12-06 | 12-06..12-06 | 0 | no |
| offscreen | 1 | 2 | 1 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| oc | 1 | 2 | 1 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| observe | 1 | 2 | 1 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| need | 1 | 7 | 1 | 2026-11-23 | 2026-11-23 | 11-23..11-23 | 0 | no |
| native | 1 | 1 | 1 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| n | 1 | 10 | 1 | 2026-11-24 | 2026-11-25 | 11-25..11-25 | 0 | no |
| lk | 1 | 5 | 1 | 2026-11-26 | 2026-11-26 | 11-26..11-26 | 0 | no |
| life | 1 | 2 | 1 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| l | 1 | 7 | 1 | 2026-11-25 | 2026-11-28 | 11-28..11-28 | 0 | no |
| keep | 1 | 3 | 1 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| joint | 1 | 1 | 1 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| fq | 1 | 4 | 1 | 2026-11-29 | 2026-11-29 | 11-29..11-29 | 0 | no |
| e | 1 | 4 | 1 | 2026-11-24 | 2026-11-24 | 11-24..11-24 | 0 | no |
| drive | 1 | 17 | 1 | 2026-11-28 | 2026-11-28 | 11-28..11-28 | 0 | no |
| dock | 1 | 3 | 1 | 2026-11-29 | 2026-11-29 | 11-30..11-30 | 0 | no |
| depth | 1 | 3 | 1 | 2026-11-29 | 2026-11-29 | 11-29..11-29 | 0 | no |
| dark | 1 | 5 | 1 | 2026-12-06 | 2026-12-06 | 12-06..12-06 | 0 | no |
| cube | 1 | 1 | 1 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| cost | 1 | 3 | 1 | 2026-11-28 | 2026-11-28 | 11-28..11-28 | 0 | no |
| compact | 1 | 1 | 1 | 2026-11-30 | 2026-11-30 | 11-30..11-30 | 0 | no |
| care | 1 | 7 | 1 | 2026-12-07 | 2026-12-07 | 12-07..12-07 | 0 | no |
| c | 1 | 2 | 1 | 2026-12-07 | 2026-12-07 | 12-07..12-07 | 0 | no |
| beacon | 1 | 3 | 1 | 2026-11-28 | 2026-11-28 | 11-28..11-28 | 0 | no |
| __init__.py | 1 | 0 | 1 | 2026-11-23 | 2026-11-23 | 11-23..11-23 | 1 | yes |

## 3. Archive candidates (tools/*.py outside every closure above), by family

Total: 1025 of 1039 files. Of these, 93 are on export.py's copy list (marked E), 1 are untracked (marked U).

### ronata (589)
Pattern counts (digits replaced by N): ronata_gN x54, ronata_rN x33, ronata_gNp x2, ronata_gNh x2, ronata_numeric_binding_N x2, ronataN_jN_once x1, ronataN_plan x1, ronataN_play_pN x1, ronataN_play_pNa x1, ronataN_play_pNd x1, ronataN_play_pNe x1, ronataN_play_pNf x1, ronataN_play_pNh x1, ronataN_play_pNi x1, ronataN_play_pNm x1, ronataN_play_pNr x1, ronataN_play_pNv x1, ronataN_windows x1, ronata_active_choice_input x1, ronata_active_code_choice x1, ronata_active_continuations x1, ronata_active_copy_probe x1, ronata_active_fourth x1, ronata_active_terminal x1, ronata_adjacent_transfer x1, ronata_ambiguous_delivery x1, ronata_anonymous_history x1, ronata_apprentice_coverage x1, ronata_apprentice_forecast x1, ronata_archive_interrupt x1, ronata_assisted_rehearsal x1, ronata_authored_forecast x1, ronata_auto_history x1, ronata_background_forecast x1, ronata_background_history x1, ronata_batch_question_history x1, ronata_batch_readiness x1, ronata_binding_audit x1, ronata_binding_workshop x1, ronata_blackbox_functions x1
Full list: ronata2_j1_once.py ronata2_plan.py ronata2_play_p1.py ronata2_play_p1a.py ronata2_play_p1d.py ronata2_play_p1e.py ronata2_play_p1f.py ronata2_play_p1h.py ronata2_play_p1i.py ronata2_play_p1m.py ronata2_play_p1r.py ronata2_play_p1v.py ronata2_windows.py ronata_active_choice_input.py ronata_active_code_choice.py ronata_active_continuations.py ronata_active_copy_probe.py ronata_active_fourth.py ronata_active_terminal.py ronata_adjacent_transfer.py ronata_ambiguous_delivery.py ronata_anonymous_history.py ronata_apprentice_coverage.py ronata_apprentice_forecast.py ronata_archive_interrupt.py ronata_assisted_rehearsal.py ronata_authored_forecast.py ronata_auto_history.py ronata_background_forecast.py ronata_background_history.py ronata_batch_question_history.py ronata_batch_readiness.py ronata_binding_audit.py ronata_binding_workshop.py ronata_blackbox_functions.py ronata_blank_examples.py ronata_blank_line.py ronata_blind_ports.py ronata_blind_retrieval.py ronata_c_feedback.py ronata_capsule_delivery_check.py ronata_capsule_drop_ack.py ronata_capsule_pupil.py ronata_carry_editor.py ronata_carry_work_file.py ronata_changed_toolbox.py ronata_check_calibration.py ronata_checked_edit.py ronata_checked_reuse.py ronata_choice_credit.py ronata_chosen_output.py ronata_chosen_output_credit.py ronata_clarification_cost.py ronata_clarification_feature_audit.py ronata_clarification_life.py ronata_clarification_read.py ronata_clarify_time.py ronata_classroom_edit_recall.py ronata_classroom_replay.py ronata_code_lesson.py ronata_column_resume.py ronata_columns.py ronata_columns_check.py ronata_command_history.py ronata_command_returns.py ronata_composed_choice.py ronata_composed_requests.py ronata_composed_work.py ronata_composed_writes.py ronata_compositional_witness.py ronata_conditional_csv_work.py ronata_conditional_lesson.py ronata_conditional_questions.py ronata_content_readiness.py ronata_continuation_states.py ronata_continuing_artifact.py ronata_continuing_gate.py ronata_continuing_workfile.py ronata_continuous_demo.py ronata_contrast_schedule.py ronata_copy_both.py ronata_copy_lesson.py ronata_copy_order.py ronata_copy_query_twins.py ronata_copy_readout.py ronata_copy_retention.py ronata_copy_source_class.py ronata_copy_twins.py ronata_counterfactual_runtime.py ronata_cross_function_retry.py ronata_cross_layout_recall.py ronata_cross_port.py ronata_cross_topic_repair.py ronata_csv_advisor.py ronata_csv_docking.py ronata_csv_job.py ronata_csv_policy_adapter.py ronata_csv_preference_reversal.py ronata_csv_recall.py ronata_csv_tables.py ronata_cue_gate.py ronata_damaged_judge.py ronata_delayed_request.py ronata_delayed_resumption.py ronata_demonstrated_supply.py ronata_differential_example.py ronata_direct_run_yoke.py ronata_display_intervention.py ronata_doc_assistance.py ronata_docked_work_history.py ronata_document_control.py ronata_document_upbringing.py ronata_document_visibility.py ronata_draft_practice.py ronata_edit_by_example.py ronata_edit_input_transfer.py ronata_editor_feedback_native.py ronata_editor_first_choice.py ronata_editor_timing.py ronata_effect_revaluation.py ronata_empirical_inspection.py ronata_empirical_questions.py ronata_endpoint_credit.py ronata_endpoint_delivery.py ronata_equality_class.py ronata_equivalent_declarations.py ronata_exchange_learning_audit.py ronata_executable_clarification.py ronata_executed_cache.py ronata_execution_error_class.py ronata_experienced_checks.py ronata_experiment_feed.py ronata_factored_tool_effects.py ronata_failed_edit_feedback.py ronata_fast_cost.py ronata_field_routing.py ronata_file_experience_graph.py ronata_file_job.py ronata_file_job_read.py ronata_file_resume.py ronata_final_output_work.py ronata_first_demonstration.py ronata_first_signal.py ronata_forecast_utility.py ronata_free_code.py ronata_free_editor.py ronata_free_file_commands.py ronata_free_opportunity.py ronata_free_terminal.py ronata_full_exchange_apprentice.py ronata_function_repair.py ronata_g0.py ronata_g1.py ronata_g10.py ronata_g11.py ronata_g11p.py ronata_g12.py ronata_g13.py ronata_g14.py ronata_g14o.py ronata_g15.py ronata_g16.py ronata_g17.py ronata_g18.py ronata_g19.py ronata_g2.py ronata_g20.py ronata_g21.py ronata_g22.py ronata_g23.py ronata_g24.py ronata_g24m.py ronata_g25.py ronata_g26.py ronata_g27.py ronata_g27_forms.py ronata_g28.py ronata_g29.py ronata_g29b.py ronata_g3.py ronata_g30.py ronata_g31.py ronata_g32.py ronata_g33.py ronata_g34.py ronata_g35.py ronata_g36.py ronata_g36u.py ronata_g37.py ronata_g38.py ronata_g39.py ronata_g4.py ronata_g40.py ronata_g40h.py ronata_g41.py ronata_g41r.py ronata_g41r_rank.py ronata_g42.py ronata_g43.py ronata_g44.py ronata_g44h.py ronata_g45.py ronata_g46.py ronata_g47.py ronata_g48.py ronata_g49.py ronata_g5.py ronata_g50.py ronata_g51.py ronata_g52.py ronata_g53.py ronata_g5p.py ronata_g6.py ronata_g7.py ronata_g8.py ronata_g9.py ronata_gain_probe.py ronata_generated_witness.py ronata_goal_induction.py ronata_goal_line_editor.py ronata_grounded_program.py ronata_header_docking.py ronata_hidden_source.py ronata_history_feasibility.py ronata_hybrid_edit.py ronata_hypotheses.py ronata_identifier_repairs.py ronata_imposed_run.py ronata_independent_names.py ronata_inferred_request.py ronata_inherited_edit.py ronata_integrated_request_01.py ronata_interleaved_lesson.py ronata_interrupted_cards.py ronata_interrupted_reuse.py ronata_interrupted_work.py ronata_intervening_write.py ronata_j1_card_cue.py ronata_jarvis_budget.py ronata_job_succession.py ronata_job_visible.py ronata_joint_lesson.py ronata_keyboard_graph.py ronata_keyboard_graph_body.py ronata_keyboard_imitation.py ronata_keyboard_output.py ronata_keyboard_play.py ronata_large_print.py ronata_late_request.py ronata_layout_visibility.py ronata_learn_clarification.py ronata_learn_first_question.py ronata_learn_repair_order.py ronata_learned_csv.py ronata_learned_csv_check.py ronata_learning_checkpoint_audit.py ronata_ledger_assistant.py ronata_ledger_dispatch.py ronata_ledger_receipt.py ronata_ledger_view.py ronata_line_effects.py ronata_line_retrieval.py ronata_list_batch.py ronata_list_jobs.py ronata_literal_equality.py ronata_literal_field_01.py ronata_literal_reading01.py ronata_literal_workshop_01.py ronata_live_name_inspection.py ronata_living_file_memory.py ronata_living_file_transfer.py ronata_local_docks.py ronata_logged_questions.py ronata_lookup_audit.py ronata_lookup_class.py ronata_lookup_retention.py ronata_loop_decomposition.py ronata_loop_job.py ronata_loop_transcript.py ronata_matched_adaptation.py ronata_matched_encounter.py ronata_matched_forecasts.py ronata_matched_novelty.py ronata_matched_trajectory.py ronata_message_repairs.py ronata_mixed_line_revision.py ronata_mixed_maintenance.py ronata_mixed_notation.py ronata_mixed_tools.py ronata_name_execution_cost.py ronata_named_lookup.py ronata_namespace_feedback.py ronata_native_body_return.py ronata_native_branch_support.py ronata_native_exposure.py ronata_native_field_01.py ronata_native_field_read.py ronata_native_forecast_identity.py ronata_native_goal_audit.py ronata_native_goal_pulse.py ronata_native_motorfork.py ronata_native_openfork.py ronata_native_opportunities.py ronata_native_place_goal.py ronata_native_plan_advice.py ronata_native_plan_execution.py ronata_native_resubmit.py ronata_native_terminal_free.py ronata_native_tool_play.py ronata_native_transition_notebook.py ronata_native_work_dock.py ronata_nonliteral_inspection.py ronata_notebook_binding.py ronata_notebook_continue.py ronata_notebook_inspection.py ronata_notebook_progress.py ronata_notebook_question.py ronata_notebook_repair.py ronata_notebook_repair_transfer.py ronata_notebook_reread.py ronata_notebook_rules.py ronata_notebook_teacher.py ronata_notebook_transcript.py ronata_numeric_binding_01.py ronata_numeric_binding_02.py ronata_numeric_forecast.py ronata_numeric_run_01.py ronata_numeric_transfer.py ronata_observed_goal_recall.py ronata_observed_history.py ronata_online_inspection.py ronata_online_reuse.py ronata_opaque_dock.py ronata_open_example.py ronata_open_value_memory.py ronata_operand_feedback.py ronata_optional_examples.py ronata_optional_execution.py ronata_optional_learned_query.py ronata_optional_repair_trace.py ronata_optional_terminal_probe.py ronata_order_class.py ronata_order_editor.py ronata_order_retries.py ronata_output_recall.py ronata_output_review.py ronata_output_score_controls.py ronata_own_edit_replay.py ronata_own_run_pages.py ronata_paid_regression.py ronata_paired_order.py ronata_paired_order_fresh.py ronata_paired_resume.py ronata_partial_feedback.py ronata_partial_room_return.py ronata_partner_confirm.py ronata_partner_input_audit.py ronata_past_edits.py ronata_pending_handoff.py ronata_pending_port.py ronata_pending_request.py ronata_persistent_output.py ronata_personal_motor.py ronata_physical_apply.py ronata_physical_opportunity.py ronata_port_recall.py ronata_portable_check.py ronata_portable_learning.py ronata_portable_memory.py ronata_portable_policy.py ronata_practice_retention.py ronata_prepare_native_choice.py ronata_print_class.py ronata_print_dispenser_examples.py ronata_print_display.py ronata_print_effect.py ronata_print_feedback.py ronata_print_first_apply.py ronata_print_lesson01.py ronata_print_need_twins.py ronata_print_practice.py ronata_print_preview_02.py ronata_print_target_twins.py ronata_print_transfer.py ronata_probe_input.py ronata_probe_to_edit.py ronata_program_audit.py ronata_program_capsule.py ronata_program_cards.py ronata_programming_notebook.py ronata_proposal_credit.py ronata_pupil_csv_delivery.py ronata_pupil_queries.py ronata_pupil_work_dock.py ronata_python_course.py ronata_python_reading01.py ronata_query_lesson.py ronata_query_pairs.py ronata_question_value.py ronata_r1.py ronata_r10.py ronata_r11.py ronata_r12.py ronata_r13.py ronata_r14.py ronata_r15.py ronata_r16.py ronata_r17.py ronata_r18.py ronata_r19.py ronata_r2.py ronata_r20.py ronata_r21.py ronata_r22.py ronata_r23.py ronata_r24.py ronata_r25.py ronata_r26.py ronata_r27.py ronata_r28.py ronata_r29.py ronata_r3.py ronata_r30.py ronata_r31.py ronata_r32.py ronata_r33.py ronata_r4.py ronata_r5.py ronata_r6.py ronata_r7.py ronata_r7_read.py ronata_r8.py ronata_r9.py ronata_reader_choice.py ronata_reader_name_lesson.py ronata_reader_rehearsal.py ronata_reader_routing.py ronata_reader_terminal.py ronata_reassignment.py ronata_reassignment_edit.py ronata_rebinding.py ronata_receipt_crash.py ronata_receipt_fork.py ronata_recipient.py ronata_recoverability.py ronata_recurring_csv.py ronata_relation_credit.py ronata_relation_switch.py ronata_rename_transfer.py ronata_renamed_trace.py ronata_repair_continuation.py ronata_repair_feedback.py ronata_repair_opportunity.py ronata_repair_signal.py ronata_repair_transfer.py ronata_repair_use.py ronata_replay_capacity.py ronata_replay_dictionary.py ronata_replay_prospect.py ronata_replay_query_read.py ronata_request_apply.py ronata_request_composition.py ronata_request_memory.py ronata_request_opportunity.py ronata_request_pixels.py ronata_requested_delivery.py ronata_requested_evidence.py ronata_reread.py ronata_resume_code.py ronata_resume_evidence.py ronata_resume_request.py ronata_resume_revision.py ronata_resume_search.py ronata_resumed_example.py ronata_resumption_interface.py ronata_retention_audit.py ronata_returned_handoff.py ronata_reusable_artifact.py ronata_reuse_operation.py ronata_reversible_repair.py ronata_review_transfer.py ronata_reviewed_csv.py ronata_room_call.py ronata_room_cue.py ronata_room_endpoint.py ronata_room_film.py ronata_room_forecast.py ronata_room_guided.py ronata_room_motor_transfer.py ronata_room_remote_native.py ronata_room_return_memory.py ronata_room_scene_handoff.py ronata_room_view_property.py ronata_router_bypass.py ronata_routing_transfer.py ronata_row_formatter.py ronata_row_resume.py ronata_row_work_sample.py ronata_run_content.py ronata_run_idle.py ronata_run_repairs.py ronata_run_specificity.py ronata_runtime_debug.py ronata_runtime_evidence.py ronata_screen_transfer.py ronata_second_card.py ronata_select_csv_review.py ronata_select_terminal_probe.py ronata_selective_execution.py ronata_selective_output.py ronata_selective_priors.py ronata_sequence_reuse.py ronata_sequential_reference.py ronata_shared_bytes.py ronata_silent_probe.py ronata_single_line_repair.py ronata_slot.py ronata_slot_replay.py ronata_soft_endpoint.py ronata_sparse_functions.py ronata_sqlite_command_transfer.py ronata_sqlite_evidence.py ronata_sqlite_native.py ronata_status_vocabulary.py ronata_stdout_byte.py ronata_stdout_contrast.py ronata_stdout_stream.py ronata_stock_transfer.py ronata_stream_edit.py ronata_stream_edit_correction.py ronata_streaming_effects.py ronata_streaming_induction.py ronata_submit_lesson.py ronata_substitution.py ronata_surface_cases.py ronata_task_evidence.py ronata_td_consequence.py ronata_td_route.py ronata_teach_names.py ronata_teacher_credit.py ronata_teacher_keyboard.py ronata_terminal_command_fork.py ronata_terminal_context.py ronata_terminal_effect.py ronata_terminal_live.py ronata_terminal_observability.py ronata_terminal_t1.py ronata_terminal_t1b.py ronata_terminal_t1c.py ronata_terminal_t1d.py ronata_terminal_t1v.py ronata_text_composition.py ronata_text_csv_check.py ronata_text_history.py ronata_text_reduction.py ronata_text_screen.py ronata_text_screen_wide.py ronata_three_inspections.py ronata_tool_program.py ronata_tool_revision.py ronata_transaction_revision.py ronata_transition_plan.py ronata_transition_reuse.py ronata_truth_lesson.py ronata_two_bindings_01.py ronata_two_edit_repair.py ronata_two_line_transfer.py ronata_two_name_reading.py ronata_two_step_control.py ronata_unlabeled_intake.py ronata_unseen_maps.py ronata_untyped_file_plans.py ronata_value_edits.py ronata_value_recombination.py ronata_value_repeat.py ronata_valve_pair.py ronata_variable_print_01.py ronata_variable_transfer.py ronata_verified_edits.py ronata_view_equivalence.py ronata_visible_apprentice.py ronata_visible_request.py ronata_visited_goal.py ronata_whole_draft_output.py ronata_whole_editor.py ronata_whole_gates.py ronata_worked_edits.py ronata_worked_run_handoff.py ronata_wrong_open_recovery.py

### og (65)
Pattern counts (digits replaced by N): ogN_cost x1, ogNb_plateau x1, ogN_family x1, og_aba x1, og_ask_turns x1, og_both x1, og_carry_pair x1, og_carry_unseen x1, og_colleague x1, og_controls x1, og_cross x1, og_cross_back x1, og_cross_read x1, og_days x1, og_days_gist x1, og_days_gistgrow x1, og_days_grow x1, og_days_keep x1, og_days_many x1, og_days_noslots x1, og_days_slotgrow x1, og_days_slots x1, og_days_slots_check x1, og_days_sparse x1, og_gen x1, og_jN_exam x1, og_jN_explore x1, og_job_cue x1, og_job_look x1, og_job_many x1, og_job_moved x1, og_job_recall x1, og_job_slots x1, og_many x1, og_one x1, og_one_asleft x1, og_one_blend_price x1, og_one_file_price x1, og_one_record_price x1, og_one_records x1
Full list: og1_cost.py og1b_plateau.py og2_family.py og_aba.py og_ask_turns.py og_both.py og_carry_pair.py og_carry_unseen.py og_colleague.py og_controls.py og_cross.py og_cross_back.py og_cross_read.py og_days.py og_days_gist.py og_days_gistgrow.py og_days_grow.py og_days_keep.py og_days_many.py og_days_noslots.py og_days_slotgrow.py og_days_slots.py og_days_slots_check.py og_days_sparse.py og_gen.py og_j1_exam.py og_j2_explore.py og_job_cue.py og_job_look.py og_job_many.py og_job_moved.py og_job_recall.py og_job_slots.py og_many.py og_one.py og_one_asleft.py og_one_blend_price.py og_one_file_price.py og_one_record_price.py og_one_records.py og_one_use_price.py og_open.py og_open_bycombo.py og_open_harmvalue.py og_open_invert.py og_open_lampcheck.py og_open_lampsplit.py og_open_memoff.py og_open_probe.py og_open_readA.py og_prophet_being.py og_prophet_price.py og_quota.py og_rehearse.py og_sealed3.py og_shown.py og_shown_pair.py og_shown_restart.py og_third.py og_turns_aba.py og_turns_pair.py og_viewer.py og_watched.py og_whole.py og_whole_slots.py

### hs (61)
Pattern counts (digits replaced by N): hsN_anchor x1, hsN_anchor_quarters x1, hsN_block_relation x1, hsN_cohort_read x1, hsN_command_fork x1, hsN_consequence_fit x1, hsN_contact_labels x1, hsN_context_check x1, hsN_continuous_live x1, hsN_discover_anchor x1, hsN_episode_binding x1, hsN_episode_motor x1, hsN_episode_permute x1, hsN_event_coverage x1, hsN_event_factors x1, hsN_event_gru x1, hsN_exposure x1, hsN_exposure_read x1, hsN_fault_read x1, hsN_growth_resume_check x1, hsN_hidden_audit x1, hsN_hidden_decode x1, hsN_hidden_live x1, hsN_hidden_memory x1, hsN_hidden_prediction x1, hsN_history_score x1, hsN_inner x1, hsN_interaction x1, hsN_joint x1, hsN_joint_margin x1, hsN_kh_read x1, hsN_live_transfer x1, hsN_local_rank x1, hsN_matched_growth x1, hsN_motor_forks x1, hsN_native x1, hsN_native_event_returns x1, hsN_native_read x1, hsN_paired_fault x1, hsN_paired_read x1
Full list: hs1_anchor.py hs1_anchor_quarters.py hs1_block_relation.py hs1_cohort_read.py hs1_command_fork.py hs1_consequence_fit.py hs1_contact_labels.py hs1_context_check.py hs1_continuous_live.py hs1_discover_anchor.py hs1_episode_binding.py hs1_episode_motor.py hs1_episode_permute.py hs1_event_coverage.py hs1_event_factors.py hs1_event_gru.py hs1_exposure.py hs1_exposure_read.py hs1_fault_read.py hs1_growth_resume_check.py hs1_hidden_audit.py hs1_hidden_decode.py hs1_hidden_live.py hs1_hidden_memory.py hs1_hidden_prediction.py hs1_history_score.py hs1_inner.py hs1_interaction.py hs1_joint.py hs1_joint_margin.py hs1_kh_read.py hs1_live_transfer.py hs1_local_rank.py hs1_matched_growth.py hs1_motor_forks.py hs1_native.py hs1_native_event_returns.py hs1_native_read.py hs1_paired_fault.py hs1_paired_read.py hs1_policy_growth.py hs1_recurrent_policy.py hs1_recurrent_read.py hs1_recurrent_return.py hs1_relation_kernel.py hs1_relational_growth.py hs1_relational_live.py hs1_restore_contact.py hs1_return_probe.py hs1_signed.py hs1_stream_live.py hs1_stream_parity.py hs1_stream_verify.py hs1_tone_repetition_read.py hs1_touch_available.py hs1_trace_read.py hs1_whole_live.py hs1_whole_rank.py hs1_writable.py hs1_write_read.py hs1_young_lv.py

### he (31)
he11_feedback_policy.py he12_decode.py he13_world_policy.py he16_ear.py he17_retrieval.py he18_continuity.py he19_lags.py he20_coverage.py he20_read.py he22_event_state.py he25_online.py he26_growth.py he26_read.py he27_action_support.py he28_motor_geometry.py he29_motor_fork.py he29_read.py he30_first_evidence.py he31_recurrent_pairs.py he32_native_forecast.py he33_native_relief.py he34_signed_forecast.py he35_order.py he36_recent_evidence.py he37_bound_evidence.py he38_read.py he38_recurrent_growth.py he38_restore_audit.py he38_training_pairs.py he38_young.py he8_native_state.py

### a (20)
a1_cache.py a1_channel.py[E] a1_data.py a1_goal.py a1_graded.py a1_greedy.py[E] a1_hold.py[E] a1_horizon.py[E] a1_latent.py a1_many.py[E] a1_option.py[E] a1_relief.py[E] a1_sf.py[E] a1_target.py a1_v3.py a1_vmap.py a2_moving_food.py[E] a2_oracle.py a2_view.py[E] a3_rooms.py[E]

### d (19)
d25_grain.py[E] d26_map.py[E] d27_confuse.py[E] d27_place.py[E] d28_shortcut.py[E] d29_landmarks.py[E] d30_travel.py[E] d31_travel_value.py[E] d32_reach.py[E] d32b_reach_map.py[E] d33_play_reach.py[E] d33b_map_reach.py[E] d33c_far_diag.py[E] d34_where_lost.py[E] d34b_organ_parts.py[E] d37_ledge.py[E] d38_agent.py[E] d39_choice.py[E] d6_dev.py

### nd (17)
nd1_alignment.py nd1_device.py nd1_full_read.py nd1_interval_accounting.py nd1_lineage_run.py nd1_post_rise.py nd1_run.py nd1_score.py nd1_swap.py nd1_touch_swap.py nd2_device.py nd2_nudge_bouts.py nd2_read.py nd2_run.py nd2_score.py nd2_tactile_fork.py nd2_touch_one.py

### open (13)
open_inverse_goal.py open_inverse_own_goal.py open_inverse_relief.py open_life.py[E] open_peer_behavior.py open_peer_cue_forks.py open_peer_cups.py open_peer_departure.py open_peer_optics.py open_peer_tracks.py open_peer_upbringing.py open_peer_visibility.py open_read.py[E]

### j (12)
j1_several_exam.py j1_visual.py j1b_forward.py j1c_practice.py j2_exam.py j2a_recovery.py j2b_object.py j2b_read.py j3_dev2.py j3_exam.py j4_exam.py j4_price.py

### au (9)
au1_whole.py au_active_life.py au_active_read.py au_answer_read.py au_self_life.py au_self_pack.py au_self_read.py au_sound_life.py au_sound_read.py

### sense (8)
sense_anchor.py[E] sense_channel_life.py sense_channel_read.py sense_coordinate_read.py sense_cue_read.py sense_dock_life.py sense_dock_read.py sense_relative_read.py

### bp (7)
bp1_batch_parity.py bp2_closed_loop.py bp3_reference.py bp4_incumbent.py bp5_restore.py bp6_growth.py bp7_timing.py

### ol (7)
ol3_free_transfer.py ol3_read.py ol3_viewer.py ol4_action_world.py ol5_memory_read.py ol6_case_transfer.py ol7_live_context.py

### serial (7)
serial_diagnosis.py serial_diagnosis_read.py serial_reconsider.py serial_reconsider_read.py serial_reversal_life.py serial_reversal_omission.py serial_reversal_read.py

### lesson (6)
lesson1.py lesson1_read.py lesson2.py lesson2_read.py lesson3.py lesson3_read.py

### mr (6)
mr0_reference.py mr1_budget.py mr1_live_bridge.py mr1_native_bridge.py mr1_trace_bridge.py mr_bridge_read.py

### pair (6)
pair_eye.py[E] pair_fork.py pair_gru.py[E] pair_life.py[E] pair_read.py[E] pair_world.py[E]

### s (6)
s0_roundtrip.py[E] s2_decode.py s2_magno.py s2_place.py s3_worlds.py[E] s4_kin.py[E]

### ask (5)
ask_body.py[E] ask_cost.py[E] ask_read.py[E] ask_turns_diag.py[E] ask_world.py[E]

### forward (5)
forward_lineage.py forward_lineage_read.py forward_reply.py forward_reply_read.py forward_retention_read.py

### touch (5)
touch_check.py[E] touch_transfer.py touch_transfer_life.py touch_transfer_read.py touch_transfer_restore.py

### device (4)
device_fault.py[E] device_move.py[E] device_pair.py[E] device_probe.py[E]

### em (4)
em_diag.py[E] em_life.py[E] em_read.py[E] em_upper_read.py[E]

### free (4)
free_life_steer.py free_life_transfer.py free_probe.py free_probe_read.py

### g (4)
g0_battery.py g1_price.py g2_dev.py g2_price.py

### rs (4)
rs1_block_phase_audit.py rs1_matched_horizon.py rs1_scale.py rs_dev_memory.py

### s5 (4)
s5_chain.py[E] s5_golden.py[U] s5_mind_card.py[E] s5_space.py[E]

### dc (3)
dc0_check.py dc1_native.py dc1_read.py

### event (3)
event_case_memory.py event_dock_life.py event_dock_read.py

### expect (3)
expect_fork.py[E] expect_split.py[E] expect_trust.py[E]

### full (3)
full_action_information.py full_action_pilot.py full_action_read.py

### k (3)
k1_knowing.py[E] k2_j3_own.py[E] k_width_price.py[E]

### lever (3)
lever2.py[E] lever_watch.py[E] lever_world.py[E]

### nr (3)
nr1_native.py nr2_held.py nr3_compare.py

### shared (3)
shared_orb_access.py shared_orb_life.py shared_orb_visibility.py

### space (3)
space_action_fork.py space_action_prediction.py space_scene_motor.py

### checkpoint (2)
checkpoint_wait_life.py checkpoint_wait_read.py

### core (2)
core_s2_read.py[E] core_s4.py[E]

### credit (2)
credit_audit.py credit_report.py

### i (2)
i0_pair.py i0_v12.py

### matched (2)
matched_audio_life.py matched_audio_read.py

### mc (2)
mc_status.py mc_valley_eco.py

### ml (2)
ml_live.py ml_loki.py

### mouth (2)
mouth_choose.py[E] mouth_reply.py[E]

### nonverbal (2)
nonverbal_native.py nonverbal_opportunity.py

### online (2)
online_time_life.py online_time_read.py

### rb (2)
rb1_build.py rb2_score_use.py

### recurrent (2)
recurrent_event_audit.py recurrent_event_read.py

### replay (2)
replay_credit.py replay_fork.py

### rolling (2)
rolling_free_life.py rolling_sound_life.py

### v (2)
v1_sarsa.py v2_view.py[E]

### wp (2)
wp_gru.py[E] wp_life.py[E]

### beacon (1)
beacon_read.py[E]

### c (1)
c7_price.py

### care (1)
care_world.py

### compact (1)
compact_life.py

### cost (1)
cost_cpu.py[E]

### cube (1)
cube_contact_check.py

### dark (1)
dark_room.py

### depth (1)
depth_read.py[E]

### dock (1)
dock_smoke.py

### drive (1)
drive_test.py[E]

### e (1)
e1_roam.py[E]

### fq (1)
fq0_after_outcome.py[E]

### joint (1)
joint_credit.py

### keep (1)
keep_being.py

### l (1)
l1_life.py[E]

### life (1)
life_parity.py

### lk (1)
lk1_loki_knows.py

### n (1)
n1_nurture.py[E]

### native (1)
native_being.py

### need (1)
need_fork.py[E]

### observe (1)
observe_screen.py

### oc (1)
oc1_contact.py

### offscreen (1)
offscreen_roll.py

### one (1)
one_mind_aba.py

### p (1)
p1a_place_value.py[E]

### rank (1)
rank_retention_read.py

### room (1)
room_live_view.py[E]

### sealed (1)
sealed.py

### shadow (1)
shadow_cue.py[E]

### smoke (1)
smoke_mc.py

### t (1)
t2_loki_fore.py

### tele (1)
tele_view.py[E]

### test (1)
test_joint_credit_life.py

### time (1)
time_rule.py[E]

### verify (1)
verify_independent_lineage.py

### voice (1)
voice_babble.py[E]

### walk (1)
walk_diag.py[E]

### witness (1)
witness_probe.py

## 4. Subfolders of tools/

| folder | files | size MB | tracked files | in closure |
|---|---|---|---|---|
| tools/creator | 9 | 0.2 | 8 | 1 |
| tools/laptop | 1 | 0.0 | 1 | 0 |
| tools/loki | 7 | 0.1 | 7 | 0 |
| tools/metacat_probe | 48 | 0.2 | 31 | 0 |
| tools/minedojo | 10 | 0.0 | 10 | 0 |
| tools/mineland | 7 | 0.1 | 6 | 0 |
| tools/results | 4521 | 369.4 | 3863 | 0 |
| tools/s5_probes | 45 | 0.1 | 0 | 41 |
| tools/wsl-bt-kernel | 7 | 0.0 | 7 | 0 |

## 13. Proposed split of tools/*.py: KEEP in place vs ARCHIVE tier A

KEEP = main-line closure + everything on export.py's copy list + everything glasses/ or atanor_os/ code imports + every file that imports a main-line module + everything modified on/after 2026-12-02 + infrastructure, and all that these import (transitively; name mentions in strings count as imports here, to be safe).
ARCHIVE tier A = the rest: no kept file imports or names them.

KEEP: 187 files. Reasons: on export.py copy list 93; imports a main-line module 67; main-line closure 14; modified on/after 2026-12-02 (outer-loop era) 5; needed by 5; used by 3
ARCHIVE tier A: 852 files, 2501 KB.

### 13a. Archive tier A by family

| family | files | KB | mtime range | kept files of the same family |
|---|---|---|---|---|
| ronata | 589 | 1630 | 12-01..12-01 | 0 |
| hs | 61 | 198 | 11-30..11-30 | 0 |
| he | 31 | 79 | 11-30..12-01 | 0 |
| nd | 17 | 56 | 11-30..12-01 | 0 |
| open | 11 | 24 | 11-30..11-30 | 2 |
| au | 9 | 22 | 11-30..11-30 | 0 |
| a | 7 | 39 | 11-24..11-24 | 13 |
| bp | 7 | 19 | 11-30..11-30 | 0 |
| ol | 7 | 18 | 11-30..11-30 | 0 |
| sense | 7 | 22 | 11-30..11-30 | 1 |
| serial | 7 | 17 | 11-30..11-30 | 0 |
| j | 6 | 11 | 11-30..12-01 | 9 |
| lesson | 6 | 43 | 12-01..12-01 | 0 |
| mr | 6 | 19 | 11-30..11-30 | 0 |
| forward | 5 | 8 | 11-30..11-30 | 0 |
| free | 4 | 14 | 11-30..12-01 | 0 |
| rs | 4 | 13 | 11-30..12-01 | 0 |
| touch | 4 | 11 | 11-30..11-30 | 1 |
| dc | 3 | 7 | 11-30..11-30 | 0 |
| event | 3 | 10 | 11-30..11-30 | 0 |
| full | 3 | 9 | 11-30..11-30 | 0 |
| nr | 3 | 12 | 11-30..11-30 | 0 |
| og | 3 | 17 | 12-01..12-01 | 67 |
| s | 3 | 15 | 11-24..11-24 | 3 |
| shared | 3 | 8 | 11-30..11-30 | 0 |
| space | 3 | 5 | 11-30..11-30 | 0 |
| checkpoint | 2 | 6 | 11-30..11-30 | 0 |
| credit | 2 | 3 | 11-30..11-30 | 0 |
| i | 2 | 18 | 11-26..11-26 | 0 |
| matched | 2 | 12 | 11-30..12-01 | 0 |
| mc | 2 | 4 | 11-22..11-23 | 0 |
| ml | 2 | 26 | 11-23..11-27 | 0 |
| nonverbal | 2 | 6 | 11-30..11-30 | 0 |
| online | 2 | 5 | 11-30..11-30 | 0 |
| rb | 2 | 6 | 11-30..11-30 | 0 |
| recurrent | 2 | 5 | 11-30..11-30 | 0 |
| replay | 2 | 12 | 11-23..11-30 | 0 |
| rolling | 2 | 4 | 11-30..11-30 | 0 |
| compact | 1 | 1 | 11-30..11-30 | 0 |
| cube | 1 | 1 | 11-30..11-30 | 0 |
| dock | 1 | 3 | 11-30..11-30 | 0 |
| joint | 1 | 1 | 11-30..11-30 | 0 |
| keep | 1 | 3 | 11-30..11-30 | 0 |
| life | 1 | 2 | 11-30..11-30 | 0 |
| lk | 1 | 5 | 11-26..11-26 | 0 |
| observe | 1 | 2 | 11-30..11-30 | 0 |
| oc | 1 | 2 | 11-30..11-30 | 0 |
| offscreen | 1 | 2 | 11-30..11-30 | 0 |
| rank | 1 | 2 | 11-30..11-30 | 0 |
| smoke | 1 | 6 | 11-22..11-22 | 1 |
| t | 1 | 4 | 11-26..11-26 | 0 |
| test | 1 | 1 | 11-30..11-30 | 0 |
| v | 1 | 4 | 11-24..11-24 | 1 |
| verify | 1 | 1 | 11-30..11-30 | 0 |

### 13b. Archive tier A, exact list
- **ronata** (589): ronata2_j1_once.py ronata2_plan.py ronata2_play_p1.py ronata2_play_p1a.py ronata2_play_p1d.py ronata2_play_p1e.py ronata2_play_p1f.py ronata2_play_p1h.py ronata2_play_p1i.py ronata2_play_p1m.py ronata2_play_p1r.py ronata2_play_p1v.py ronata2_windows.py ronata_active_choice_input.py ronata_active_code_choice.py ronata_active_continuations.py ronata_active_copy_probe.py ronata_active_fourth.py ronata_active_terminal.py ronata_adjacent_transfer.py ronata_ambiguous_delivery.py ronata_anonymous_history.py ronata_apprentice_coverage.py ronata_apprentice_forecast.py ronata_archive_interrupt.py ronata_assisted_rehearsal.py ronata_authored_forecast.py ronata_auto_history.py ronata_background_forecast.py ronata_background_history.py ronata_batch_question_history.py ronata_batch_readiness.py ronata_binding_audit.py ronata_binding_workshop.py ronata_blackbox_functions.py ronata_blank_examples.py ronata_blank_line.py ronata_blind_ports.py ronata_blind_retrieval.py ronata_c_feedback.py ronata_capsule_delivery_check.py ronata_capsule_drop_ack.py ronata_capsule_pupil.py ronata_carry_editor.py ronata_carry_work_file.py ronata_changed_toolbox.py ronata_check_calibration.py ronata_checked_edit.py ronata_checked_reuse.py ronata_choice_credit.py ronata_chosen_output.py ronata_chosen_output_credit.py ronata_clarification_cost.py ronata_clarification_feature_audit.py ronata_clarification_life.py ronata_clarification_read.py ronata_clarify_time.py ronata_classroom_edit_recall.py ronata_classroom_replay.py ronata_code_lesson.py ronata_column_resume.py ronata_columns.py ronata_columns_check.py ronata_command_history.py ronata_command_returns.py ronata_composed_choice.py ronata_composed_requests.py ronata_composed_work.py ronata_composed_writes.py ronata_compositional_witness.py ronata_conditional_csv_work.py ronata_conditional_lesson.py ronata_conditional_questions.py ronata_content_readiness.py ronata_continuation_states.py ronata_continuing_artifact.py ronata_continuing_gate.py ronata_continuing_workfile.py ronata_continuous_demo.py ronata_contrast_schedule.py ronata_copy_both.py ronata_copy_lesson.py ronata_copy_order.py ronata_copy_query_twins.py ronata_copy_readout.py ronata_copy_retention.py ronata_copy_source_class.py ronata_copy_twins.py ronata_counterfactual_runtime.py ronata_cross_function_retry.py ronata_cross_layout_recall.py ronata_cross_port.py ronata_cross_topic_repair.py ronata_csv_advisor.py ronata_csv_docking.py ronata_csv_job.py ronata_csv_policy_adapter.py ronata_csv_preference_reversal.py ronata_csv_recall.py ronata_csv_tables.py ronata_cue_gate.py ronata_damaged_judge.py ronata_delayed_request.py ronata_delayed_resumption.py ronata_demonstrated_supply.py ronata_differential_example.py ronata_direct_run_yoke.py ronata_display_intervention.py ronata_doc_assistance.py ronata_docked_work_history.py ronata_document_control.py ronata_document_upbringing.py ronata_document_visibility.py ronata_draft_practice.py ronata_edit_by_example.py ronata_edit_input_transfer.py ronata_editor_feedback_native.py ronata_editor_first_choice.py ronata_editor_timing.py ronata_effect_revaluation.py ronata_empirical_inspection.py ronata_empirical_questions.py ronata_endpoint_credit.py ronata_endpoint_delivery.py ronata_equality_class.py ronata_equivalent_declarations.py ronata_exchange_learning_audit.py ronata_executable_clarification.py ronata_executed_cache.py ronata_execution_error_class.py ronata_experienced_checks.py ronata_experiment_feed.py ronata_factored_tool_effects.py ronata_failed_edit_feedback.py ronata_fast_cost.py ronata_field_routing.py ronata_file_experience_graph.py ronata_file_job.py ronata_file_job_read.py ronata_file_resume.py ronata_final_output_work.py ronata_first_demonstration.py ronata_first_signal.py ronata_forecast_utility.py ronata_free_code.py ronata_free_editor.py ronata_free_file_commands.py ronata_free_opportunity.py ronata_free_terminal.py ronata_full_exchange_apprentice.py ronata_function_repair.py ronata_g0.py ronata_g1.py ronata_g10.py ronata_g11.py ronata_g11p.py ronata_g12.py ronata_g13.py ronata_g14.py ronata_g14o.py ronata_g15.py ronata_g16.py ronata_g17.py ronata_g18.py ronata_g19.py ronata_g2.py ronata_g20.py ronata_g21.py ronata_g22.py ronata_g23.py ronata_g24.py ronata_g24m.py ronata_g25.py ronata_g26.py ronata_g27.py ronata_g27_forms.py ronata_g28.py ronata_g29.py ronata_g29b.py ronata_g3.py ronata_g30.py ronata_g31.py ronata_g32.py ronata_g33.py ronata_g34.py ronata_g35.py ronata_g36.py ronata_g36u.py ronata_g37.py ronata_g38.py ronata_g39.py ronata_g4.py ronata_g40.py ronata_g40h.py ronata_g41.py ronata_g41r.py ronata_g41r_rank.py ronata_g42.py ronata_g43.py ronata_g44.py ronata_g44h.py ronata_g45.py ronata_g46.py ronata_g47.py ronata_g48.py ronata_g49.py ronata_g5.py ronata_g50.py ronata_g51.py ronata_g52.py ronata_g53.py ronata_g5p.py ronata_g6.py ronata_g7.py ronata_g8.py ronata_g9.py ronata_gain_probe.py ronata_generated_witness.py ronata_goal_induction.py ronata_goal_line_editor.py ronata_grounded_program.py ronata_header_docking.py ronata_hidden_source.py ronata_history_feasibility.py ronata_hybrid_edit.py ronata_hypotheses.py ronata_identifier_repairs.py ronata_imposed_run.py ronata_independent_names.py ronata_inferred_request.py ronata_inherited_edit.py ronata_integrated_request_01.py ronata_interleaved_lesson.py ronata_interrupted_cards.py ronata_interrupted_reuse.py ronata_interrupted_work.py ronata_intervening_write.py ronata_j1_card_cue.py ronata_jarvis_budget.py ronata_job_succession.py ronata_job_visible.py ronata_joint_lesson.py ronata_keyboard_graph.py ronata_keyboard_graph_body.py ronata_keyboard_imitation.py ronata_keyboard_output.py ronata_keyboard_play.py ronata_large_print.py ronata_late_request.py ronata_layout_visibility.py ronata_learn_clarification.py ronata_learn_first_question.py ronata_learn_repair_order.py ronata_learned_csv.py ronata_learned_csv_check.py ronata_learning_checkpoint_audit.py ronata_ledger_assistant.py ronata_ledger_dispatch.py ronata_ledger_receipt.py ronata_ledger_view.py ronata_line_effects.py ronata_line_retrieval.py ronata_list_batch.py ronata_list_jobs.py ronata_literal_equality.py ronata_literal_field_01.py ronata_literal_reading01.py ronata_literal_workshop_01.py ronata_live_name_inspection.py ronata_living_file_memory.py ronata_living_file_transfer.py ronata_local_docks.py ronata_logged_questions.py ronata_lookup_audit.py ronata_lookup_class.py ronata_lookup_retention.py ronata_loop_decomposition.py ronata_loop_job.py ronata_loop_transcript.py ronata_matched_adaptation.py ronata_matched_encounter.py ronata_matched_forecasts.py ronata_matched_novelty.py ronata_matched_trajectory.py ronata_message_repairs.py ronata_mixed_line_revision.py ronata_mixed_maintenance.py ronata_mixed_notation.py ronata_mixed_tools.py ronata_name_execution_cost.py ronata_named_lookup.py ronata_namespace_feedback.py ronata_native_body_return.py ronata_native_branch_support.py ronata_native_exposure.py ronata_native_field_01.py ronata_native_field_read.py ronata_native_forecast_identity.py ronata_native_goal_audit.py ronata_native_goal_pulse.py ronata_native_motorfork.py ronata_native_openfork.py ronata_native_opportunities.py ronata_native_place_goal.py ronata_native_plan_advice.py ronata_native_plan_execution.py ronata_native_resubmit.py ronata_native_terminal_free.py ronata_native_tool_play.py ronata_native_transition_notebook.py ronata_native_work_dock.py ronata_nonliteral_inspection.py ronata_notebook_binding.py ronata_notebook_continue.py ronata_notebook_inspection.py ronata_notebook_progress.py ronata_notebook_question.py ronata_notebook_repair.py ronata_notebook_repair_transfer.py ronata_notebook_reread.py ronata_notebook_rules.py ronata_notebook_teacher.py ronata_notebook_transcript.py ronata_numeric_binding_01.py ronata_numeric_binding_02.py ronata_numeric_forecast.py ronata_numeric_run_01.py ronata_numeric_transfer.py ronata_observed_goal_recall.py ronata_observed_history.py ronata_online_inspection.py ronata_online_reuse.py ronata_opaque_dock.py ronata_open_example.py ronata_open_value_memory.py ronata_operand_feedback.py ronata_optional_examples.py ronata_optional_execution.py ronata_optional_learned_query.py ronata_optional_repair_trace.py ronata_optional_terminal_probe.py ronata_order_class.py ronata_order_editor.py ronata_order_retries.py ronata_output_recall.py ronata_output_review.py ronata_output_score_controls.py ronata_own_edit_replay.py ronata_own_run_pages.py ronata_paid_regression.py ronata_paired_order.py ronata_paired_order_fresh.py ronata_paired_resume.py ronata_partial_feedback.py ronata_partial_room_return.py ronata_partner_confirm.py ronata_partner_input_audit.py ronata_past_edits.py ronata_pending_handoff.py ronata_pending_port.py ronata_pending_request.py ronata_persistent_output.py ronata_personal_motor.py ronata_physical_apply.py ronata_physical_opportunity.py ronata_port_recall.py ronata_portable_check.py ronata_portable_learning.py ronata_portable_memory.py ronata_portable_policy.py ronata_practice_retention.py ronata_prepare_native_choice.py ronata_print_class.py ronata_print_dispenser_examples.py ronata_print_display.py ronata_print_effect.py ronata_print_feedback.py ronata_print_first_apply.py ronata_print_lesson01.py ronata_print_need_twins.py ronata_print_practice.py ronata_print_preview_02.py ronata_print_target_twins.py ronata_print_transfer.py ronata_probe_input.py ronata_probe_to_edit.py ronata_program_audit.py ronata_program_capsule.py ronata_program_cards.py ronata_programming_notebook.py ronata_proposal_credit.py ronata_pupil_csv_delivery.py ronata_pupil_queries.py ronata_pupil_work_dock.py ronata_python_course.py ronata_python_reading01.py ronata_query_lesson.py ronata_query_pairs.py ronata_question_value.py ronata_r1.py ronata_r10.py ronata_r11.py ronata_r12.py ronata_r13.py ronata_r14.py ronata_r15.py ronata_r16.py ronata_r17.py ronata_r18.py ronata_r19.py ronata_r2.py ronata_r20.py ronata_r21.py ronata_r22.py ronata_r23.py ronata_r24.py ronata_r25.py ronata_r26.py ronata_r27.py ronata_r28.py ronata_r29.py ronata_r3.py ronata_r30.py ronata_r31.py ronata_r32.py ronata_r33.py ronata_r4.py ronata_r5.py ronata_r6.py ronata_r7.py ronata_r7_read.py ronata_r8.py ronata_r9.py ronata_reader_choice.py ronata_reader_name_lesson.py ronata_reader_rehearsal.py ronata_reader_routing.py ronata_reader_terminal.py ronata_reassignment.py ronata_reassignment_edit.py ronata_rebinding.py ronata_receipt_crash.py ronata_receipt_fork.py ronata_recipient.py ronata_recoverability.py ronata_recurring_csv.py ronata_relation_credit.py ronata_relation_switch.py ronata_rename_transfer.py ronata_renamed_trace.py ronata_repair_continuation.py ronata_repair_feedback.py ronata_repair_opportunity.py ronata_repair_signal.py ronata_repair_transfer.py ronata_repair_use.py ronata_replay_capacity.py ronata_replay_dictionary.py ronata_replay_prospect.py ronata_replay_query_read.py ronata_request_apply.py ronata_request_composition.py ronata_request_memory.py ronata_request_opportunity.py ronata_request_pixels.py ronata_requested_delivery.py ronata_requested_evidence.py ronata_reread.py ronata_resume_code.py ronata_resume_evidence.py ronata_resume_request.py ronata_resume_revision.py ronata_resume_search.py ronata_resumed_example.py ronata_resumption_interface.py ronata_retention_audit.py ronata_returned_handoff.py ronata_reusable_artifact.py ronata_reuse_operation.py ronata_reversible_repair.py ronata_review_transfer.py ronata_reviewed_csv.py ronata_room_call.py ronata_room_cue.py ronata_room_endpoint.py ronata_room_film.py ronata_room_forecast.py ronata_room_guided.py ronata_room_motor_transfer.py ronata_room_remote_native.py ronata_room_return_memory.py ronata_room_scene_handoff.py ronata_room_view_property.py ronata_router_bypass.py ronata_routing_transfer.py ronata_row_formatter.py ronata_row_resume.py ronata_row_work_sample.py ronata_run_content.py ronata_run_idle.py ronata_run_repairs.py ronata_run_specificity.py ronata_runtime_debug.py ronata_runtime_evidence.py ronata_screen_transfer.py ronata_second_card.py ronata_select_csv_review.py ronata_select_terminal_probe.py ronata_selective_execution.py ronata_selective_output.py ronata_selective_priors.py ronata_sequence_reuse.py ronata_sequential_reference.py ronata_shared_bytes.py ronata_silent_probe.py ronata_single_line_repair.py ronata_slot.py ronata_slot_replay.py ronata_soft_endpoint.py ronata_sparse_functions.py ronata_sqlite_command_transfer.py ronata_sqlite_evidence.py ronata_sqlite_native.py ronata_status_vocabulary.py ronata_stdout_byte.py ronata_stdout_contrast.py ronata_stdout_stream.py ronata_stock_transfer.py ronata_stream_edit.py ronata_stream_edit_correction.py ronata_streaming_effects.py ronata_streaming_induction.py ronata_submit_lesson.py ronata_substitution.py ronata_surface_cases.py ronata_task_evidence.py ronata_td_consequence.py ronata_td_route.py ronata_teach_names.py ronata_teacher_credit.py ronata_teacher_keyboard.py ronata_terminal_command_fork.py ronata_terminal_context.py ronata_terminal_effect.py ronata_terminal_live.py ronata_terminal_observability.py ronata_terminal_t1.py ronata_terminal_t1b.py ronata_terminal_t1c.py ronata_terminal_t1d.py ronata_terminal_t1v.py ronata_text_composition.py ronata_text_csv_check.py ronata_text_history.py ronata_text_reduction.py ronata_text_screen.py ronata_text_screen_wide.py ronata_three_inspections.py ronata_tool_program.py ronata_tool_revision.py ronata_transaction_revision.py ronata_transition_plan.py ronata_transition_reuse.py ronata_truth_lesson.py ronata_two_bindings_01.py ronata_two_edit_repair.py ronata_two_line_transfer.py ronata_two_name_reading.py ronata_two_step_control.py ronata_unlabeled_intake.py ronata_unseen_maps.py ronata_untyped_file_plans.py ronata_value_edits.py ronata_value_recombination.py ronata_value_repeat.py ronata_valve_pair.py ronata_variable_print_01.py ronata_variable_transfer.py ronata_verified_edits.py ronata_view_equivalence.py ronata_visible_apprentice.py ronata_visible_request.py ronata_visited_goal.py ronata_whole_draft_output.py ronata_whole_editor.py ronata_whole_gates.py ronata_worked_edits.py ronata_worked_run_handoff.py ronata_wrong_open_recovery.py
- **hs** (61): hs1_anchor.py hs1_anchor_quarters.py hs1_block_relation.py hs1_cohort_read.py hs1_command_fork.py hs1_consequence_fit.py hs1_contact_labels.py hs1_context_check.py hs1_continuous_live.py hs1_discover_anchor.py hs1_episode_binding.py hs1_episode_motor.py hs1_episode_permute.py hs1_event_coverage.py hs1_event_factors.py hs1_event_gru.py hs1_exposure.py hs1_exposure_read.py hs1_fault_read.py hs1_growth_resume_check.py hs1_hidden_audit.py hs1_hidden_decode.py hs1_hidden_live.py hs1_hidden_memory.py hs1_hidden_prediction.py hs1_history_score.py hs1_inner.py hs1_interaction.py hs1_joint.py hs1_joint_margin.py hs1_kh_read.py hs1_live_transfer.py hs1_local_rank.py hs1_matched_growth.py hs1_motor_forks.py hs1_native.py hs1_native_event_returns.py hs1_native_read.py hs1_paired_fault.py hs1_paired_read.py hs1_policy_growth.py hs1_recurrent_policy.py hs1_recurrent_read.py hs1_recurrent_return.py hs1_relation_kernel.py hs1_relational_growth.py hs1_relational_live.py hs1_restore_contact.py hs1_return_probe.py hs1_signed.py hs1_stream_live.py hs1_stream_parity.py hs1_stream_verify.py hs1_tone_repetition_read.py hs1_touch_available.py hs1_trace_read.py hs1_whole_live.py hs1_whole_rank.py hs1_writable.py hs1_write_read.py hs1_young_lv.py
- **he** (31): he11_feedback_policy.py he12_decode.py he13_world_policy.py he16_ear.py he17_retrieval.py he18_continuity.py he19_lags.py he20_coverage.py he20_read.py he22_event_state.py he25_online.py he26_growth.py he26_read.py he27_action_support.py he28_motor_geometry.py he29_motor_fork.py he29_read.py he30_first_evidence.py he31_recurrent_pairs.py he32_native_forecast.py he33_native_relief.py he34_signed_forecast.py he35_order.py he36_recent_evidence.py he37_bound_evidence.py he38_read.py he38_recurrent_growth.py he38_restore_audit.py he38_training_pairs.py he38_young.py he8_native_state.py
- **nd** (17): nd1_alignment.py nd1_device.py nd1_full_read.py nd1_interval_accounting.py nd1_lineage_run.py nd1_post_rise.py nd1_run.py nd1_score.py nd1_swap.py nd1_touch_swap.py nd2_device.py nd2_nudge_bouts.py nd2_read.py nd2_run.py nd2_score.py nd2_tactile_fork.py nd2_touch_one.py
- **open** (11): open_inverse_goal.py open_inverse_own_goal.py open_inverse_relief.py open_peer_behavior.py open_peer_cue_forks.py open_peer_cups.py open_peer_departure.py open_peer_optics.py open_peer_tracks.py open_peer_upbringing.py open_peer_visibility.py
- **au** (9): au1_whole.py au_active_life.py au_active_read.py au_answer_read.py au_self_life.py au_self_pack.py au_self_read.py au_sound_life.py au_sound_read.py
- **a** (7): a1_cache.py a1_goal.py a1_graded.py a1_latent.py a1_target.py a1_v3.py a1_vmap.py
- **bp** (7): bp1_batch_parity.py bp2_closed_loop.py bp3_reference.py bp4_incumbent.py bp5_restore.py bp6_growth.py bp7_timing.py
- **ol** (7): ol3_free_transfer.py ol3_read.py ol3_viewer.py ol4_action_world.py ol5_memory_read.py ol6_case_transfer.py ol7_live_context.py
- **sense** (7): sense_channel_life.py sense_channel_read.py sense_coordinate_read.py sense_cue_read.py sense_dock_life.py sense_dock_read.py sense_relative_read.py
- **serial** (7): serial_diagnosis.py serial_diagnosis_read.py serial_reconsider.py serial_reconsider_read.py serial_reversal_life.py serial_reversal_omission.py serial_reversal_read.py
- **j** (6): j1_visual.py j1b_forward.py j1c_practice.py j2a_recovery.py j2b_object.py j2b_read.py
- **lesson** (6): lesson1.py lesson1_read.py lesson2.py lesson2_read.py lesson3.py lesson3_read.py
- **mr** (6): mr0_reference.py mr1_budget.py mr1_live_bridge.py mr1_native_bridge.py mr1_trace_bridge.py mr_bridge_read.py
- **forward** (5): forward_lineage.py forward_lineage_read.py forward_reply.py forward_reply_read.py forward_retention_read.py
- **free** (4): free_life_steer.py free_life_transfer.py free_probe.py free_probe_read.py
- **rs** (4): rs1_block_phase_audit.py rs1_matched_horizon.py rs1_scale.py rs_dev_memory.py
- **touch** (4): touch_transfer.py touch_transfer_life.py touch_transfer_read.py touch_transfer_restore.py
- **dc** (3): dc0_check.py dc1_native.py dc1_read.py
- **event** (3): event_case_memory.py event_dock_life.py event_dock_read.py
- **full** (3): full_action_information.py full_action_pilot.py full_action_read.py
- **nr** (3): nr1_native.py nr2_held.py nr3_compare.py
- **og** (3): og1_cost.py og1b_plateau.py og2_family.py
- **s** (3): s2_decode.py s2_magno.py s2_place.py
- **shared** (3): shared_orb_access.py shared_orb_life.py shared_orb_visibility.py
- **space** (3): space_action_fork.py space_action_prediction.py space_scene_motor.py
- **checkpoint** (2): checkpoint_wait_life.py checkpoint_wait_read.py
- **credit** (2): credit_audit.py credit_report.py
- **i** (2): i0_pair.py i0_v12.py
- **matched** (2): matched_audio_life.py matched_audio_read.py
- **mc** (2): mc_status.py mc_valley_eco.py
- **ml** (2): ml_live.py ml_loki.py
- **nonverbal** (2): nonverbal_native.py nonverbal_opportunity.py
- **online** (2): online_time_life.py online_time_read.py
- **rb** (2): rb1_build.py rb2_score_use.py
- **recurrent** (2): recurrent_event_audit.py recurrent_event_read.py
- **replay** (2): replay_credit.py replay_fork.py
- **rolling** (2): rolling_free_life.py rolling_sound_life.py
- **compact** (1): compact_life.py
- **cube** (1): cube_contact_check.py
- **dock** (1): dock_smoke.py
- **joint** (1): joint_credit.py
- **keep** (1): keep_being.py
- **life** (1): life_parity.py
- **lk** (1): lk1_loki_knows.py
- **observe** (1): observe_screen.py
- **oc** (1): oc1_contact.py
- **offscreen** (1): offscreen_roll.py
- **rank** (1): rank_retention_read.py
- **smoke** (1): smoke_mc.py
- **t** (1): t2_loki_fore.py
- **test** (1): test_joint_credit_life.py
- **v** (1): v1_sarsa.py
- **verify** (1): verify_independent_lineage.py

### 13c. KEEP list with the reason for each
- tools/__init__.py: main-line closure
- tools/a1_channel.py: on export.py copy list
- tools/a1_data.py: needed by tools/room_live_view.py
- tools/a1_greedy.py: on export.py copy list
- tools/a1_hold.py: on export.py copy list
- tools/a1_horizon.py: on export.py copy list
- tools/a1_many.py: on export.py copy list
- tools/a1_option.py: on export.py copy list
- tools/a1_relief.py: on export.py copy list
- tools/a1_sf.py: on export.py copy list
- tools/a2_moving_food.py: on export.py copy list
- tools/a2_oracle.py: needed by tools/a2_moving_food.py
- tools/a2_view.py: on export.py copy list
- tools/a3_rooms.py: on export.py copy list
- tools/ask_body.py: on export.py copy list
- tools/ask_cost.py: on export.py copy list
- tools/ask_read.py: on export.py copy list
- tools/ask_turns_diag.py: on export.py copy list
- tools/ask_world.py: on export.py copy list
- tools/beacon_read.py: on export.py copy list
- tools/c7_price.py: imports a main-line module
- tools/care_world.py: imports a main-line module
- tools/core_c0.py: main-line closure
- tools/core_s2_read.py: on export.py copy list
- tools/core_s4.py: on export.py copy list
- tools/cost_cpu.py: on export.py copy list
- tools/d25_grain.py: on export.py copy list
- tools/d26_map.py: on export.py copy list
- tools/d27_confuse.py: on export.py copy list
- tools/d27_place.py: on export.py copy list
- tools/d28_shortcut.py: on export.py copy list
- tools/d29_landmarks.py: on export.py copy list
- tools/d30_travel.py: on export.py copy list
- tools/d31_travel_value.py: on export.py copy list
- tools/d32_reach.py: on export.py copy list
- tools/d32b_reach_map.py: on export.py copy list
- tools/d33_play_reach.py: on export.py copy list
- tools/d33b_map_reach.py: on export.py copy list
- tools/d33c_far_diag.py: on export.py copy list
- tools/d34_where_lost.py: on export.py copy list
- tools/d34b_organ_parts.py: on export.py copy list
- tools/d37_ledge.py: on export.py copy list
- tools/d38_agent.py: on export.py copy list
- tools/d39_choice.py: on export.py copy list
- tools/d6_dev.py: imports a main-line module
- tools/dark_room.py: modified on/after 2026-12-02 (outer-loop era)
- tools/depth_read.py: on export.py copy list
- tools/device_fault.py: on export.py copy list
- tools/device_move.py: on export.py copy list
- tools/device_pair.py: on export.py copy list
- tools/device_probe.py: on export.py copy list
- tools/drive_test.py: on export.py copy list
- tools/e1_roam.py: on export.py copy list
- tools/em_diag.py: on export.py copy list
- tools/em_life.py: on export.py copy list
- tools/em_read.py: on export.py copy list
- tools/em_upper_read.py: on export.py copy list
- tools/expect_fork.py: on export.py copy list
- tools/expect_split.py: on export.py copy list
- tools/expect_trust.py: on export.py copy list
- tools/fq0_after_outcome.py: on export.py copy list
- tools/g0_battery.py: imports a main-line module
- tools/g1_price.py: imports a main-line module
- tools/g2_dev.py: modified on/after 2026-12-02 (outer-loop era)
- tools/g2_price.py: modified on/after 2026-12-02 (outer-loop era)
- tools/j1_several_exam.py: imports a main-line module
- tools/j2_exam.py: imports a main-line module
- tools/j3_dev.py: main-line closure
- tools/j3_dev2.py: imports a main-line module
- tools/j3_dev3.py: main-line closure
- tools/j3_exam.py: imports a main-line module
- tools/j3_price.py: main-line closure
- tools/j4_exam.py: modified on/after 2026-12-02 (outer-loop era)
- tools/j4_price.py: imports a main-line module
- tools/k1_knowing.py: on export.py copy list
- tools/k2_j3_own.py: on export.py copy list
- tools/k_width_price.py: on export.py copy list
- tools/l1_life.py: on export.py copy list
- tools/lever2.py: on export.py copy list
- tools/lever_watch.py: on export.py copy list
- tools/lever_world.py: on export.py copy list
- tools/mouth_choose.py: on export.py copy list
- tools/mouth_reply.py: on export.py copy list
- tools/n1_nurture.py: on export.py copy list
- tools/native_being.py: needed by tools/open_life.py
- tools/need_fork.py: on export.py copy list
- tools/og3_room.py: main-line closure
- tools/og_aba.py: imports a main-line module
- tools/og_ask.py: main-line closure
- tools/og_ask_turns.py: on export.py copy list
- tools/og_both.py: imports a main-line module
- tools/og_carry.py: main-line closure
- tools/og_carry_pair.py: imports a main-line module
- tools/og_carry_unseen.py: imports a main-line module
- tools/og_colleague.py: on export.py copy list
- tools/og_controls.py: on export.py copy list
- tools/og_cross.py: imports a main-line module
- tools/og_cross_back.py: imports a main-line module
- tools/og_cross_read.py: imports a main-line module
- tools/og_days.py: imports a main-line module
- tools/og_days_gist.py: imports a main-line module
- tools/og_days_gistgrow.py: imports a main-line module
- tools/og_days_grow.py: used by glasses/being_core.py
- tools/og_days_keep.py: imports a main-line module
- tools/og_days_many.py: imports a main-line module
- tools/og_days_noslots.py: imports a main-line module
- tools/og_days_slotgrow.py: used by glasses/being_core.py
- tools/og_days_slots.py: imports a main-line module
- tools/og_days_slots_check.py: imports a main-line module
- tools/og_days_sparse.py: imports a main-line module
- tools/og_gen.py: imports a main-line module
- tools/og_j1_exam.py: imports a main-line module
- tools/og_j2_explore.py: imports a main-line module
- tools/og_job_cue.py: imports a main-line module
- tools/og_job_look.py: imports a main-line module
- tools/og_job_many.py: imports a main-line module
- tools/og_job_moved.py: imports a main-line module
- tools/og_job_recall.py: imports a main-line module
- tools/og_job_slots.py: imports a main-line module
- tools/og_many.py: imports a main-line module
- tools/og_one.py: used by glasses/being_core.py
- tools/og_one_asleft.py: imports a main-line module
- tools/og_one_blend_price.py: imports a main-line module
- tools/og_one_file_price.py: imports a main-line module
- tools/og_one_record_price.py: imports a main-line module
- tools/og_one_records.py: imports a main-line module
- tools/og_one_use_price.py: imports a main-line module
- tools/og_open.py: imports a main-line module
- tools/og_open_bycombo.py: imports a main-line module
- tools/og_open_harmvalue.py: imports a main-line module
- tools/og_open_invert.py: imports a main-line module
- tools/og_open_lampcheck.py: imports a main-line module
- tools/og_open_lampsplit.py: imports a main-line module
- tools/og_open_memoff.py: imports a main-line module
- tools/og_open_probe.py: imports a main-line module
- tools/og_open_readA.py: imports a main-line module
- tools/og_panel.py: main-line closure
- tools/og_prophet_being.py: imports a main-line module
- tools/og_prophet_price.py: imports a main-line module
- tools/og_quota.py: imports a main-line module
- tools/og_rehearse.py: imports a main-line module
- tools/og_sealed3.py: imports a main-line module
- tools/og_shown.py: imports a main-line module
- tools/og_shown_pair.py: imports a main-line module
- tools/og_shown_restart.py: imports a main-line module
- tools/og_third.py: imports a main-line module
- tools/og_turns.py: main-line closure
- tools/og_turns_aba.py: imports a main-line module
- tools/og_turns_pair.py: imports a main-line module
- tools/og_viewer.py: imports a main-line module
- tools/og_watched.py: imports a main-line module
- tools/og_whole.py: on export.py copy list
- tools/og_whole_slots.py: imports a main-line module
- tools/one_mind_aba.py: imports a main-line module
- tools/open_life.py: on export.py copy list
- tools/open_read.py: on export.py copy list
- tools/p1a_place_value.py: on export.py copy list
- tools/pair_eye.py: on export.py copy list
- tools/pair_fork.py: needed by tools/pair_life.py
- tools/pair_gru.py: on export.py copy list
- tools/pair_life.py: on export.py copy list
- tools/pair_read.py: on export.py copy list
- tools/pair_world.py: on export.py copy list
- tools/room_live_view.py: on export.py copy list
- tools/s0_roundtrip.py: on export.py copy list
- tools/s3_worlds.py: on export.py copy list
- tools/s4_kin.py: on export.py copy list
- tools/s5_ceilings.py: main-line closure
- tools/s5_chain.py: on export.py copy list
- tools/s5_conditions.py: main-line closure
- tools/s5_golden.py: imports a main-line module
- tools/s5_mind_card.py: on export.py copy list
- tools/s5_room_core.py: main-line closure
- tools/s5_space.py: on export.py copy list
- tools/sealed.py: modified on/after 2026-12-02 (outer-loop era)
- tools/sense_anchor.py: on export.py copy list
- tools/shadow_cue.py: on export.py copy list
- tools/smoke_main.py: main-line closure
- tools/tele_view.py: on export.py copy list
- tools/time_rule.py: on export.py copy list
- tools/touch_check.py: on export.py copy list
- tools/v2_view.py: on export.py copy list
- tools/voice_babble.py: on export.py copy list
- tools/walk_diag.py: on export.py copy list
- tools/witness_probe.py: needed by tools/s0_roundtrip.py
- tools/wp_gru.py: on export.py copy list
- tools/wp_life.py: on export.py copy list

### 13d. Non-python files directly in tools/
- au_active_protocol.md (1 KB, 11-30) named by kept code: 0
- au_self_protocol.md (1 KB, 11-30) named by kept code: 0
- au_sound_protocol.md (0 KB, 11-30) named by kept code: 0
- checkpoint_wait_protocol.md (1 KB, 11-30) named by kept code: 0
- event_dock_protocol.md (0 KB, 11-30) named by kept code: 0
- hs1_native_protocol.md (1 KB, 11-30) named by kept code: 0
- hs1_recurrent_protocol.md (0 KB, 11-30) named by kept code: 0
- joint_credit_protocol.md (0 KB, 11-30) named by kept code: 0
- keep_awake.ps1 (1 KB, 12-10) named by kept code: 0
- matched_audio_followup.md (0 KB, 11-30) named by kept code: 0
- matched_audio_protocol.md (1 KB, 11-30) named by kept code: 0
- mc_runs.sh (1 KB, 11-22) named by kept code: 0
- mc_runs2.sh (2 KB, 11-22) named by kept code: 0
- mcwatch.sh (0 KB, 11-22) named by kept code: 0
- mcworld.sh (0 KB, 11-22) named by kept code: 0
- ol3_replay.html (2 KB, 11-30) named by kept code: 0
- ol3_viewer.html (2 KB, 11-30) named by kept code: 0
- online_time_protocol.md (0 KB, 11-30) named by kept code: 0
- rank_retention_protocol.md (1 KB, 11-30) named by kept code: 0
- rank_retention_research.md (0 KB, 11-30) named by kept code: 0
- sense_dock_protocol.md (0 KB, 11-30) named by kept code: 0
- serial_reconsider_protocol.md (0 KB, 11-30) named by kept code: 0
- serial_reversal_protocol.md (1 KB, 11-30) named by kept code: 0

Check: kept files that import or name an archived file: 0

## 5. Files outside the closure that IMPORT main-line modules (downstream users; they keep working only if the main-line files stay at tools/)

77 files:
- tools/ask_turns_diag.py -> og_ask, og3_room, j3_dev3  (mtime 12-07 13:53)
- tools/c7_price.py -> og_ask, og3_room, og_carry, j3_dev3  (mtime 12-07 15:31)
- tools/care_world.py -> og_ask, og3_room  (mtime 12-07 22:21)
- tools/d6_dev.py -> og_ask, og3_room  (mtime 12-07 22:30)
- tools/g0_battery.py -> og3_room  (mtime 12-07 14:17)
- tools/g1_price.py -> og3_room  (mtime 12-07 22:05)
- tools/j1_several_exam.py -> og3_room  (mtime 12-07 03:08)
- tools/j2_exam.py -> og_carry  (mtime 12-07 13:20)
- tools/j3_dev2.py -> og_ask, og3_room  (mtime 12-07 15:28)
- tools/j3_exam.py -> og_ask, og3_room, og_carry, j3_dev3  (mtime 12-07 14:49)
- tools/j4_price.py -> og3_room, og_carry  (mtime 12-07 14:54)
- tools/k2_j3_own.py -> og_ask, og3_room, j3_dev3  (mtime 12-08 21:04)
- tools/k_width_price.py -> og_ask, og3_room, j3_dev3  (mtime 12-08 20:59)
- tools/og_aba.py -> og3_room, og_carry  (mtime 12-05 19:56)
- tools/og_ask_turns.py -> og_ask, og3_room, j3_dev3  (mtime 12-07 13:54)
- tools/og_both.py -> og3_room  (mtime 12-04 09:16)
- tools/og_carry_pair.py -> og3_room, og_carry  (mtime 12-05 12:41)
- tools/og_carry_unseen.py -> og3_room, og_carry  (mtime 12-05 12:42)
- tools/og_colleague.py -> og_ask, og3_room, og_carry  (mtime 12-05 17:13)
- tools/og_controls.py -> og3_room, og_carry  (mtime 12-05 13:51)
- tools/og_cross.py -> og3_room  (mtime 12-04 01:38)
- tools/og_cross_back.py -> og3_room  (mtime 12-04 09:15)
- tools/og_cross_read.py -> og3_room  (mtime 12-04 01:37)
- tools/og_days.py -> og3_room, og_carry  (mtime 12-05 22:55)
- tools/og_days_gist.py -> og3_room  (mtime 12-06 09:06)
- tools/og_days_gistgrow.py -> og3_room  (mtime 12-06 09:06)
- tools/og_days_grow.py -> og3_room, og_carry  (mtime 12-05 22:57)
- tools/og_days_keep.py -> og3_room  (mtime 12-06 08:40)
- tools/og_days_many.py -> og3_room  (mtime 12-06 00:31)
- tools/og_days_noslots.py -> og3_room  (mtime 12-06 07:22)
- tools/og_days_slotgrow.py -> og3_room  (mtime 12-06 05:38)
- tools/og_days_slots.py -> og3_room  (mtime 12-06 05:35)
- tools/og_days_slots_check.py -> og3_room  (mtime 12-06 07:16)
- tools/og_days_sparse.py -> og3_room  (mtime 12-06 01:09)
- tools/og_gen.py -> og3_room  (mtime 12-05 01:47)
- tools/og_j1_exam.py -> og3_room, og_carry  (mtime 12-05 20:17)
- tools/og_j2_explore.py -> og3_room, og_carry  (mtime 12-07 21:45)
- tools/og_job_cue.py -> og_ask, og3_room, og_carry, og_turns  (mtime 12-06 04:22)
- tools/og_job_look.py -> og3_room, og_carry, og_turns  (mtime 12-06 04:19)
- tools/og_job_many.py -> og3_room, og_carry, og_turns  (mtime 12-06 04:07)
- tools/og_job_moved.py -> og3_room, og_carry, og_turns  (mtime 12-06 04:15)
- tools/og_job_recall.py -> og3_room, og_carry, og_turns  (mtime 12-06 01:10)
- tools/og_job_slots.py -> og3_room, og_carry, og_turns  (mtime 12-06 04:22)
- tools/og_many.py -> og3_room  (mtime 12-04 20:31)
- tools/og_one.py -> og_ask, og3_room, og_carry, og_turns  (mtime 12-06 23:36)
- tools/og_one_asleft.py -> og3_room, og_carry  (mtime 12-06 13:12)
- tools/og_one_blend_price.py -> og3_room, og_carry  (mtime 12-06 19:08)
- tools/og_one_file_price.py -> og3_room, og_carry, og_turns  (mtime 12-06 10:20)
- tools/og_one_record_price.py -> og3_room  (mtime 12-06 10:21)
- tools/og_one_records.py -> og3_room, og_carry  (mtime 12-06 12:17)
- tools/og_one_use_price.py -> og3_room, og_carry, og_turns  (mtime 12-06 19:05)
- tools/og_open.py -> og3_room  (mtime 12-04 01:29)
- tools/og_open_bycombo.py -> og3_room  (mtime 12-02 23:59)
- tools/og_open_harmvalue.py -> og3_room  (mtime 12-04 01:27)
- tools/og_open_invert.py -> og3_room  (mtime 12-02 23:59)
- tools/og_open_lampcheck.py -> og3_room  (mtime 12-02 12:30)
- tools/og_open_lampsplit.py -> og3_room  (mtime 12-02 23:59)
- tools/og_open_memoff.py -> og3_room  (mtime 12-03 00:06)
- tools/og_open_probe.py -> og3_room  (mtime 12-02 23:59)
- tools/og_open_readA.py -> og3_room  (mtime 12-04 01:26)
- tools/og_prophet_being.py -> og3_room  (mtime 12-05 00:59)
- tools/og_prophet_price.py -> og3_room  (mtime 12-05 00:31)
- tools/og_quota.py -> og3_room, og_carry  (mtime 12-05 18:26)
- tools/og_rehearse.py -> og3_room  (mtime 12-05 02:22)
- tools/og_sealed3.py -> og3_room  (mtime 12-04 13:11)
- tools/og_shown.py -> og3_room  (mtime 12-05 01:50)
- tools/og_shown_pair.py -> og3_room  (mtime 12-05 11:14)
- tools/og_shown_restart.py -> og3_room  (mtime 12-05 09:40)
- tools/og_third.py -> og3_room  (mtime 12-04 15:53)
- tools/og_turns_aba.py -> og3_room, og_carry, og_turns  (mtime 12-05 21:12)
- tools/og_turns_pair.py -> og3_room, og_carry, og_turns  (mtime 12-05 21:10)
- tools/og_viewer.py -> og3_room  (mtime 12-02 00:25)
- tools/og_watched.py -> og3_room  (mtime 12-05 09:41)
- tools/og_whole.py -> og_ask, og3_room, og_carry, og_turns  (mtime 12-05 22:32)
- tools/og_whole_slots.py -> og_ask, og3_room, og_carry, og_turns  (mtime 12-06 02:26)
- tools/one_mind_aba.py -> og_carry  (mtime 12-06 23:46)
- tools/s5_mind_card.py -> og3_room, og_carry, s5_room_core  (mtime 12-10 22:06)

## 6. tools/*.py outside the closure but modified on or after 2026-12-08 (7): keep in place for now
- tools/core_s2_read.py  (12-09 20:20)
- tools/core_s4.py  (12-09 20:58)
- tools/k2_j3_own.py  (12-08 21:04)
- tools/k_width_price.py  (12-08 20:59)
- tools/s5_chain.py  (12-10 10:02)
- tools/s5_golden.py  (12-11 22:30)
- tools/s5_mind_card.py  (12-10 22:06)

## 7. Untracked files (316)

| directory | kind | files | size MB |
|---|---|---|---|
| glasses | .md | 1 | 0.00 |
| glasses/device_now_1816 | .sh | 3 | 0.00 |
| glasses/device_now_1816 | .tgz | 1 | 0.05 |
| glasses/review_1208 | .npz | 1 | 104.86 |
| glasses/review_1208 | .png | 1 | 0.47 |
| papers/luck_theory | .html | 2 | 0.18 |
| research_notes/아는 것에서 하는 것으로 | .md | 5 | 0.20 |
| research_notes/작은 뇌의 세 벽 넘기 | .md | 6 | 0.26 |
| tools | .py | 1 | 0.00 |
| tools/results/core_c0 | .jsonl | 120 | 1.18 |
| tools/results/og_cross | .json | 1 | 0.00 |
| tools/results/og_cross | .jsonl | 3 | 0.00 |
| tools/results/s5 | .json | 4 | 0.02 |
| tools/results/s5 | .jsonl | 58 | 0.61 |
| tools/results/s5 | .out | 62 | 0.70 |
| tools/results/s5 | .txt | 2 | 0.02 |
| tools/s5_probes | .py | 41 | 0.11 |
| tools/s5_probes | .sh | 4 | 0.00 |

Full list:
- glasses/RACE_CVE_ASSESSMENT_1211.md  (4 KB, 12-11 01:00)
- glasses/device_now_1816/code.tgz  (51 KB, 12-08 18:18)
- glasses/device_now_1816/life_ctl.sh  (1 KB, 12-07 06:47)
- glasses/device_now_1816/life_loop.sh  (3 KB, 12-07 09:47)
- glasses/device_now_1816/start_life.sh  (0 KB, 12-07 06:47)
- glasses/review_1208/pieces.png  (456 KB, 12-08 00:54)
- glasses/review_1208/pre_being_glass_20261208_0010.npz  (102400 KB, 12-08 00:56)
- papers/luck_theory/조판/paper.html  (109 KB, 12-10 22:19)
- papers/luck_theory/좁힌판/조판/paper.html  (66 KB, 12-10 22:29)
- research_notes/아는 것에서 하는 것으로/_BRIEF.md  (3 KB, 12-10 11:33)
- research_notes/아는 것에서 하는 것으로/carried_to_acting_development.md  (47 KB, 12-10 11:41)
- research_notes/아는 것에서 하는 것으로/prediction_to_action_machine_learning.md  (48 KB, 12-10 11:41)
- research_notes/아는 것에서 하는 것으로/prediction_to_action_neuroscience.md  (53 KB, 12-10 11:41)
- research_notes/아는 것에서 하는 것으로/same_different_comparison.md  (42 KB, 12-10 11:40)
- research_notes/작은 뇌의 세 벽 넘기/_BRIEF.md  (3 KB, 12-09 21:06)
- research_notes/작은 뇌의 세 벽 넘기/cumulative_biology.md  (43 KB, 12-09 21:12)
- research_notes/작은 뇌의 세 벽 넘기/cumulative_machine_learning.md  (48 KB, 12-09 21:13)
- research_notes/작은 뇌의 세 벽 넘기/holding_machine_learning.md  (53 KB, 12-09 21:14)
- research_notes/작은 뇌의 세 벽 넘기/holding_neuroscience.md  (51 KB, 12-09 21:12)
- research_notes/작은 뇌의 세 벽 넘기/unifying_theories_hypotheses.md  (55 KB, 12-09 21:13)
- tools/results/core_c0/c0_128_27301.jsonl  (5 KB, 12-08 21:46)
- tools/results/core_c0/c0_16_27301.jsonl  (6 KB, 12-08 21:35)
- tools/results/core_c0/c0_32_27301.jsonl  (6 KB, 12-08 21:41)
- tools/results/core_c0/c0_512_27301.jsonl  (1 KB, 12-08 21:36)
- tools/results/core_c0/c0_64_27300.jsonl  (0 KB, 12-08 21:18)
- tools/results/core_c0/c0_64_27301.jsonl  (6 KB, 12-08 21:43)
- tools/results/core_c0/c0b_128_27301.jsonl  (4 KB, 12-08 22:06)
- tools/results/core_c0/c0b_16_27301.jsonl  (6 KB, 12-08 22:05)
- tools/results/core_c0/c0b_32_27301.jsonl  (6 KB, 12-08 22:06)
- tools/results/core_c0/c0b_512_27301.jsonl  (1 KB, 12-08 22:01)
- tools/results/core_c0/c0b_64_27301.jsonl  (5 KB, 12-08 22:09)
- tools/results/core_c0/c0c_128_27301.jsonl  (8 KB, 12-08 22:43)
- tools/results/core_c0/c0c_32_27301.jsonl  (11 KB, 12-08 22:36)
- tools/results/core_c0/c0c_64_27300.jsonl  (1 KB, 12-08 22:09)
- tools/results/core_c0/c0c_64_27301.jsonl  (11 KB, 12-08 22:43)
- tools/results/core_c0/c0d_128_27301.jsonl  (4 KB, 12-08 22:39)
- tools/results/core_c0/c0d_32_27301.jsonl  (7 KB, 12-08 22:42)
- tools/results/core_c0/c0d_64_27301.jsonl  (6 KB, 12-08 22:44)
- tools/results/core_c0/c0e_128_27301.jsonl  (11 KB, 12-08 23:42)
- tools/results/core_c0/c0e_16_27301.jsonl  (11 KB, 12-08 23:12)
- tools/results/core_c0/c0e_32_27301.jsonl  (11 KB, 12-08 23:16)
- tools/results/core_c0/c0e_64_27300.jsonl  (2 KB, 12-08 22:41)
- tools/results/core_c0/c0e_64_27301.jsonl  (11 KB, 12-08 23:23)
- tools/results/core_c0/c0f_128_27301.jsonl  (11 KB, 12-09 00:34)
- tools/results/core_c0/c0f_128_27302.jsonl  (11 KB, 12-09 00:34)
- tools/results/core_c0/c0f_32_27301.jsonl  (11 KB, 12-09 00:14)
- tools/results/core_c0/c0f_32_27302.jsonl  (11 KB, 12-09 00:23)
- tools/results/core_c0/c0f_64_27301.jsonl  (11 KB, 12-09 00:34)
- tools/results/core_c0/c0f_64_27302.jsonl  (11 KB, 12-09 00:34)
- tools/results/core_c0/c10_64_27361.jsonl  (8 KB, 12-09 19:40)
- tools/results/core_c0/c10_64_27362.jsonl  (8 KB, 12-09 19:40)
- tools/results/core_c0/c10b_64_27381.jsonl  (8 KB, 12-09 19:51)
- tools/results/core_c0/c10b_64_27382.jsonl  (7 KB, 12-09 19:51)
- tools/results/core_c0/c11_64_27401.jsonl  (8 KB, 12-09 20:06)
- tools/results/core_c0/c11_64_27402.jsonl  (7 KB, 12-09 20:06)
- tools/results/core_c0/c12_64_27431.jsonl  (14 KB, 12-09 20:56)
- tools/results/core_c0/c12_64_27432.jsonl  (14 KB, 12-09 20:56)
- tools/results/core_c0/c12dev2_64_27421.jsonl  (8 KB, 12-09 20:31)
- tools/results/core_c0/c12dev2_64_27422.jsonl  (7 KB, 12-09 20:31)
- tools/results/core_c0/c12dev_64_27411.jsonl  (8 KB, 12-09 20:19)
- tools/results/core_c0/c12dev_64_27412.jsonl  (7 KB, 12-09 20:19)
- tools/results/core_c0/c13_64_27451.jsonl  (8 KB, 12-09 21:10)
- tools/results/core_c0/c13_64_27452.jsonl  (7 KB, 12-09 21:10)
- tools/results/core_c0/c14b_64_27501.jsonl  (8 KB, 12-09 21:54)
- tools/results/core_c0/c14b_64_27502.jsonl  (8 KB, 12-09 21:55)
- tools/results/core_c0/c14b_64_27503.jsonl  (8 KB, 12-09 21:55)
- tools/results/core_c0/c14b_64_27504.jsonl  (8 KB, 12-09 21:54)
- tools/results/core_c0/c14b_64_27505.jsonl  (7 KB, 12-09 21:55)
- tools/results/core_c0/c14b_64_27506.jsonl  (7 KB, 12-09 21:55)
- tools/results/core_c0/c14b_64_27507.jsonl  (7 KB, 12-09 21:55)
- tools/results/core_c0/c14b_64_27508.jsonl  (7 KB, 12-09 21:55)
- tools/results/core_c0/c14c_64_27511.jsonl  (8 KB, 12-09 21:54)
- tools/results/core_c0/c14c_64_27512.jsonl  (8 KB, 12-09 21:54)
- tools/results/core_c0/c14c_64_27513.jsonl  (8 KB, 12-09 21:54)
- tools/results/core_c0/c14c_64_27514.jsonl  (8 KB, 12-09 21:54)
- tools/results/core_c0/c14c_64_27515.jsonl  (7 KB, 12-09 21:54)
- tools/results/core_c0/c14c_64_27516.jsonl  (7 KB, 12-09 21:54)
- tools/results/core_c0/c14c_64_27517.jsonl  (7 KB, 12-09 21:54)
- tools/results/core_c0/c14c_64_27518.jsonl  (7 KB, 12-09 21:42)
- tools/results/core_c0/c15ach_64_27601.jsonl  (19 KB, 12-09 23:16)
- tools/results/core_c0/c15ach_64_27602.jsonl  (19 KB, 12-09 23:12)
- tools/results/core_c0/c15ach_64_27603.jsonl  (19 KB, 12-09 23:12)
- tools/results/core_c0/c15ach_64_27604.jsonl  (3 KB, 12-09 22:04)
- tools/results/core_c0/c15adf_64_27611.jsonl  (19 KB, 12-09 23:12)
- tools/results/core_c0/c15adf_64_27612.jsonl  (19 KB, 12-09 23:12)
- tools/results/core_c0/c15adf_64_27613.jsonl  (19 KB, 12-09 23:16)
- tools/results/core_c0/c15adf_64_27614.jsonl  (3 KB, 12-09 22:05)
- tools/results/core_c0/c15chD_64_27621.jsonl  (7 KB, 12-09 23:41)
- tools/results/core_c0/c15chD_64_27622.jsonl  (7 KB, 12-09 23:41)
- tools/results/core_c0/c15chD_64_27623.jsonl  (7 KB, 12-09 23:40)
- tools/results/core_c0/c15chG_64_27641.jsonl  (7 KB, 12-09 23:42)
- tools/results/core_c0/c15chG_64_27642.jsonl  (7 KB, 12-09 23:42)
- tools/results/core_c0/c15chG_64_27643.jsonl  (7 KB, 12-09 23:41)
- tools/results/core_c0/c15dfD_64_27631.jsonl  (7 KB, 12-09 23:41)
- tools/results/core_c0/c15dfD_64_27632.jsonl  (7 KB, 12-09 23:41)
- tools/results/core_c0/c15dfD_64_27633.jsonl  (7 KB, 12-09 23:40)
- tools/results/core_c0/c15dfG_64_27651.jsonl  (7 KB, 12-09 23:42)
- tools/results/core_c0/c15dfG_64_27652.jsonl  (7 KB, 12-09 23:41)
- tools/results/core_c0/c15dfG_64_27653.jsonl  (7 KB, 12-09 23:42)
- tools/results/core_c0/c16_64_28101.jsonl  (10 KB, 12-10 11:36)
- tools/results/core_c0/c16_64_28102.jsonl  (10 KB, 12-10 11:36)
- tools/results/core_c0/c17_64_28201.jsonl  (10 KB, 12-10 11:59)
- tools/results/core_c0/c17_64_28202.jsonl  (10 KB, 12-10 11:59)
- tools/results/core_c0/c18_64_28801.jsonl  (19 KB, 12-10 23:21)
- tools/results/core_c0/c18_64_28802.jsonl  (19 KB, 12-10 23:21)
- tools/results/core_c0/c18_64_28803.jsonl  (19 KB, 12-10 23:21)
- tools/results/core_c0/c18b_64_28811.jsonl  (19 KB, 12-10 23:56)
- tools/results/core_c0/c18b_64_28812.jsonl  (19 KB, 12-10 23:56)
- tools/results/core_c0/c18b_64_28813.jsonl  (19 KB, 12-10 23:56)
- tools/results/core_c0/c1m_64_27301.jsonl  (15 KB, 12-09 01:47)
- tools/results/core_c0/c1mv_64_27301.jsonl  (15 KB, 12-09 01:47)
- tools/results/core_c0/c1v_64_27301.jsonl  (15 KB, 12-09 01:33)
- tools/results/core_c0/c1v_64_27303.jsonl  (44 KB, 12-09 03:00)
- tools/results/core_c0/c2_64_27300.jsonl  (1 KB, 12-09 01:49)
- tools/results/core_c0/c2_64_27301.jsonl  (15 KB, 12-09 02:19)
- tools/results/core_c0/c2_64_27302.jsonl  (15 KB, 12-09 02:18)
- tools/results/core_c0/c2b_64_27301.jsonl  (15 KB, 12-09 02:50)
- tools/results/core_c0/c2b_64_27302.jsonl  (15 KB, 12-09 02:50)
- tools/results/core_c0/c5dev_det_64_27311.jsonl  (5 KB, 12-09 08:31)
- tools/results/core_c0/c5dev_flow_64_27311.jsonl  (5 KB, 12-09 08:31)
- tools/results/core_c0/c8_64_27321.jsonl  (7 KB, 12-09 11:33)
- tools/results/core_c0/c8_64_27322.jsonl  (8 KB, 12-09 11:33)
- tools/results/core_c0/c8a_64_27301.jsonl  (8 KB, 12-09 11:23)
- tools/results/core_c0/c8a_64_27302.jsonl  (7 KB, 12-09 11:23)
- tools/results/core_c0/c8dev_fade_64_27312.jsonl  (7 KB, 12-09 11:12)
- tools/results/core_c0/c8dev_one_64_27311.jsonl  (7 KB, 12-09 10:50)
- tools/results/core_c0/c8dev_play_64_27311.jsonl  (7 KB, 12-09 10:51)
- tools/results/core_c0/c8dev_surp1_64_27311.jsonl  (8 KB, 12-09 11:03)
- tools/results/core_c0/c8dev_surp3_64_27311.jsonl  (7 KB, 12-09 11:03)
- tools/results/core_c0/c9_64_27341.jsonl  (8 KB, 12-09 19:26)
- tools/results/core_c0/c9_64_27342.jsonl  (8 KB, 12-09 19:26)
- tools/results/core_c0/d2a_64_27801.jsonl  (4 KB, 12-09 22:28)
- tools/results/core_c0/d2a_64_27802.jsonl  (4 KB, 12-09 22:28)
- tools/results/core_c0/d2ba_64_27811.jsonl  (4 KB, 12-09 22:45)
- tools/results/core_c0/d2ba_64_27812.jsonl  (4 KB, 12-09 22:45)
- tools/results/core_c0/d2bf_64_27811.jsonl  (4 KB, 12-09 22:45)
- tools/results/core_c0/d2bf_64_27812.jsonl  (4 KB, 12-09 22:45)
- tools/results/core_c0/d2f_64_27801.jsonl  (4 KB, 12-09 22:28)
- tools/results/core_c0/d2f_64_27802.jsonl  (4 KB, 12-09 22:28)
- tools/results/core_c0/long/c1v_8000_copy.jsonl  (15 KB, 12-09 01:50)
- tools/results/og_cross/ask_turns_diag_being_ask_turns_26961.json  (1 KB, 12-08 20:58)
- tools/results/og_cross/k2_own_128_27201.jsonl  (0 KB, 12-08 21:19)
- tools/results/og_cross/k_width_128_27101.jsonl  (0 KB, 12-08 21:45)
- tools/results/og_cross/k_width_512_27101.jsonl  (0 KB, 12-08 21:43)
- tools/results/s5/a3_128_27961.jsonl  (10 KB, 12-10 07:15)
- tools/results/s5/a3_128_27962.jsonl  (10 KB, 12-10 07:15)
- tools/results/s5/a3b_128_27991.jsonl  (28 KB, 12-10 10:00)
- tools/results/s5/a3b_128_27992.jsonl  (28 KB, 12-10 10:01)
- tools/results/s5/a3c_128_28011.jsonl  (19 KB, 12-10 11:55)
- tools/results/s5/a3c_128_28012.jsonl  (19 KB, 12-10 11:55)
- tools/results/s5/a_128_27941.jsonl  (8 KB, 12-10 01:00)
- tools/results/s5/a_128_27942.jsonl  (8 KB, 12-10 01:00)
- tools/results/s5/a_128_27943.jsonl  (8 KB, 12-10 01:00)
- tools/results/s5/aa1_128_28321.jsonl  (4 KB, 12-11 22:29)
- tools/results/s5/b_128_28021.jsonl  (15 KB, 12-10 13:14)
- tools/results/s5/b_128_28022.jsonl  (15 KB, 12-10 13:14)
- tools/results/s5/c_128_28031.jsonl  (15 KB, 12-10 14:33)
- tools/results/s5/c_128_28032.jsonl  (15 KB, 12-10 14:34)
- tools/results/s5/chain_verdict.json  (0 KB, 12-10 11:55)
- tools/results/s5/conditions_after_h.json  (8 KB, 12-11 02:48)
- tools/results/s5/conditions_after_h.txt  (8 KB, 12-11 02:48)
- tools/results/s5/conditions_before_h.json  (8 KB, 12-11 00:03)
- tools/results/s5/conditions_before_h.txt  (8 KB, 12-11 00:03)
- tools/results/s5/conditions_read.json  (4 KB, 12-11 15:24)
- tools/results/s5/d1_128_28151.jsonl  (4 KB, 12-11 05:46)
- tools/results/s5/d_128_28041.jsonl  (8 KB, 12-10 15:24)
- tools/results/s5/d_128_28042.jsonl  (8 KB, 12-10 15:24)
- tools/results/s5/e_128_28051.jsonl  (13 KB, 12-10 16:58)
- tools/results/s5/e_128_28052.jsonl  (13 KB, 12-10 16:58)
- tools/results/s5/f_128_28061.jsonl  (4 KB, 12-10 17:29)
- tools/results/s5/f_128_28062.jsonl  (4 KB, 12-10 17:29)
- tools/results/s5/g3_128_28091.jsonl  (15 KB, 12-10 23:48)
- tools/results/s5/g3_128_28092.jsonl  (15 KB, 12-10 23:50)
- tools/results/s5/g3read_128_28191.jsonl  (1 KB, 12-10 23:51)
- tools/results/s5/g3read_128_28192.jsonl  (1 KB, 12-10 23:52)
- tools/results/s5/golden_lived_far_128_4242.jsonl  (? KB, ?)
- tools/results/s5/h_128_28101.jsonl  (15 KB, 12-11 02:36)
- tools/results/s5/h_128_28102.jsonl  (15 KB, 12-11 02:40)
- tools/results/s5/i2_128_28121.jsonl  (15 KB, 12-11 03:10)
- tools/results/s5/i_128_28111.jsonl  (10 KB, 12-11 00:33)
- tools/results/s5/i_128_28112.jsonl  (13 KB, 12-11 06:58)
- tools/results/s5/k5_128_28141.jsonl  (4 KB, 12-11 05:21)
- tools/results/s5/k9_128_28142.jsonl  (4 KB, 12-11 05:21)
- tools/results/s5/l0_128_28162.jsonl  (5 KB, 12-11 07:24)
- tools/results/s5/l1_128_28161.jsonl  (5 KB, 12-11 06:33)
- tools/results/s5/m0_128_28172.jsonl  (10 KB, 12-11 09:08)
- tools/results/s5/m1_128_28171.jsonl  (10 KB, 12-11 09:06)
- tools/results/s5/m3_128_28184.jsonl  (10 KB, 12-11 12:41)
- tools/results/s5/n1_128_28181.jsonl  (10 KB, 12-11 11:10)
- tools/results/s5/n2_128_28182.jsonl  (10 KB, 12-11 11:12)
- tools/results/s5/n3_128_28183.jsonl  (10 KB, 12-11 12:34)
- tools/results/s5/o1_128_28191.jsonl  (10 KB, 12-11 15:20)
- tools/results/s5/p1_128_28201.jsonl  (5 KB, 12-11 18:00)
- tools/results/s5/q1_128_28211.jsonl  (0 KB, 12-11 18:30)
- tools/results/s5/r1_128_28221.jsonl  (10 KB, 12-11 20:31)
- tools/results/s5/run_a2_27951.out  (8 KB, 12-10 01:56)
- tools/results/s5/run_a2_27952.out  (8 KB, 12-10 01:56)
- tools/results/s5/run_a3_1.out  (10 KB, 12-10 07:15)
- tools/results/s5/run_a3_2.out  (10 KB, 12-10 07:15)
- tools/results/s5/run_a3b_1.out  (28 KB, 12-10 10:00)
- tools/results/s5/run_a3b_2.out  (28 KB, 12-10 10:01)
- tools/results/s5/run_a3c_1.out  (19 KB, 12-10 11:55)
- tools/results/s5/run_a3c_2.out  (19 KB, 12-10 11:55)
- tools/results/s5/run_a_27941.out  (8 KB, 12-10 01:00)
- tools/results/s5/run_a_27942.out  (8 KB, 12-10 01:00)
- tools/results/s5/run_a_27943.out  (8 KB, 12-10 01:00)
- tools/results/s5/run_aa1.out  (4 KB, 12-11 22:29)
- tools/results/s5/run_b_1.out  (15 KB, 12-10 13:14)
- tools/results/s5/run_b_2.out  (15 KB, 12-10 13:14)
- tools/results/s5/run_c_1.out  (15 KB, 12-10 14:33)
- tools/results/s5/run_c_2.out  (15 KB, 12-10 14:34)
- tools/results/s5/run_d1.out  (4 KB, 12-11 05:46)
- tools/results/s5/run_d_1.out  (8 KB, 12-10 15:24)
- tools/results/s5/run_d_2.out  (8 KB, 12-10 15:24)
- tools/results/s5/run_e_1.out  (13 KB, 12-10 16:58)
- tools/results/s5/run_e_2.out  (13 KB, 12-10 16:58)
- tools/results/s5/run_f_1.out  (4 KB, 12-10 17:29)
- tools/results/s5/run_f_2.out  (4 KB, 12-10 17:29)
- tools/results/s5/run_g2_1.out  (15 KB, 12-10 20:42)
- tools/results/s5/run_g2_2.out  (15 KB, 12-10 20:42)
- tools/results/s5/run_g3_1.out  (15 KB, 12-10 23:48)
- tools/results/s5/run_g3_2.out  (15 KB, 12-10 23:50)
- tools/results/s5/run_g_1.out  (8 KB, 12-10 18:40)
- tools/results/s5/run_g_2.out  (8 KB, 12-10 18:39)
- tools/results/s5/run_h_1.out  (15 KB, 12-11 02:36)
- tools/results/s5/run_h_2.out  (15 KB, 12-11 02:40)
- tools/results/s5/run_i2_1.out  (15 KB, 12-11 03:10)
- tools/results/s5/run_i_1.out  (11 KB, 12-11 00:33)
- tools/results/s5/run_i_2.out  (13 KB, 12-11 06:58)
- tools/results/s5/run_j_1.out  (11 KB, 12-11 04:45)
- tools/results/s5/run_j_2.out  (11 KB, 12-11 04:49)
- tools/results/s5/run_k5.out  (4 KB, 12-11 05:21)
- tools/results/s5/run_k9.out  (4 KB, 12-11 05:21)
- tools/results/s5/run_l0.out  (6 KB, 12-11 07:24)
- tools/results/s5/run_m0.out  (11 KB, 12-11 09:08)
- tools/results/s5/run_m1.out  (11 KB, 12-11 09:06)
- tools/results/s5/run_m3.out  (11 KB, 12-11 12:41)
- tools/results/s5/run_n1.out  (11 KB, 12-11 11:10)
- tools/results/s5/run_n2.out  (11 KB, 12-11 11:12)
- tools/results/s5/run_n3.out  (11 KB, 12-11 12:34)
- tools/results/s5/run_o1.out  (11 KB, 12-11 15:20)
- tools/results/s5/run_p1.out  (6 KB, 12-11 18:00)
- tools/results/s5/run_q1.out  (0 KB, 12-11 18:30)
- tools/results/s5/run_r1.out  (11 KB, 12-11 20:31)
- tools/results/s5/run_s1.out  (23 KB, 12-11 18:56)
- tools/results/s5/run_u1.out  (23 KB, 12-11 19:55)
- tools/results/s5/run_v1.out  (5 KB, 12-11 20:28)
- tools/results/s5/run_w1.out  (5 KB, 12-11 20:51)
- tools/results/s5/run_w2.out  (5 KB, 12-11 20:51)
- tools/results/s5/run_x1.out  (5 KB, 12-11 21:17)
- tools/results/s5/run_x2.out  (1 KB, 12-11 20:55)
- tools/results/s5/run_x3.out  (5 KB, 12-11 21:48)
- tools/results/s5/run_x4.out  (5 KB, 12-11 21:49)
- tools/results/s5/run_y1.out  (10 KB, 12-11 21:57)
- tools/results/s5/run_y2.out  (1 KB, 12-11 22:00)
- tools/results/s5/run_z1.out  (8 KB, 12-11 22:29)
- tools/results/s5/run_z2.out  (8 KB, 12-11 22:30)
- tools/results/s5/s1_128_28231.jsonl  (23 KB, 12-11 18:56)
- tools/results/s5/u1_128_28241.jsonl  (23 KB, 12-11 19:55)
- tools/results/s5/v1_128_28251.jsonl  (5 KB, 12-11 20:28)
- tools/results/s5/w1_128_28261.jsonl  (5 KB, 12-11 20:51)
- tools/results/s5/w2_128_28262.jsonl  (5 KB, 12-11 20:51)
- tools/results/s5/x1_128_28271.jsonl  (5 KB, 12-11 21:17)
- tools/results/s5/x2_128_28272.jsonl  (1 KB, 12-11 20:55)
- tools/results/s5/x3_128_28291.jsonl  (5 KB, 12-11 21:48)
- tools/results/s5/x4_128_28292.jsonl  (5 KB, 12-11 21:49)
- tools/results/s5/y1_128_28281.jsonl  (10 KB, 12-11 21:57)
- tools/results/s5/y2_128_28311.jsonl  (1 KB, 12-11 22:00)
- tools/results/s5/z1_128_28301.jsonl  (8 KB, 12-11 22:29)
- tools/results/s5/z2_128_28302.jsonl  (8 KB, 12-11 22:30)
- tools/s5_golden.py  (4 KB, 12-11 22:30)
- tools/s5_probes/acts.py  (1 KB, 12-11 22:29)
- tools/s5_probes/afterstate.py  (4 KB, 12-11 22:29)
- tools/s5_probes/ask_need.py  (2 KB, 12-11 22:29)
- tools/s5_probes/ask_price.py  (2 KB, 12-11 22:29)
- tools/s5_probes/back_oracle.py  (1 KB, 12-11 22:30)
- tools/s5_probes/curve.py  (1 KB, 12-11 22:29)
- tools/s5_probes/dark.py  (1 KB, 12-11 22:29)
- tools/s5_probes/diag_act.py  (3 KB, 12-11 22:29)
- tools/s5_probes/dither.py  (2 KB, 12-11 22:29)
- tools/s5_probes/dither2.py  (2 KB, 12-11 22:29)
- tools/s5_probes/effect.py  (2 KB, 12-11 22:29)
- tools/s5_probes/far_price.py  (3 KB, 12-11 22:29)
- tools/s5_probes/fqi.py  (3 KB, 12-11 22:29)
- tools/s5_probes/gradcos.py  (2 KB, 12-11 22:30)
- tools/s5_probes/handover.py  (2 KB, 12-11 22:29)
- tools/s5_probes/handover2.py  (2 KB, 12-11 22:29)
- tools/s5_probes/hold_learn.py  (5 KB, 12-11 22:29)
- tools/s5_probes/hold_live.py  (8 KB, 12-11 22:29)
- tools/s5_probes/holdview.py  (3 KB, 12-11 22:29)
- tools/s5_probes/idle.py  (1 KB, 12-11 22:30)
- tools/s5_probes/imagine.py  (2 KB, 12-11 22:29)
- tools/s5_probes/inflate.py  (2 KB, 12-11 22:29)
- tools/s5_probes/locate.py  (2 KB, 12-11 22:29)
- tools/s5_probes/locate2.py  (3 KB, 12-11 22:29)
- tools/s5_probes/margin.py  (3 KB, 12-11 22:29)
- tools/s5_probes/parts.py  (2 KB, 12-11 22:29)
- tools/s5_probes/patch_lam.py  (1 KB, 12-11 22:29)
- tools/s5_probes/patch_skip.py  (2 KB, 12-11 22:29)
- tools/s5_probes/price_near.py  (1 KB, 12-11 22:29)
- tools/s5_probes/price_revise.py  (2 KB, 12-11 22:29)
- tools/s5_probes/probe_bearing.py  (2 KB, 12-11 22:29)
- tools/s5_probes/probe_col.py  (1 KB, 12-11 22:29)
- tools/s5_probes/probe_in.py  (1 KB, 12-11 22:30)
- tools/s5_probes/probe_job.py  (2 KB, 12-11 22:29)
- tools/s5_probes/probe_mlp.py  (2 KB, 12-11 22:29)
- tools/s5_probes/read_revise.py  (2 KB, 12-11 22:29)
- tools/s5_probes/read_revise2.py  (2 KB, 12-11 22:29)
- tools/s5_probes/run_g.sh  (0 KB, 12-11 22:30)
- tools/s5_probes/run_m.sh  (0 KB, 12-11 22:30)
- tools/s5_probes/run_m2.sh  (0 KB, 12-11 22:30)
- tools/s5_probes/run_wx.sh  (0 KB, 12-11 22:30)
- tools/s5_probes/s6_price.py  (2 KB, 12-11 22:30)
- tools/s5_probes/timing.py  (1 KB, 12-11 22:29)
- tools/s5_probes/twin.py  (3 KB, 12-11 22:29)
- tools/s5_probes/units.py  (2 KB, 12-11 22:30)

## 8. Ignored by .gitignore (not __pycache__): 3432 entries
| path | files | size MB |
|---|---|---|
| atanor_os/results/lifegen-compose-eval45-90d/ | 85621 | 4519.4 |
| atanor_os/results/lifegen-eval46-90d/ | 71833 | 4021.3 |
| atanor_os/results/lifegen-eval2/ | 19129 | 403.4 |
| glasses/relay-android/dist/ | 36 | 400.6 |
| atanor_os/results/lifegen-eval3/ | 18832 | 299.0 |
| apps/glasses-finger/app/ | 222 | 210.4 |
| glasses/backups/20261207_eve/ | 38 | 188.4 |
| glasses/relay-android/settings-opener/ | 549 | 171.9 |
| atanor_os/results/lifegen-dev1-v6/ | 3763 | 164.0 |
| atanor_os/results/lifegen-dev1-v7/ | 4300 | 147.8 |
| atanor_os/results/lifegen-dev1-v8/ | 4026 | 147.3 |
| atanor_os/results/lifegen-dev1-v4/ | 3712 | 139.3 |
| atanor_os/results/lifegen-dev1-v3/ | 3084 | 138.1 |
| atanor_os/results/lifegen-dev1-v9/ | 3942 | 137.1 |
| atanor_os/results/lifegen-dev1-v5/ | 3790 | 124.7 |
| glasses/night_work/ | 114 | 121.6 |
| atanor_os/results/lifegen-dev1_v3/ | 3724 | 106.0 |
| glasses/backups/bench_out/ | 35 | 82.1 |
| glasses/backups/20261208_1816/ | 16 | 81.3 |
| glasses/backups/20261208_noon/ | 31 | 77.9 |
| atanor_os/results/p8b/ | 41575 | 77.9 |
| glasses/backups/20261209_1910/ | 50 | 77.2 |
| tools/results/s5/*.pt | 54 | 76.4 |
| tools/results/og_cross/*.pt | 88 | 73.4 |
| glasses/backups/20261209_2020/ | 23 | 73.1 |
| glasses/backups/20261208_1920/ | 13 | 70.9 |
| glasses/backups/20261208_1405/ | 12 | 70.3 |
| glasses/day_test/ | 28 | 68.5 |
| glasses/backups/20261207_night/ | 12 | 67.9 |
| glasses/backups/20261206/ | 15 | 67.1 |
| glasses/night_dry/ | 13 | 65.4 |
| glasses/home/ | 10 | 64.8 |
| glasses/backups/20261208_snap/ | 8 | 63.7 |
| glasses/device_mem_1207/ | 6 | 63.6 |
| glasses/backups/20261208_0709/ | 6 | 63.2 |
| glasses/real_mem/ | 4 | 63.0 |
| glasses/real_mem_work/ | 3 | 63.0 |
| atanor_os/results/viewlife-drift-eval23-90d/ | 2659 | 52.7 |
| atanor_os/results/p8-test/ | 21880 | 37.6 |
| glasses/backups/20261208_stills2/ | 35 | 35.8 |
| glasses/*.pt | 16 | 31.0 |
| atanor_os/runs/ollama/ | 7 | 26.9 |
| atanor_os/results/p2-h2-01/*.sqlite | 31 | 20.0 |
| glasses/relay-android/app/ | 204 | 19.2 |
| atanor_os/results/p7-eval-01/ | 2838 | 19.0 |
| atanor_os/results/p1-test-02/*.sqlite | 21 | 18.7 |
| atanor_os/results/p1-test-01/*.sqlite | 5 | 18.5 |
| glasses/backups/20261208_stills3/ | 21 | 16.9 |
| atanor_os/results/lifegen-dev1-v1/ | 332 | 16.4 |
| atanor_os/results/p1-test-03-scarce-rerun/*.sqlite | 16 | 15.0 |
| atanor_os/results/p1-test-03-scarce/*.sqlite | 16 | 14.9 |
| atanor_os/results/p1-test-03-contrast/*.sqlite | 16 | 14.7 |
| glasses/backups/20261208_stills/ | 13 | 14.5 |
| glasses/backups/20261211/ | 20 | 14.2 |
| atanor_os/results/p1-test-02-adapt/*.sqlite | 16 | 13.9 |
| atanor_os/results/h6-train/ | 835 | 13.0 |
| tools/results/core_c0/*.pt | 119 | 13.0 |
| glasses/backups/20261209/ | 20 | 12.9 |
| atanor_os/results/p6-eval-01/ | 2374 | 12.8 |
| atanor_os/results/p9/ | 1942 | 11.6 |
| atanor_os/results/lifegen-dev1-v2/ | 216 | 10.6 |
| glasses/backups/20261210/ | 14 | 10.2 |
| glasses/backups/20261208/ | 15 | 8.8 |
| atanor_os/results/p5-h4-fs-control/*.sqlite | 11 | 8.5 |
| apps/glasses-link-bridge/app/ | 239 | 8.5 |
| atanor_os/results/p5-h4-fs-target/*.sqlite | 11 | 8.2 |
| glasses/backups/20261207/ | 16 | 8.1 |
| glasses/relay-android/glass-eye/ | 206 | 7.9 |
| apps/glasses-finger/app/*.task | 1 | 7.8 |
| atanor_os/results/p3-view-01/*.sqlite | 16 | 7.8 |
| glasses/relay-android/rollback/ | 3 | 7.6 |
| apps/glasses-night-vision/app/ | 179 | 7.2 |
| atanor_os/runs/replay/*.sqlite | 15 | 6.6 |
| atanor_os/results/p7-eval-01/*.sqlite | 180 | 6.5 |
| atanor_os/results/p6-eval-01/*.sqlite | 180 | 6.3 |
| tools/results/og_open/*.pt | 5 | 5.5 |
| glasses/backups/finger_cells_20261209/ | 96 | 5.5 |
| atanor_os/results/p6-train/ | 523 | 5.4 |
| atanor_os/results/h6-dev/ | 586 | 5.1 |
| glasses/backups/20261208_m2c/*.npz | 1 | 5.0 |
| glasses/*.log | 3 | 5.0 |
| docs_tmp/mouth/ | 12 | 4.7 |
| atanor_os/results/p5-h4-view-target/*.sqlite | 11 | 4.7 |
| glasses/backups/20261208_commute/ | 4 | 4.3 |
| atanor_os/runs/p6-train-round5/ | 453 | 4.3 |
| atanor_os/results/p5-h4-view-control/*.sqlite | 11 | 4.3 |
| tools/results/og3/*.pt | 11 | 4.1 |
| atanor_os/runs/p4_long_local/*.sqlite | 1 | 3.7 |
| glasses/backups/20261208_0010/ | 4 | 3.6 |
| glasses/wall1/*.pt | 6 | 3.1 |
| atanor_os/runs/dev1/*.sqlite | 2 | 2.9 |
| evidence/developmental-native-acquisition-v1/*.sqlite-shm | 84 | 2.8 |
| glasses/relay-android/.gradle/ | 23 | 2.5 |
| atanor_os/results/p7-dev/ | 276 | 2.5 |
| atanor_os/runs/p6-dev/ | 354 | 2.0 |
| atanor_os/runs/p6-dev-round5/ | 354 | 1.8 |
| tools/results/core_c0/*.out | 127 | 1.3 |
| atanor_os/runs/regress2/*.sqlite | 2 | 1.3 |
| tools/results/rs1/*.pt | 3 | 1.0 |
| atanor_os/runs/regress3_s2/*.sqlite | 1 | 0.9 |
| atanor_os/runs/regress4_p1-test-02_s2/*.sqlite | 1 | 0.9 |
| atanor_os/runs/regress4b_p1-test-02_s2/*.sqlite | 1 | 0.9 |
| glasses/backups/20261208_mouthspeak/ | 10 | 0.9 |
| atanor_os/runs/p6-dev-round5/*.sqlite | 24 | 0.9 |
| atanor_os/runs/p6-dev/*.sqlite | 24 | 0.9 |
| apps/glasses-link-bridge/.gradle/ | 23 | 0.8 |
| atanor_os/runs/p4_crash_local/*.sqlite | 1 | 0.8 |
| apps/glasses-link-bridge/private/ | 2 | 0.7 |
| atanor_os/runs/view_dev4/*.sqlite | 3 | 0.6 |
| atanor_os/runs/view_dev/*.sqlite | 3 | 0.6 |
| atanor_os/runs/view_dev4b/*.sqlite | 3 | 0.5 |
| atanor_os/runs/view_dev2/*.sqlite | 3 | 0.5 |
| atanor_os/runs/regress3_s1/*.sqlite | 1 | 0.4 |
| atanor_os/runs/regress4_p1-test-02_s1/*.sqlite | 1 | 0.4 |
| atanor_os/runs/regress4b_p1-test-02_s1/*.sqlite | 1 | 0.4 |
| atanor_os/runs/regress_C/*.sqlite | 1 | 0.4 |
| atanor_os/runs/oracle_test/*.sqlite | 1 | 0.4 |
| atanor_os/runs/oracle_test_v2/*.sqlite | 1 | 0.4 |
| atanor_os/runs/regress4_p1-test-03-contrast_s1/*.sqlite | 1 | 0.4 |
| atanor_os/runs/regress4_p1-test-03-contrast_s3/*.sqlite | 1 | 0.4 |
| atanor_os/runs/regress4b_p1-test-03-contrast_s1/*.sqlite | 1 | 0.4 |
| atanor_os/runs/regress4b_p1-test-03-contrast_s3/*.sqlite | 1 | 0.4 |
| atanor_os/runs/agree2/ | 10275 | 0.4 |
| apps/glasses-finger/.gradle/ | 15 | 0.4 |
| atanor_os/runs/smoke_E/*.sqlite | 4 | 0.4 |
| atanor_os/results/p7-dev/*.jsonl | 1 | 0.4 |
| atanor_os/results/p7-eval-01/*.jsonl | 2 | 0.3 |
| atanor_os/runs/smoke_h2/*.sqlite | 4 | 0.3 |
| docs_tmp/*.png | 11 | 0.3 |
| atanor_os/runs/dev_h4/ | 9516 | 0.3 |
| evidence/developmental-observable-tasks-v1/*.sqlite-shm | 8 | 0.3 |
| atanor_os/runs/view_oracle/*.sqlite | 1 | 0.2 |
| tools/results/ronata_free_terminal_live/ | 1 | 0.2 |
| tools/results/ronata_free_terminal_live/*.pt | 1 | 0.2 |
| evidence/developmental-directory-acquisition-v1/*.sqlite-shm | 6 | 0.2 |
| evidence/developmental-directory-replication-v1/0/*.sqlite-shm | 6 | 0.2 |
| evidence/developmental-directory-replication-v1/1/*.sqlite-shm | 6 | 0.2 |
| evidence/developmental-directory-replication-v1/2/*.sqlite-shm | 6 | 0.2 |
| evidence/developmental-directory-replication-v1/3/*.sqlite-shm | 6 | 0.2 |
| atanor_os/results/p3-view-01/ | 3163 | 0.2 |
| apps/glasses-night-vision/.gradle/ | 13 | 0.2 |
| atanor_os/results/p5-h4-view-target/ | 2325 | 0.1 |
| atanor_os/results/p5-h4-view-control/ | 2314 | 0.1 |
| glasses/relay-android/build/ | 1 | 0.1 |
| apps/glasses-link-bridge/build/ | 1 | 0.1 |
| glasses/*.npy | 13 | 0.1 |
| .pytest_cache/ | 5 | 0.1 |
| atanor_os/results/p2-h2-01/ | 5088 | 0.1 |
| evidence/developmental-exploring-life-v1/*.sqlite-shm | 2 | 0.1 |
| evidence/developmental-mixed-life-v1/*.sqlite-shm | 2 | 0.1 |
| evidence/developmental-persistent-search-v1/*.sqlite-shm | 2 | 0.1 |
| evidence/developmental-persistent-v1/*.sqlite-shm | 2 | 0.1 |
| atanor_os/runs/vcov4b/ | 1389 | 0.1 |
| glasses/device_code/ | 3 | 0.0 |
| atanor_os/runs/replay/ | 2830 | 0.0 |
| atanor_os/results/p1-test-03-scarce-rerun/ | 2842 | 0.0 |
| glasses/device_snap/ | 3 | 0.0 |
| glasses/*.json | 2 | 0.0 |
| glasses/device_now_1208/ | 4 | 0.0 |
| atanor_os/results/p5-h4-fs-target/ | 2224 | 0.0 |
| atanor_os/results/p5-h4-fs-control/ | 2219 | 0.0 |
| glasses/*.jsonl | 11 | 0.0 |
| atanor_os/results/p1-test-01/*.sqlite-shm | 1 | 0.0 |
| atanor_os/runs/dev1/*.sqlite-shm | 1 | 0.0 |
| atanor_os/results/p1-test-02/ | 2334 | 0.0 |
| glasses/bridge_out/ | 3 | 0.0 |
| atanor_os/results/p1-test-01/ | 2298 | 0.0 |
| atanor_os/results/p1-test-02-adapt/ | 1897 | 0.0 |
| atanor_os/results/p1-test-03-contrast/ | 1895 | 0.0 |
| atanor_os/results/p1-test-03-scarce/ | 1877 | 0.0 |
| glasses/wall1/*.out | 19 | 0.0 |
| atanor_os/runs/vcov/ | 609 | 0.0 |
| atanor_os/runs/web_smoke/ | 4 | 0.0 |
| atanor_os/runs/diag_h4b/ | 1224 | 0.0 |
| glasses/*.out | 1 | 0.0 |
| atanor_os/runs/view_oracle/ | 322 | 0.0 |
| atanor_os/runs/p4_long_local/ | 983 | 0.0 |
| atanor_os/runs/view_dev2/ | 304 | 0.0 |
| atanor_os/.pytest_cache/ | 4 | 0.0 |
| atanor_os/runs/view_dev/ | 240 | 0.0 |
| glasses/night_state/ | 2 | 0.0 |
| atanor_os/runs/vcov4/ | 204 | 0.0 |
| atanor_os/lang/ | 2 | 0.0 |
| atanor_os/runs/dev1/ | 572 | 0.0 |
| atanor_os/runs/view_dev4b/ | 168 | 0.0 |
| atanor_os/runs/view_dev4/ | 168 | 0.0 |
| .claude/*.json | 1 | 0.0 |
| docs_tmp/*.jpg | 1 | 0.0 |
| atanor_os/results/life-A-v7/ | 274 | 0.0 |
| atanor_os/results/life-A/ | 274 | 0.0 |
| atanor_os/runs/smoke_h2/ | 280 | 0.0 |
| atanor_os/results/life-A-v6/ | 218 | 0.0 |
| atanor_os/results/life-run1/ | 215 | 0.0 |
| atanor_os/results/life-D/ | 199 | 0.0 |
| atanor_os/results/life-C-v7/ | 196 | 0.0 |
| glasses/*.txt | 1 | 0.0 |
| atanor_os/runs/regress2/ | 228 | 0.0 |
| atanor_os/runs/p4_crash_local/ | 195 | 0.0 |
| atanor_os/results/life-E/ | 169 | 0.0 |
| atanor_os/results/life-B-v6/ | 166 | 0.0 |
| atanor_os/runs/smoke_E/ | 200 | 0.0 |
| atanor_os/results/life-E-v8/ | 163 | 0.0 |
| atanor_os/results/life-E-v9/ | 147 | 0.0 |
| atanor_os/runs/diag_h4/ | 150 | 0.0 |
| atanor_os/results/life-run2/ | 117 | 0.0 |
| atanor_os/results/life-run5/ | 117 | 0.0 |
| atanor_os/results/life/ | 117 | 0.0 |
| glasses/backups/*.json | 1 | 0.0 |
| atanor_os/results/life-run4/ | 99 | 0.0 |
| atanor_os/runs/oracle_test_v2/ | 118 | 0.0 |
| atanor_os/runs/regress3_s1/ | 118 | 0.0 |
| atanor_os/runs/regress4_p1-test-02_s1/ | 118 | 0.0 |
| atanor_os/runs/regress4_p1-test-03-contrast_s1/ | 118 | 0.0 |
| atanor_os/runs/regress4_p1-test-03-contrast_s3/ | 118 | 0.0 |
| atanor_os/runs/regress4b_p1-test-02_s1/ | 118 | 0.0 |
| atanor_os/runs/regress4b_p1-test-03-contrast_s1/ | 118 | 0.0 |
| atanor_os/runs/regress4b_p1-test-03-contrast_s3/ | 118 | 0.0 |
| atanor_os/runs/regress_C/ | 118 | 0.0 |
| atanor_os/runs/oracle_test/ | 118 | 0.0 |
| atanor_os/results/life-run3/ | 93 | 0.0 |
| atanor_os/runs/regress3_s2/ | 110 | 0.0 |
| atanor_os/runs/regress4_p1-test-02_s2/ | 110 | 0.0 |
| atanor_os/runs/regress4b_p1-test-02_s2/ | 110 | 0.0 |
| atanor_os/runs/sem/ | 78 | 0.0 |
| glasses/backups/*.txt | 1 | 0.0 |
| atanor_os/runs/x300_3/ | 22 | 0.0 |
| atanor_os/runs/x300_2/ | 18 | 0.0 |
| atanor_os/runs/x300_1/ | 16 | 0.0 |
| apps/ios/HelloATANOR/ | 1 | 0.0 |
| atanor_os/runs/x1/ | 12 | 0.0 |
| glasses/relay-android/*.properties | 1 | 0.0 |
| apps/glasses-finger/*.properties | 1 | 0.0 |
| apps/glasses-link-bridge/*.properties | 1 | 0.0 |
| apps/glasses-night-vision/*.properties | 1 | 0.0 |
| apps/glasses-finger/.kotlin/ | 0 | 0.0 |
| apps/glasses-link-bridge/.kotlin/ | 0 | 0.0 |
| apps/glasses-night-vision/.kotlin/ | 0 | 0.0 |
| atanor_os/results/p1-test-01/*.sqlite-wal | 1 | 0.0 |
| atanor_os/runs/dev1/*.sqlite-wal | 1 | 0.0 |
| evidence/developmental-directory-acquisition-v1/*.sqlite-wal | 6 | 0.0 |
| evidence/developmental-directory-replication-v1/0/*.sqlite-wal | 6 | 0.0 |
| evidence/developmental-directory-replication-v1/1/*.sqlite-wal | 6 | 0.0 |
| evidence/developmental-directory-replication-v1/2/*.sqlite-wal | 6 | 0.0 |
| evidence/developmental-directory-replication-v1/3/*.sqlite-wal | 6 | 0.0 |
| evidence/developmental-exploring-life-v1/*.sqlite-wal | 2 | 0.0 |
| evidence/developmental-mixed-life-v1/*.sqlite-wal | 2 | 0.0 |
| evidence/developmental-native-acquisition-v1/*.sqlite-wal | 84 | 0.0 |
| evidence/developmental-observable-tasks-v1/*.sqlite-wal | 8 | 0.0 |
| evidence/developmental-persistent-search-v1/*.sqlite-wal | 2 | 0.0 |
| evidence/developmental-persistent-v1/*.sqlite-wal | 2 | 0.0 |
| glasses/backups/20261208_school/ | 0 | 0.0 |
| glasses/relay-android/.kotlin/ | 0 | 0.0 |

## 9. tools/results by subfolder

| folder | files | size MB | tracked |
|---|---|---|---|
| tools/results/s5 | 192 | 79.5 | 11 |
| tools/results/og_cross | 358 | 75.4 | 266 |
| tools/results/native | 258 | 40.1 | 258 |
| (files directly in tools/results) | 763 | 35.0 | 762 |
| tools/results/nd2 | 32 | 19.4 | 32 |
| tools/results/core_c0 | 378 | 15.7 | 12 |
| tools/results/og_open | 70 | 12.5 | 65 |
| tools/results/nd1 | 33 | 6.4 | 33 |
| tools/results/l3 | 7 | 5.0 | 7 |
| tools/results/og3 | 13 | 4.1 | 2 |
| tools/results/l2 | 7 | 3.7 | 7 |
| tools/results/hs1 | 273 | 3.6 | 273 |
| tools/results/l1 | 7 | 3.1 | 7 |
| tools/results/j1c_practice | 9 | 2.9 | 9 |
| tools/results/l2_v1 | 6 | 2.2 | 6 |
| tools/results/rs1 | 24 | 2.0 | 21 |
| tools/results/ronata_pupil_queries | 9 | 1.8 | 9 |
| tools/results/nr3 | 7 | 1.8 | 7 |
| tools/results/fe1 | 13 | 1.6 | 13 |
| tools/results/ronata_draft_practice | 4 | 1.6 | 4 |
| tools/results/ronata_room_scene_handoff | 4 | 1.4 | 4 |
| tools/results/ronata_visible_request | 1 | 1.2 | 1 |
| tools/results/ronata_unseen_maps | 4 | 1.2 | 4 |
| tools/results/ronata_reread | 5 | 1.1 | 5 |
| tools/results/ol4_action_world | 14 | 1.0 | 14 |
| tools/results/hs1_signed | 6 | 1.0 | 6 |
| tools/results/programming_notebook_05 | 7 | 1.0 | 7 |
| tools/results/og2 | 15 | 1.0 | 15 |
| tools/results/ronata_contrast_schedule | 10 | 0.9 | 10 |
| tools/results/ronata_execution_error_class | 4 | 0.9 | 4 |
| tools/results/ronata_copy_source_class | 4 | 0.8 | 4 |
| tools/results/ronata_sequential_reference | 5 | 0.8 | 5 |
| tools/results/ronata_resume_request | 31 | 0.8 | 31 |
| tools/results/ronata_experiment_live | 200 | 0.8 | 200 |
| tools/results/programming_notebook_01 | 5 | 0.8 | 5 |
| tools/results/ronata_loop_transcript | 3 | 0.7 | 3 |
| tools/results/ronata_learn_clarification | 1 | 0.7 | 1 |
| tools/results/ronata_optional_examples | 4 | 0.7 | 4 |
| tools/results/metacat_snag_recall | 9 | 0.6 | 9 |
| tools/results/em1 | 16 | 0.6 | 16 |
| (652 smaller folders) | 1712 | 35.9 | 1711 |
| TOTAL | 4523 | 371.0 | 3863 |

By kind: .pt 591 files 216.3 MB, .json 2813 files 98.7 MB, .pkl 120 files 30.1 MB, .npz 71 files 20.0 MB, .jsonl 298 files 2.6 MB, .out 211 files 2.1 MB, .lzma 1 files 0.4 MB, .gif 2 files 0.3 MB, .log 163 files 0.3 MB, .zip 1 files 0.1 MB, .txt 6 files 0.0 MB, .db 2 files 0.0 MB, .py 142 files 0.0 MB, .npy 36 files 0.0 MB, .err 31 files 0.0 MB, .tmp 2 files 0.0 MB, .csv 4 files 0.0 MB, .png 2 files 0.0 MB, .md 10 files 0.0 MB, (none) 17 files 0.0 MB

Largest 25 files:
- 7.0 MB  tools/results/og_cross/being_prophet.pt  not tracked
- 7.0 MB  tools/results/me1_life.npz  tracked
- 6.4 MB  tools/results/og_cross/prophet_4096_inv.pt  not tracked
- 5.3 MB  tools/results/og_cross/prophet_4096_sup.pt  not tracked
- 5.3 MB  tools/results/og_cross/prophet_4096.pt  not tracked
- 5.3 MB  tools/results/og_cross/prophet_8.pt  not tracked
- 5.3 MB  tools/results/og_cross/prophet_1.pt  not tracked
- 3.1 MB  tools/results/me1_own_ear.npz  tracked
- 2.2 MB  tools/results/l3/doer.json  tracked
- 2.2 MB  tools/results/au2_baseline.json  tracked
- 2.2 MB  tools/results/l3/watcher.json  tracked
- 2.2 MB  tools/results/au3_window24.json  tracked
- 1.9 MB  tools/results/fq0t_own_trace.npz  tracked
- 1.9 MB  tools/results/tc1_own_trace.npz  tracked
- 1.8 MB  tools/results/l2_v1/doer.json  tracked
- 1.7 MB  tools/results/og_cross/pair_state_26521_512.pt  not tracked
- 1.7 MB  tools/results/l2/watcher.json  tracked
- 1.6 MB  tools/results/og_cross/colleague_state_26632_512.pt  not tracked
- 1.6 MB  tools/results/l2/doer.json  tracked
- 1.6 MB  tools/results/og_cross/j1_exam_state.pt  not tracked
- 1.6 MB  tools/results/og_cross/carry_pair_state_26551_512.pt  not tracked
- 1.6 MB  tools/results/nd2/19923-young.json  tracked
- 1.6 MB  tools/results/nd2/19921-related-150.json  tracked
- 1.6 MB  tools/results/nd2/19923-related-150.json  tracked
- 1.6 MB  tools/results/nd2/19920-young.json  tracked

## 10. Saved beings in tools/results/s5 (core_*.pt)

55 files, 77.9 MB. 'tag' = the part between core_ and _<hid>_<seed>.
Columns: ledger-name = full file name appears in OUTER_LOOP_THEORY.md; ledger-tag = the tag appears there as a word; other-doc / code = full name or stem in other atanor_os docs / tools code and probe scripts; log = named in a run log (.out/.txt) of another run (e.g. as --src).

| file | MB | saved | ledger-name | ledger-tag | other doc | code | other run log |
|---|---|---|---|---|---|---|---|
| core_a2_128_27952.pt | 1.31 | 12-10 01:56 | - | yes | - | - | - |
| core_a2_128_27951.pt | 1.31 | 12-10 01:56 | - | yes | - | - | - |
| core_a3_128_27962.pt | 1.31 | 12-10 07:15 | - | yes | - | 1 | - |
| core_a3_128_27961.pt | 1.31 | 12-10 07:15 | - | yes | - | - | - |
| core_a3b_128_27991.pt | 1.31 | 12-10 10:00 | - | yes | - | 1 | - |
| core_a3b_128_27992.pt | 1.31 | 12-10 10:01 | - | yes | - | 1 | - |
| core_a3c_128_28011.pt | 1.31 | 12-10 11:55 | - | yes | - | - | - |
| core_a3c_128_28012.pt | 1.31 | 12-10 11:55 | - | yes | - | - | - |
| core_b_128_28021.pt | 1.31 | 12-10 13:14 | - | yes | - | - | - |
| core_b_128_28022.pt | 1.31 | 12-10 13:14 | - | yes | - | - | - |
| core_c_128_28031.pt | 1.31 | 12-10 14:33 | - | yes | - | - | - |
| core_c_128_28032.pt | 1.31 | 12-10 14:34 | - | yes | - | - | - |
| core_e_128_28052.pt | 1.31 | 12-10 16:58 | - | yes | - | - | - |
| core_e_128_28051.pt | 1.31 | 12-10 16:58 | - | yes | - | - | - |
| core_g_128_28072.pt | 1.31 | 12-10 18:39 | - | yes | - | - | - |
| core_g_128_28071.pt | 1.31 | 12-10 18:40 | - | yes | - | - | - |
| core_g2_128_28081.pt | 1.31 | 12-10 20:42 | yes | yes | - | - | - |
| core_g2_128_28082.pt | 1.31 | 12-10 20:42 | yes | yes | - | - | - |
| core_g3_128_28091.pt | 1.31 | 12-10 23:48 | - | yes | - | - | - |
| core_g3_128_28092.pt | 1.31 | 12-10 23:50 | - | yes | - | - | - |
| core_g3read_128_28191.pt | 1.31 | 12-10 23:51 | - | - | - | - | - |
| core_g3read_128_28192.pt | 1.31 | 12-10 23:52 | - | - | - | - | - |
| core_i_128_28111.pt | 1.31 | 12-11 00:33 | yes | yes | - | - | - |
| core_h_128_28101.pt | 1.31 | 12-11 02:36 | yes | yes | - | 1 | - |
| core_h_128_28102.pt | 1.31 | 12-11 02:40 | yes | yes | - | 4 | - |
| core_i2_128_28121.pt | 1.31 | 12-11 03:10 | - | yes | - | - | - |
| core_j_128_28131.pt | 1.31 | 12-11 04:45 | - | yes | - | - | - |
| core_j_128_28132.pt | 1.31 | 12-11 04:49 | - | yes | - | - | - |
| core_k9_128_28142.pt | 1.31 | 12-11 05:21 | - | yes | - | - | - |
| core_k5_128_28141.pt | 1.31 | 12-11 05:21 | - | yes | - | - | - |
| core_d1_128_28151.pt | 1.31 | 12-11 05:46 | - | yes | - | - | - |
| core_l1_128_28161.pt | 1.56 | 12-11 06:33 | - | yes | - | - | - |
| core_i_128_28112.pt | 1.31 | 12-11 06:58 | - | yes | - | - | - |
| core_l0_128_28162.pt | 1.56 | 12-11 07:24 | - | yes | - | - | - |
| core_m1_128_28171.pt | 1.56 | 12-11 09:06 | - | yes | - | - | - |
| core_m0_128_28172.pt | 1.56 | 12-11 09:08 | - | yes | - | - | - |
| core_n1_128_28181.pt | 1.56 | 12-11 11:10 | - | yes | - | - | - |
| core_n2_128_28182.pt | 1.56 | 12-11 11:12 | yes | yes | - | 1 | - |
| core_n3_128_28183.pt | 1.56 | 12-11 12:34 | yes | yes | - | - | - |
| core_m3_128_28184.pt | 1.56 | 12-11 12:41 | - | yes | - | - | - |
| core_o1_128_28191.pt | 1.56 | 12-11 15:20 | - | yes | - | - | - |
| core_s1_128_28231.pt | 1.56 | 12-11 18:56 | - | yes | - | - | - |
| core_s1slow_128_28231.pt | 1.56 | 12-11 18:56 | - | - | - | - | - |
| core_u1_128_28241.pt | 1.56 | 12-11 19:55 | - | yes | - | - | - |
| core_u1slow_128_28241.pt | 1.56 | 12-11 19:55 | - | - | - | - | - |
| core_v1_128_28251.pt | 1.56 | 12-11 20:28 | - | yes | - | - | - |
| core_r1_128_28221.pt | 1.56 | 12-11 20:31 | yes | yes | - | - | - |
| core_w2_128_28262.pt | 1.56 | 12-11 20:51 | - | yes | - | - | - |
| core_w1_128_28261.pt | 1.56 | 12-11 20:51 | - | yes | - | - | - |
| core_x1_128_28271.pt | 1.56 | 12-11 21:17 | - | yes | - | - | - |
| core_x3_128_28291.pt | 1.56 | 12-11 21:48 | - | yes | - | - | - |
| core_x4_128_28292.pt | 1.56 | 12-11 21:49 | yes | yes | - | - | - |
| core_y1_128_28281.pt | 1.56 | 12-11 21:57 | - | yes | - | - | - |
| core_y1slow_128_28281.pt | 1.56 | 12-11 21:57 | - | - | - | - | - |
| core_aa1_128_28321.pt | 1.56 | 12-11 22:38 | - | yes | - | - | - |

### Not referenced anywhere (name, tag, docs, code, other logs): 5
core_g3read_128_28191.pt core_g3read_128_28192.pt core_s1slow_128_28231.pt core_u1slow_128_28241.pt core_y1slow_128_28281.pt

### Only the tag is mentioned in the ledger (file name itself is not): 38
core_a2_128_27952.pt core_a2_128_27951.pt core_a3_128_27961.pt core_a3c_128_28011.pt core_a3c_128_28012.pt core_b_128_28021.pt core_b_128_28022.pt core_c_128_28031.pt core_c_128_28032.pt core_e_128_28052.pt core_e_128_28051.pt core_g_128_28072.pt core_g_128_28071.pt core_g3_128_28091.pt core_g3_128_28092.pt core_i2_128_28121.pt core_j_128_28131.pt core_j_128_28132.pt core_k9_128_28142.pt core_k5_128_28141.pt core_d1_128_28151.pt core_l1_128_28161.pt core_i_128_28112.pt core_l0_128_28162.pt core_m1_128_28171.pt core_m0_128_28172.pt core_n1_128_28181.pt core_m3_128_28184.pt core_o1_128_28191.pt core_s1_128_28231.pt core_u1_128_28241.pt core_v1_128_28251.pt core_w2_128_28262.pt core_w1_128_28261.pt core_x1_128_28271.pt core_x3_128_28291.pt core_y1_128_28281.pt core_aa1_128_28321.pt

Other kinds in tools/results/s5: .jsonl x66, .json x5, .txt x3, .pt x55, .out x63

## 11. Documents in atanor_os/ (top level)

| file | KB | lines | last commit | in ledger | in other docs | in tools code | tracked |
|---|---|---|---|---|---|---|---|
| A1_CHANNEL_PROTOCOL.md | 7 | 69 | 2026-11-23 | - | - | yes | yes |
| A1_EPISODIC_DIAG.md | 2 | 20 | 2026-11-24 | - | EMERGE_PLAN.md | yes | yes |
| A1_FACTOR_DIAG.md | 1 | 21 | 2026-11-24 | - | - | yes | yes |
| A1_GOAL_DIAG.md | 2 | 27 | 2026-11-24 | - | EMERGE_PLAN.md | yes | yes |
| A1_HOLD_DIAG.md | 3 | 39 | 2026-11-23 | - | EMERGE_PLAN.md | yes | yes |
| A1_LATENT_PROTOCOL.md | 4 | 49 | 2026-11-24 | - | EMERGE_PLAN.md | yes | yes |
| A1_MANY_PROTOCOL.md | 2 | 23 | 2026-11-24 | - | EMERGE_PLAN.md | yes | yes |
| A1_NURTURE_PROTOCOL.md | 2 | 23 | 2026-11-24 | - | EMERGE_PLAN.md | yes | yes |
| A1_OPTION_DIAG.md | 2 | 28 | 2026-11-24 | - | A1_TARGET_DIAG.md, EMERGE_PLAN.md | yes | yes |
| A1_QFIX_DIAG.md | 1 | 14 | 2026-11-24 | - | EMERGE_PLAN.md | yes | yes |
| A1_RELIEF_DIAG.md | 3 | 34 | 2026-11-24 | - | - | yes | yes |
| A1_ROLL_DIAG.md | 2 | 24 | 2026-11-24 | - | - | yes | yes |
| A1_SF_DIAG.md | 1 | 13 | 2026-11-24 | - | EMERGE_PLAN.md | yes | yes |
| A1_TARGET_DIAG.md | 2 | 27 | 2026-11-24 | - | - | yes | yes |
| A1_UNITS_DIAG.md | 1 | 17 | 2026-11-24 | - | EMERGE_PLAN.md | yes | yes |
| A1_V3_PROTOCOL.md | 1 | 18 | 2026-11-24 | - | EMERGE_PLAN.md | yes | yes |
| BARRIERS_1208.md | 89 | 747 | 2026-12-08 | - | - | - | yes |
| DECISIONS.md | 165 | 284 | 2026-11-11 | - | README.md | - | yes |
| DEVELOPMENTAL_MAP.md | 15 | 143 | 2026-11-26 | - | - | yes | yes |
| E1_ROAM_PROTOCOL.md | 6 | 56 | 2026-11-24 | - | EMERGE_PLAN.md, GRAIN_THEORY.md | yes | yes |
| EMERGE_PLAN.md | 621 | 4890 | 2026-12-09 | - | PROJECT_MAP_1206.md, WORLD_A_PROTOCOL.md, export.py | - | yes |
| FEAR_PROTOCOL.md | 22 | 212 | 2026-11-26 | - | DEVELOPMENTAL_MAP.md | yes | yes |
| FINAL_GATE_1210.md | 15 | 152 | 2026-12-10 | - | export.py, README.md | - | yes |
| GRAIN_THEORY.md | 29 | 249 | 2026-11-24 | - | E1_ROAM_PROTOCOL.md, EMERGE_PLAN.md | yes | yes |
| HAND_PARTS_LEDGER.md | 6 | 65 | 2026-12-08 | - | README.md, README.md | - | yes |
| HUMAN_RESEARCH_1211.md | 9 | 108 | 2026-12-11 | yes | - | - | yes |
| JARVIS_ROADMAP.md | 3 | 21 | 2026-12-08 | - | PROJECT_MAP_1206.md | - | yes |
| LANGUAGE_FOCUS_1207.md | 64 | 638 | 2026-12-08 | - | BARRIERS_1208.md, WORLD_A_PROTOCOL.md | - | yes |
| LIFE_REPORT.md | 197 | 2483 | 2026-10-26 | - | DECISIONS.md | - | yes |
| LOKI_TRANSPLANT_PROTOCOL.md | 15 | 158 | 2026-12-09 | - | - | yes | yes |
| LOKI_V4_ROOM_PROTOCOL.md | 3 | 30 | 2026-11-23 | - | EMERGE_PLAN.md | - | yes |
| N1_NURTURE_PROTOCOL.md | 7 | 74 | 2026-11-24 | - | EMERGE_PLAN.md | yes | yes |
| ND2_COHORT.json | 8 | - | 2026-11-30 | - | WORLD_A_PROTOCOL.md | yes | yes |
| NEED_FORK_PROTOCOL.md | 3 | 32 | 2026-11-23 | - | EMERGE_PLAN.md | yes | yes |
| ONE_PATH_1208.md | 4 | 56 | 2026-12-09 | yes | ROADMAP_1210.md, ROADMAP.md | - | yes |
| OUTER_LOOP_THEORY.md | 576 | 6828 | 2026-12-11 | - | ONE_PATH_1208.md, PROJECT_MAP_1206.md, SEALED_SEEDS_1206.md, README.md +1 | yes | yes |
| P1_PATH_PROTOCOL.md | 34 | 351 | 2026-11-25 | - | - | yes | yes |
| P7_DESIGN.md | 4 | 42 | 2026-10-24 | - | DECISIONS.md | - | yes |
| P8B_DESIGN.md | 9 | 125 | 2026-10-24 | - | DECISIONS.md | - | yes |
| PROJECT_MAP_1206.md | 4 | 54 | 2026-12-08 | - | - | - | yes |
| protocol.json | 2 | - | 2026-10-24 | - | DECISIONS.md, README.md | - | yes |
| protocol_h2.json | 2 | - | 2026-10-24 | - | DECISIONS.md | - | yes |
| protocol_h4.json | 2 | - | 2026-10-24 | - | DECISIONS.md | - | yes |
| protocol_h4_fs_control.json | 1 | - | 2026-10-24 | - | - | - | yes |
| protocol_h4_fs_target.json | 1 | - | 2026-10-24 | - | - | - | yes |
| protocol_h4_view_control.json | 1 | - | 2026-10-24 | - | - | - | yes |
| protocol_h4_view_target.json | 1 | - | 2026-10-24 | - | - | - | yes |
| protocol_h6_dev.json | 3 | - | 2026-10-24 | - | DECISIONS.md | - | yes |
| protocol_p6.json | 6 | - | 2026-10-24 | - | DECISIONS.md | - | yes |
| protocol_p6_v1.json | 4 | - | 2026-10-24 | - | DECISIONS.md | - | yes |
| protocol_p7.json | 4 | - | 2026-10-24 | - | DECISIONS.md | - | yes |
| protocol_p8.json | 4 | - | 2026-10-24 | - | DECISIONS.md | - | yes |
| protocol_p8b.json | 5 | - | 2026-10-24 | - | DECISIONS.md | - | yes |
| protocol_p9.json | 6 | - | 2026-10-24 | - | DECISIONS.md | - | yes |
| protocol_view.json | 3 | - | 2026-10-24 | - | DECISIONS.md, README.md | - | yes |
| README.md | 7 | 60 | 2026-12-09 | - | README.md, export.py, README.md | - | yes |
| ROADMAP_1210.md | 10 | 111 | 2026-12-10 | - | README.md | - | yes |
| roadmap_2026_12.html | 15 | 145 | 2026-12-06 | - | - | - | yes |
| ROADMAP_AFTER_J_1207.md | 6 | 85 | 2026-12-08 | - | ROADMAP_1210.md, ROADMAP.md | - | yes |
| ROADMAP_RECHECK_1208.md | 7 | 84 | 2026-12-08 | - | JARVIS_ROADMAP.md, PROJECT_MAP_1206.md, ROADMAP_AFTER_J_1207.md | - | yes |
| RONATA.md | 39 | 192 | 2026-12-09 | yes | JARVIS_ROADMAP.md, PROJECT_MAP_1206.md | - | yes |
| S2_MAGNO_DIAG.md | 3 | 34 | 2026-11-24 | - | - | yes | yes |
| S2_PLACE_DIAG.md | 4 | 43 | 2026-11-24 | - | EMERGE_PLAN.md | yes | yes |
| S3_S4_PROTOCOL.md | 50 | 490 | 2026-11-26 | - | - | yes | yes |
| S5_ROOM_CORE_PLAN.md | 4 | 63 | 2026-12-09 | yes | README.md | yes | yes |
| SEALED_SEEDS_1206.md | 2 | 28 | 2026-12-07 | - | PROJECT_MAP_1206.md | yes | yes |
| THINKING_1207_NIGHT.md | 5 | 64 | 2026-12-07 | - | - | - | yes |
| TRANSFER_PROTOCOL.md | 4 | 47 | 2026-10-27 | - | DECISIONS.md | - | yes |
| V1_SARSA_PROTOCOL.md | 1 | 16 | 2026-11-24 | - | EMERGE_PLAN.md | yes | yes |
| VALUE_CHOICE_PROTOCOL.md | 21 | 214 | 2026-11-26 | - | - | yes | yes |
| VISION_CHECK_1206.md | 15 | 161 | 2026-12-07 | - | PROJECT_MAP_1206.md | yes | yes |
| wants_research_2026_12.html | 14 | 121 | 2026-12-06 | - | - | yes | yes |
| WIRING_AUDIT_1211.md | 14 | 114 | 2026-12-11 | - | - | - | NO |
| WORLD_A_PROTOCOL.md | 1360 | 7540 | 2026-12-09 | - | ROADMAP_history_20261206.md | yes | yes |

Subfolders of atanor_os/:
- atanor_os/.pytest_cache: 4 files, 0.0 MB, 0 tracked
- atanor_os/agent: 8 files, 0.2 MB, 8 tracked
- atanor_os/core: 4 files, 0.0 MB, 4 tracked
- atanor_os/emerge: 99 files, 1.1 MB, 99 tracked
- atanor_os/eval: 37 files, 0.2 MB, 37 tracked
- atanor_os/history: 194 files, 1.5 MB, 194 tracked
- atanor_os/lang: 0 files, 0.0 MB, 0 tracked
- atanor_os/life: 14 files, 0.1 MB, 14 tracked
- atanor_os/memory: 31 files, 0.2 MB, 31 tracked
- atanor_os/rebuild: 15 files, 0.1 MB, 15 tracked
- atanor_os/repr: 5 files, 0.0 MB, 5 tracked
- atanor_os/results: 338421 files, 13296.1 MB, 5830 tracked
- atanor_os/runs: 16261 files, 76.3 MB, 259 tracked
- atanor_os/teach: 6 files, 0.1 MB, 6 tracked
- atanor_os/tests: 28 files, 0.2 MB, 28 tracked
- atanor_os/ui: 6 files, 0.1 MB, 6 tracked
- atanor_os/world: 17 files, 0.1 MB, 17 tracked

## 12. Structure of OUTER_LOOP_THEORY.md
6829 lines, 576 KB.
Headings (# to ###): 386; by level: # x1, ## x31, ### x354

Heading list with line numbers (levels 1-2):
- 1: # Outer-loop path - theory first (2026-12-01)
- 13: ## What the record already says
- 23: ## Theory (about 80%, to be checked)
- 47: ## Plan
- 56: ## OG1 registration (before any run)
- 94: ## OG1 result (2026-12-01; 12 runs, CPU, about 2 minutes each; tools/results/og1)
- 140: ## OG1b registration - shortening the plateau (2026-12-01, before any run)
- 177: ## OG1b result (2026-12-01; 9 runs, CPU; tools/results/og1b)
- 222: ## OG2 registration - a grown being in a staged family of lawful worlds (2026-12-01, before the growth runs)
- 293: ## OG2 result (2026-12-01; three seeds, 15,000 updates = 15.4M lives each, about 90 minutes on the GPU; fresh test worlds 26351)
- 354: ## OG3 / OG-open - growth in the room, open-ended, 24 hours (registered 2026-12-02, at launch)
- 412: ## OG-open result (stopped 2026-12-02 12:30, 12.4 h of the planned 24, update 15,400 = 3.94M lives; seed 26401)
- 444: ## OG-open lamp-stall diagnosis - registration (2026-12-02, before the run)
- 465: ## OG-open lamp-stall diagnosis - result (2026-12-02; tools/og_open_lampsplit.py, results/og_open/lampsplit_26401.json)
- 493: ## Reversal diagnoses D1/D2 - registration (2026-12-02, before the run)
- 511: ## Reversal diagnoses D1/D2 - result (results/og_open/invert_26401.json)
- 525: ## OG-open2 registration - new kinds arrive with weak harm (2026-12-02, before the run)
- 550: ## OG-open2 result (2026-12-02; update 15,250 → 17,250 each, one reboot at 16,050, both resumed from the 16,000 save)
- 578: ## T2 probe - result (2026-12-02; tools/og_open_probe.py, results/og_open/probe_26401_ctrl.json; ctrl being at 17,250)
- 597: ## OG-open3 registration - flips start slow (2026-12-02, before the run)
- 624: ## OG-open3 result (2026-12-02; update 17,250 → 19,250 each; results/og_open/probe_26401_{slow,ctrl2}.json, lampsplit_26401_{slow,ctrl2}.json)
- 647: ## OG-open4 registration - the eye's prophet per column (2026-12-02, before the run)
- 680: ## OG-open4 result (2026-12-03; proph 19,250 → 21,250; results/og_open/probe_26401_proph{,_tasted}.json, lampsplit_26401_proph.json)
- 710: ## OG-open5 registration - an associative fast memory (2026-12-03, before the run)
- 745: ## OG-open5 result (2026-12-04; fw and fw0 widened from ctrl2 at 19,250, 1,500 updates each, run one at a time)
- 789: ## OG-open6 registration - move on when learning stops, not at a mastery bar (2026-12-04, before the run)
- 817: ## OG-cross registration - what a room life carries to another kind of world (2026-12-04, before the run)
- 2631: ## Memory that outlives a life (main line from 2026-12-05 night; founder: «삶을 넘는 기억으로 가자»)
- 3528: ## J2 official read - MET (2026-12-07 13:25)
- 3537: ## J3 price (2026-12-07 13:33; diagnostic, not a gate; `tools/j3_price.py`, results `results/og_cross/j3_price_*.json`)
- 3758: ## Lifelikeness line (founder 2026-12-07: «더 모호한 존재로», report `reports/생물다움과 모호한 내적 상태.md`, gates G0-G6)
- 4164: ## The eye line (reports/아기는 어떻게 사물을 가려내나.md; founder: «G0부터 시작»)

## 14. Ledger split proposal (atanor_os/OUTER_LOOP_THEORY.md, 6,841 lines, 31 `##` and 355 `###` headings, strictly chronological)

Finding: the `##` level stops being used after line 4164. Everything from the core bench (C0, line 4452) to the last S5 result (line 6830), about 2,400 lines, sits under "## The eye line". A split by `##` alone would therefore put the whole present main line in a file named after the eye.

| new file (atanor_os/ledger/) | lines of the present file | content | dates |
|---|---|---|---|
| 01_og1_og_open.md | 1-816 | theory, plan, OG1, OG1b, OG2, OG3/OG-open 1-6 and their diagnoses | 12-01..12-04 |
| 02_og_cross.md | 817-2630 | OG-cross and everything registered under it (shown, watched, carry, ask, colleague, quota, turns, J1) | 12-04..12-05 |
| 03_memory_across_lives.md | 2631-3527 | M1-M4, slots, days, OG-one, anchor | 12-05..12-07 |
| 04_j2_j3_j4.md | 3528-3757 | J2 official, J3 price/dev/official, J4 | 12-07 |
| 05_lifelikeness.md | 3758-4163 | lifelikeness line (own effect, G0..) | 12-07 |
| 06_eye_glasses.md | 4164-4451 | eye G0/G1, gaze price, periphery, glasses night price | 12-07..12-08 |
| 07_core_bench_S1_S4.md | 4452-5287 | ledger D removal, C0..C15, S1-S4 reads | 12-08..12-09 |
| 08_S5_room_core.md | 5288-6841 | S5-A .. S5-AA, probes, soundness card, founder rulings of 12-10/12-11 | 12-10..12-11 |
| OUTER_LOOP_THEORY.md (kept, same path) | - | index: one line per `##`/`###` heading -> file, with verdict word (MET / NOT MET / registered) and date; new entries go to the newest part | - |

Boundaries 4452 and 5288 are `###` headings, not `##`; check them by eye before cutting.

Risks of a split:
- About 70 tools/*.py docstrings, 5 glasses/*.py files and 4 other documents name `atanor_os/OUTER_LOOP_THEORY.md` (none by line number). Keeping that path as the index keeps every reference resolvable, one hop longer.
- A registration and its result can fall into different files (e.g. registered 12-09, read 12-10). Cut only at the boundaries above and keep the "registered before the run" entry in the same file as its result where they are adjacent.
- `git blame` / `git log -L` stop following lines across the cut; the registration-before-result ordering is evidence. Do the split as one commit that only moves text (byte-identical concatenation check below), never mixed with edits.
- Other sessions are appending to this file now (last change 12-11 night). Split only when no run is about to write a result; otherwise an append lands in the old file.
- tools/creator/export.py exports every tracked .md: the public repo's docs/history/ gets nine files instead of one (no code change needed, but the public layout changes).
- Memory notes outside the repo point at this file name.
Check after the split: `cat atanor_os/ledger/0*.md | sha256sum` equals the sha256 of the old file taken before the split; `grep -c "^### "` sums to 355; then `PYTHONPATH=. python tools/smoke_main.py` (the export check reads every tracked .md).

## 15. Notes on the smoke test and the export (read from the code, nothing was run)

- tools/smoke_main.py does not import tools/s5_room_core.py or any room-core file. Its five checks cover atanor_os/emerge (life_gpu, body_gpu, eyewm, room3dwatch) and the export dry run. A green smoke test says nothing about the present main line. Extra read-only check for the main line: `PYTHONPATH=. python -c "import tools.s5_room_core, tools.s5_conditions, tools.s5_ceilings"` and `python -m py_compile tools/s5_probes/*.py`.
- Files outside the repository that smoke_main.py needs: three model files under models/ (room3d_ret4r.pt, wm0.pt, depth0.pt), and through export.py the eye file at the founder's DEMO folder (copied without an existence check) and a scratchpad folder of an older session (1,222 files today; a cleanup of the temp drive would silently empty archive/experiments in the public copy, without an error).
- export.py reads atanor_os/emerge/<37 modules>.py, atanor_os/EMERGE_PLAN.md (must contain the LOG_FROM heading), atanor_os/FINAL_GATE_1210.md, tools/creator/{README,ROADMAP,PRINCIPLES}.md, reports/*.md and every tracked *.md without an existence check: moving or renaming any of these without `git mv` + staging makes the smoke test fail.
- export.py copies its TOOLS list only where the file exists: a moved tools/*.py is silently dropped from the public repo. 93 of the listed .py files are outside the main-line closure; section 13 keeps all of them in place for that reason.
- export.py globs tools/results/s5/*.jsonl from disk: 58 of those are untracked in the dev repo but are exported publicly.
- After scrub(), the exported text set (1,067 files) showed no e-mail, private address, MAC, token or phone pattern in a regex pass; what remains are drive paths of the form D:/ATANOR-experiments/<date>/... (48 files, layout only). Ten glasses/*.md files are exported (among them WATCH_FIRMWARE_1211.md, WATCH_INTEGRATION_1210.md, review_1208/FINDINGS.md); the untracked glasses/RACE_CVE_ASSESSMENT_1211.md would be exported too as soon as it is tracked, since the exclusion list is by name.
