# L2 — the first lesson shown where the being looks (registered 2026-12-01, before any being ran in it)

Why: in L1 neither arm saw any of the teacher's 14 pushes and the doer never touched the scene (atanor_os/L1_LESSON.md). Founder: show it
in front of the being. World side only; the being's mind, choice and learning unchanged (as in its free life).
- Being: the same snapshot beings/lesson-19921-base (19921 other-life adult at 127,000 free beats; sha256 in HASHES.txt).
- World (tools/lesson2.py): each round a short corridor is built two cells in front of where the being faces, mouth toward it (ball, then
  the chock at a side gap; a push into the ball toward the chock does nothing; push the chock out through the gap, then the ball rolls).
  The teacher (another body of its kind, eye only) appears beside it and advances a step only on beats the being has it in view
  (kin_seen); after 300 unseen beats it goes on anyway. The doer's own blocked push starts the demonstration; otherwise after 150 beats.
  The scene is removed 40 beats after the ball moved; the next round is built where the being then faces. 8 rounds, at most 5000 beats.
  World check (no being): in every buildable direction and on both gap sides, the blocked push does nothing and the teacher opens the way.
- Arms: BEFORE (test only), DOER (its pushes move things), WATCHER (8 rounds built in front of it, same teacher; its pushes move nothing
  during the lesson). Seed 25201; GPU; flags LEARNED_TRUST=0 TURN_ONCE=1 RENDER_FIX=1.
- Test (teacher gone): three scenes built in front of the being with the gap on the OTHER side (copying the teacher's exact moves fails),
  up to 500 beats each.
- Read: per round, whether each teacher push was seen; the doer's own first opening; in the test, the first blocked push, the first thing
  done differently after it, whether the way opened, blocked pushes before it. One useful try = first finding; reuse read apart.

## v1 run and the fix (2026-12-01)
The first run (kept in tools/results/l2_v1) hardly tested anything: the scene needed a free 5 x 7 block straight ahead of the being and
was built only once in the doer's 5000 beats (1 round; the being saw 1 of the teacher's 2 pushes and never touched the scene); 1 of 3 test
scenes was not built for 'before', 1 of 3 for the doer. Seen before the fix: before - no touches; doer test - one blocked push in each of
two scenes, nothing different after, the way not opened. The watcher was stopped before it finished.
Fix (mechanical, not chosen by any outcome): the scene may be placed 2-4 cells ahead and up to 2 cells sideways (still in front), and the
teacher's side path stays within 2 cells of the corridor. Check from 60 random positions and headings: built in 39; in all 39 the blocked
push did nothing and the teacher opened the way. Everything else as registered. Rerun as v2 (tools/results/l2).

## v2 result (2026-12-01; tools/results/l2)
- Rounds: still only 2 in 5000 beats for both lesson arms (the scene was built at beats 0 and 2158; the teacher, advancing only while seen,
  stalled for long unseen stretches - one step per 300 unseen beats). The teacher's pushes were seen 3 of 3 in both arms.
- Doer and watcher lived the SAME beats until 4879: a blocked push changes nothing in the world, so the two only part when the doer first
  moves something. Both pushed the blocked ball 7 times in round 1 (beats 837-894), before the teacher cleared the chock (913, seen).
  After the chock was out (913) neither pushed the now-free ball; the teacher pushed it at 1705 (seen).
- The doer's only moves (4877, 4898): it pushed the CHOCK twice, 2 cells each - but in round 2 the teacher had already pushed the chock
  out of the corridor (2492, seen); the chock lay loose by the wall where the doer stood, and the doer pushed it as it pushes loose things
  in its free life. It did not push the ball, which was free by then. Not a solution act; not a first finding.
- Test (teacher gone, gap on the other side): BEFORE one blocked push in scene 3, nothing after; DOER and WATCHER no touches.
- Reading: still no useful try. Showing in front fixed SEEING (3/3 pushes seen) but not DOING: after being blocked the being neither
  pushed the chock nor came back to the cleared ball. The yoked watcher, as built, is the doer itself until the doer's first effective
  move - a weak control in a world where most of what the being does changes nothing.
