# Wire and catheter on the neck CTA

**The solver needs a contact fix at the catheter opening.** Both rods advanced
on the route from the arch to the left common carotid artery. Neither crossed
the vessel wall. On the third catheter advance the wire crossed the rim
between two simulated wire nodes. The run ended short of the target.

## Reproduce the crossing

Run `python -m pytest -q -rx tests/test_tree_coaxial_real.py` with Newton
installed. Add `--runxfail` to see the failing comparison. The test uses
`cases.make_env` for the shipped `head-neck-cta` tree and the named left
common carotid route. It disables guide parking and calls `NewtonGuidewireSim`
directly, without the environment's feed rules or position corrections.

All dimensions, command sizes and limits below are model or test parameters.
The two straight rods start together at route station 12 mm and point toward
station 24 mm. The graded micro wire has eight bodies of length 2 mm and
radius 0.2 mm. The catheter has six bodies of the same length, outer radius
0.65 mm and inner radius 0.5 mm. Both bases use the route as their rail.
Both rods have tree contact and the radial coupling acts in both directions.

One cycle pushes the wire alone for 40 steps, then the catheter alone for 40.
Each step advances the commanded base by 0.1 mm over 2.5 ms, with no twist.
Repeat three times. The test checks the initial pose and every solver step,
including velocities. It measures vessel overlap at each body centre as
`max(0, radial distance + device radius - local tree radius)`.

| Reading on the CPU run | Wire | Catheter |
| --- | ---: | ---: |
| Initial tip station (mm) | 26.95 | 23.03 |
| After the first wire push (mm) | 29.16 | 23.03 |
| After the first catheter push (mm) | 29.04 | 26.91 |
| Final tip station (mm) | 32.49 | 31.14 |
| Worst vessel overlap (mm), limit 0.3 | 0 | 0 |

Stations are projections on the chosen route, not proof of branch entry.
The target station was 162.35 mm. This short run measured no vessel wall
load, so it does not test tracking under wall pressure.

### Why a node check misses the crossing

The available centre offset is `0.5 - 0.2 = 0.3 mm`. This is independent
of the vessel overlap limit. The kernel tests individual wire centres and
skips those past either opening (`lumen/newton/tube_barrier_kernel.py:62-101`,
revision `d051a2c`). The largest in-span node distance over the run was
0.250655 mm. The first two cycles also passed a check of the full shared
polyline. At step 208 the offset at the distal opening reached 0.301860 mm.
At step 210 it reached **0.310411 mm**. The neighbouring wire centres were
0.976 mm inside and 0.997 mm beyond the exit plane along the last catheter
segment's axis. The largest in-span node distance at that step was only
0.150921 mm. There was no contact sample at the crossing.

The kernel places the openings at the first and last catheter body centres.
The test clips the wire at those planes and measures each crossing from
that opening’s centre, even if another segment is closer. A wire base already
inside the catheter has no entry crossing. For this short, forward
span it bounds the distance along each piece by taking its two endpoint
distances to the **same** catheter segment. Distance to a segment is convex
along a line. Subdivision tightens the bound. The test also computes the
actual line-plane intersection, so a loose upper bound cannot by itself
establish a rim failure. Only the distal opening check is a strict expected
failure. Finite state, motion, vessel clearance and the interior still have
to pass.

Fix the missing contact sample before relying on the pair. At each opening,
intersect straddling wire segments with the moving end plane, apply the
radial clearance constraint there and distribute the reaction to both rods.
Keep axial sliding free, handle a node exactly on the plane once, and check
both entry and withdrawal. Remove the expected failure when the full run
fits. Increasing node stiffness alone does not add the missing sample.

### Throughput

Apple M4 Max CPU, macOS, Python 3.12.13, Newton 1.4.0.dev0, Warp 1.16.0,
solver revision `d051a2c`. Median of three runs per configuration:

| Same tree, wire and command schedule | Seconds per 240 steps | Steps/s |
| --- | ---: | ---: |
| Wire alone | 2.970 | 80.8 |
| Wire and catheter | 3.866 | 62.1 |

To repeat, load the test with `runpy.run_path`, call `_make(pair=False)`
and `_make(pair=True)` once each, and warm each simulator with `_advance(sim, i)`
for `i` from 1 through 80. Alternate order (single first, pair first, single
first). Reset before each run. Time only `_advance` for `i` from 1 through
240 with `time.perf_counter`. The single wire holds during catheter commands.
One step is one solver substep, not a navigation action. Setup, projection
checks and rendering are outside the timing.

## Two-device environment design

The following line references are to `d051a2c`. Today `guide_radius_mm`
selects a new start node and route, not a guide body
(`lumen/envs/tree_nav.py:60-112,260-275`). The scan factory defaults to
`auto` (`lumen/scan/pipeline.py:439-441`). The microcatheter is also implicit:
`support_gap_mm` limits how close the pushed wire base can come to the
tracked tip (`lumen/envs/tree_nav.py:337-358,797-808`). The rail follows
the wire and its saved path on withdrawal (lines 664-703).

1. **Opt in.** Add a keyword-only `catheter=None` to `TreeNavEnv` and pass it
   through both factories. A straight catheter profile specifies inner and
   outer radii and stiffness. Reject incompatible wire sizes and routes too
   short for overlapping rods before reset. Keep guide parking independent
   of the moving catheter. Settle both rods together and save both poses.
2. **Control.** In paired mode accept four finite values in `[-1, 1]`:
   wire advance, wire turn, catheter advance, catheter turn. Scale each pair
   to mm and radians. Apply both in the same substeps through `insertion`,
   `twist`, `insertion_cath`, `twist_cath`. Keep separate feed directions,
   accumulated turns, tip trackers and base histories. Stop or reverse one
   hand without clearing the other rod's velocity.
3. **Drive the bases, not the tips.** Both actuators currently read one
   rail (`lumen/newton/sim.py:401-422`). Give each a separate rail buffer.
   Feed the wire through the catheter axis and along its own shaft beyond
   the opening. Feed the catheter along its shaft toward the path already
   occupied by the wire. Retract each on its own recorded path. Bound both
   rails by vessel clearance for that rod. Do not steer either free tip down
   the target centreline. Permit the wire tip to retract inside and emerge
   again. Stop catheter advance before it overtakes its guide.
4. **Keep both rods accountable.** Reject divergence of either. Record peak
   overlap before each correction and after the final piece. Split vessel
   load by body ownership before accumulation into the shared grid
   (`lumen/newton/tube_vbd.py:291`). Convert each peak with
   `lumen.wire_data.device_force_n` as in `tree_nav.py:927`. Return
   `info["wire"]` and `info["catheter"]` with `max_pen` in mm and
   `wall_force_n` in newtons. Keep the worst overlap for the joint safety
   decision. Do not count mutual contact as vessel load.
5. **Preserve one-wire replay.** Branch before paired construction, action
   parsing and stepping. With `None`, leave the two control values, seed,
   solver calls and ordering, observations, diagnostics and replay format
   bit-identical. Compare fixed action traces against the baseline, run
   `tools/check_replay.py` and record and verify all 12 scripted episodes.

| Rule in `lumen/envs/tree_nav.py` | Wire in paired mode | Catheter in paired mode |
| --- | --- | --- |
| Grip slip, 523-539 and 828-832 | Check axial strain at its own hand on push and pull | Same, using catheter poses and segment lengths |
| Feed stop, 787-808 and 823-835 | Stop forward feed and turn against the wall, retain withdrawal and route-end guard | Same, also stop if the guide path is lost |
| Containment, 566-606 and 853-855 | Correct free nodes after measuring, remove outward motion | Same using outer radius, then recheck mutual clearance |
| Support gap, 800-808 | Replace the virtual support with the actual catheter and a minimum shared span | No second virtual catheter; keep the rods engaged during withdrawal |
| Friction, 135 and 629-630 | Keep vessel friction on exposed wire | Apply the same model coefficient (0.03) to the outer wall; model bore friction separately |

## Open risks

1. A sharply bent shaft may cross an opening plane more than once. The test's
   monotone clipping assumption must not become a general solver rule.
2. A kinematic base can force a rod through the other at a bend. Exercise
   simultaneous input, reversal and a held wire during catheter-only feed.
3. A correction at the outer wall can violate inner clearance. Report both
   pre-correction maxima and fail on unresolved conflicts.
4. Shared load grids cannot identify which device supplied a peak. Test
   isolated and simultaneous loads before interpreting force differences.
5. The solver supports batched rods. Refuse batched paired navigation
   explicitly until rail histories and load accounting are isolated per case.