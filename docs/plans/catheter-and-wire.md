# Wire and catheter on the neck CTA

## Run the pair

```python
from lumen import cases

env = cases.make_env("head-neck-cta", "left common carotid artery",
                     wire="micro", guide_radius_mm=None, catheter="straight", device="cpu")
env.reset()
for action in [[0.5, 0, 0, 0]] * 4 + [[0, 0, 0.5, 0]] * 4:
    obs, reward, ended, truncated, info = env.step(action)
    print(info["wire"], info["catheter"])
    if ended or truncated or info["unsafe"]:
        break
```

The same `catheter` keyword works in `lumen.scan.pipeline.make_env` on an
imported folder and in `TreeNavEnv` on an asset. `guide_radius_mm` still
selects the starting point. It does not add a third rod. The action is wire
advance, wire turn, catheter advance, catheter turn. Each entry in `[-1, 1]`
scales by `max_insertion` (mm) or `max_twist` (radians). The five observations
and target still refer to the wire. Omit `catheter` for the original wire alone.

On the CPU neck test the catheter tip moved 3.925 mm during the four catheter
commands. The held wire tip moved less than 0.06 mm. The test limits this
movement in **any** direction to 0.5 mm at each action boundary. The final
catheter links differed in direction by up to 23 degrees. Neither rod showed
vessel overlap in these eight actions. This measures a bend near the arch,
not arrival at the carotid target. Run `pytest -q tests/test_paired_tree_nav.py`.

## Original failure on `d051a2c`

The node-only solver missed a crossing between two wire nodes on the third
catheter advance. To reproduce the failure, run `python -m pytest -q --runxfail
tests/test_tree_coaxial_real.py` at `3335bdf`. The current test runs without
an expected failure. It uses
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
establish a rim failure. The regression now checks the full span and
both openings through all three cycles. On the corrected CPU run, the
largest distal offset was 0.211200 mm. The full shared span stayed within
0.247 mm over all 241 poses.

The solver samples each wire segment straddling either moving end plane.
As a crossing approaches a node, the shaft contribution fades to avoid
counting the same load twice. A node on the plane owns that sample once. The radial reaction acts on
the rim and, with opposite sign, on both wire nodes in proportion to their
interpolation weights. Both rods receive it before the first body group
moves. Both openings now apply axial friction along with the shaft. This is a model of threaded rods:
a wire that loops back across an opening plane outside the bore is not a
supported configuration. The environment rejects unresolved crossings.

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

All dimensions, limits and stiffnesses here are model parameters. The straight
profile (`lumen.envs.paired_tree.Catheter`) uses 0.5 and 0.65 mm inner and outer
radii, stretch stiffness 20,000 and bend stiffness 150 in solver units. A custom
profile must have positive finite parameters and leave clearance for the wire.
The paired barrier starts at most 0.2 mm before contact, capped at 50% of the
available clearance. The wire still has to fit inside the full shared length.

The pair requires a finite, non-negative `feed_stop_pen_mm`. Only the single
wire supports `None`. A stop holds for the rest of the action on that rod.
The pair needs at least ten wire nodes. Three segments extend beyond each
end of the catheter at setup. Starting both hands together let the fixed wire
base pin the moving catheter at the first bend. The proximal tail leaves the
wire hand outside the bore. The seed smooths the first six segments, then the
rods settle together. Reset restores both poses. Each hand follows a separate
rail and withdraws over its own path. The catheter hand follows the wire; the
wire hand follows its own shaft. The contact solve guides the free tips.
The original support gap still stops
the wire hand behind a caught tip: the shared length alone cannot prevent
both hands pushing together against an obstruction.

A paired action takes at least 50 ms of model time. The heavier outer rod
lagged behind its hand on faster pushes. Both hands now share a limit of
20 mm/s and integration steps no longer than 2.5 ms. Vessel contact uses
both outer surfaces and the same wall friction model as one-wire navigation.

| Guard | Wire | Catheter |
| --- | --- | --- |
| Grip | Slip past the configured strain on push or pull | Same, measured at its own hand |
| Feed | Stop pushing and turning against the wall, retain withdrawal and route-end stop | Same; stop pushing when the wire leaves the route or its lead drops below one segment |
| Containment | Measure before correcting free nodes and stopping outward motion | Same with the outer radius |
| Support | Retain the wire's original support gap as a guard against compression | Keep at least one segment of shared wire; no second virtual support |

After each correction, clip every wire link against both end planes. Check
all crossings and bound each shared chord by distances to one shaft segment,
subdividing at bends. Lost overlap or an unresolved fit ends the episode with
`unsafe=True` and `bore_conflict=True`. A nonfinite rod ends it as diverged.

`info["wire"]` and `info["catheter"]` report peak vessel overlap before
correction (`max_pen`, mm), peak wall force (`wall_force_n`, N), accumulated
turn (`hub_turn`, radians) and tracked route position (`tip_mm`, mm). The
larger overlap governs safety. The solver adds each normal load to its rod's
wall cell and to the combined grid. It converts the largest cell load over
the action with `lumen.wire_data.device_force_n`. The combined peak need not
be the sum of the two peaks. These are vessel forces, not force to push the
wire through the catheter.

## Axial drag

At each shaft and rim contact, track the same two material points back to
before either hand moved. Compare their axial separation in the two
local catheter frames, so rotating both rods together gives no slip. Sliding friction opposes that motion with magnitude equal to
`bore_friction` times the normal load. Below 1 mm/s it rises linearly from
zero (model parameter). The solver treats axial stiffness implicitly and
uses the normal contact weights to distribute the reaction. A transverse
force pair on the catheter segment balances the moment of the off-axis
sliding force. There is no
frictional torque about the axis.

Sum signed resistance over contacts at the last force evaluation of each
substep. Average those sums over the completed, equal-duration substeps,
then convert to newtons with the same device factor as wall force. A stop
before the first solve reports zero seconds and zero force. See the
[wire data sheet](../WIRE_DATA.md#force-to-advance-the-wire) for the scan run.


## Scripted access with both devices

On `head-neck-cta`, the 5F guide entered the brachiocephalic trunk and
stayed there with both hands still. On the generated `arch`, the wire
reached the left subclavian target with the catheter in the same branch.
Neither run registered vessel overlap. The left iliac approach and the
right internal carotid approach remain open.

```bash
python -m lumen.experiments.paired_routes neck --out neck.json
lumen view head-neck-cta --replay neck.json --out neck.html
python -m lumen.experiments.paired_routes arch --out arch.json
lumen view arch --replay arch.json --out arch.html
```

Choose a new output file for each run. The first part of each row names
the route, the second the `--technique`. For example, use `aorta --technique
close --out aorta-close.json` after the module name. These runs are separate
from the ranked tasks.

### What counts

Both tips must belong to the last vessel, beyond its 4 mm junction blend,
with the wire ahead. The script checks the live positions and the tracked
route distances. A guide must meet that test after a catheter push and
again after a 50 ms hold. On the neck CTA both tips stayed on `e37` beyond
`j4`. The replay's `access.status` says `parked`. The viewer measures the
wire against the far end of the trunk, still 18.82 mm away. Continuing to
push the wire instead of holding triggered a bore stop in a separate probe.

For the arch and M1 runs the wire must also reach the environment target.
The arch starts at `arch_mid`, as in the one-wire subclavian test, and
ends at `subclavian_out`. The catheter followed into `left_subclavian`.
The three CTAs start at `inlet`, without an automatic guide start.

All control distances, device model settings and stopping rules here are
model parameters. Both tips start straight at rest. `alternate` uses 16 wire
nodes and alternates 2 mm pushes. `close` uses 12 nodes and 1 mm pushes:
after the first wire push, advance the catheter while the wire leads by
at least 3 mm along the opening axis. `probe` uses 10 nodes and two 2 mm
pushes per hand. Changing the node count also changes how much of each
rod starts in the vessel. The microwire radius is 0.178 mm. The 0.035 inch
wire and the [named catheters](../WIRE_DATA.md#catheter-presets) use their
presets. The arch uses the straight model catheter, not the SL-10.

### CPU results

Frozen source `906e18a`. Radii compare the minimum from `narrowest_lumen()`
with the catheter outer radius before the first push. All other pairs are
wire / catheter. Overlap and wall force are maxima across all actions.
Advance is the largest positive action-mean bore resistance during a wire
push, including partial pushes. Tip distances follow the route from its
start. The script checks the 0.3 mm overlap limit before rounding.

| Route and technique | Catheter + wire | Result | Steps | Radii (mm) | Overlap (mm) | Wall (N) | Advance (N) | Tips (mm) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| neck-alternate | chaperon-5f + 0.035 | parked | 15 | 5.886 / 0.840 | 0.000 / 0.000 | 0.26610 / 0.00000 | 0.07877 | 40.70 / 36.49 |
| arch-close | straight + micro | reached | 95 | 1.750 / 0.650 | 0.000 / 0.000 | 1.36070 / 2.10038 | 0.00411 | 67.28 / 64.39 |
| aorta-alternate | chaperon-5f + 0.035 | bore stop | 39 | 2.596 / 0.840 | 0.000 / 0.000 | 2.87244 / 2.07116 | 0.07199 | 66.35 / 59.01 |
| aorta-close | chaperon-5f + 0.035 | bore stop | 74 | 2.596 / 0.840 | 0.000 / 0.000 | 2.59915 / 2.43773 | 0.01495 | 54.34 / 51.50 |
| aorta-probe | chaperon-5f + 0.035 | bore stop | 30 | 2.596 / 0.840 | 0.000 / 0.000 | 0.75766 / 2.36105 | 0.05912 | 46.97 / 38.11 |
| m1-alternate | sl-10 + micro | bore stop | 1 | 1.367 / 0.280 | 0.000 / 0.000 | 0.00000 / 0.06920 | 0.01801 | 31.23 / 25.67 |
| m1-close | sl-10 + micro | bore stop | 1 | 1.367 / 0.280 | 0.000 / 0.000 | 0.08383 / 0.00000 | 0.02172 | 21.33 / 15.19 |
| m1-probe | sl-10 + micro | bore stop | 1 | 1.367 / 0.280 | 0.000 / 0.000 | 0.04922 / 0.00000 | 0.01382 | 17.50 / 12.02 |

### Open routes

A bore stop is unsafe even with zero vessel overlap. In each of these six
runs the wire was advancing with the catheter hand still when the solver
could no longer verify the wire inside the catheter. The shared-length
check returned zero. This does not establish a vessel narrowing or tell
which part of the bore failed.

- **`aorta`**: `aorta-cta`, left iliac inlet to brachiocephalic trunk.
  Both tips stopped in the left iliac artery (`e6`), before the first
  junction `j0` at 233.1 mm. Even the longest advance stopped short of
  the aorta. None reached the turn into the trunk.
- **`m1`**: `head-cta-aneurysm`, right internal carotid to `j2`. We use
  the first middle cerebral edge (`e17`, `j1` to `j2`) as the M1 segment.
  All three starting lengths stopped on the first wire push in the
  infraclinoid carotid (`e15`), before `j0` at 51.6 mm. None got as far
  as the first catheter push.
