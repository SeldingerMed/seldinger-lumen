# Replay a measured phantom maneuver offline

With the Lumen `solver` extra installed, run this from the checkout or installed wheel. Choose a **new directory on verified external storage**, outside Git and cloud-sync folders. On the bench workstation, source the project’s external-volume environment before every invocation so simulator caches, temporary files and outputs stay on that volume.

```sh
python -m lumen.experiments.phantom_replay demo "$WORK/synthetic-demo"
```

Open `evaluation/hold01.html` for the time-aligned table. The JSON beside it includes the measurements, raw and registered simulated trajectories, actions and comparison receipt. The demo creates two **synthetic** recordings: a wire-plus-catheter calibration and a wire-only holdout with a missing camera sample and a deliberately displaced endpoint. It runs the CPU Newton model, not a physical instrument. It does not demonstrate sim-to-real accuracy.

## Calibrate your own device

Start with a fresh `study` folder under `$WORK`. Put `plan.json` and the
complete run files there, using the [capture checklist](#captureexport-checklist-for-separately-authorized-recordings)
below. For example, with `a.json` for calibration and `b.json` for evaluation:

```json
{"method":"lumen-phantom/2:left-fork:tip-grid","calibration":["a"],"holdout":["b"]}
```

```sh
lumen calibrate --from-recording "$WORK/study"
FIT="$WORK/study/evaluation/fitted.device.json"
lumen view head-neck-cta --run --target "right anterior cerebral artery" \
  --catheter straight --device-file "$FIT" --steps 5 \
  --save-run "$WORK/run.json" --out "$WORK/view.html"
```

The command freezes `fit.json` and prints its SHA-256 before opening the
holdout. Read `evaluation/b.html` for both tip errors and coverage. The device
file keeps the fit, parameter status, recording IDs, source hashes and each
holdout comparison. Keep it private and use nonidentifying IDs. `lumen calibrate` alone still runs the
wall-probe demo.

Open `view.html` to see the first moves. Omit `--catheter` for a wire alone.
In Python, pass `device_file=fit_path` to `TreeNavEnv`, `cases.make_env` or
`lumen.scan.pipeline.make_env`. A fit requires the graded `micro` wire. If an
automatic route selects the wider `0.035` wire, Lumen refuses the fit.
For a microwire, the fit scales the whole stiffness profile. Bore friction
applies only with a catheter. Lumen lists unestimated settings that retain
their defaults. Leave physics draws and manual stiffness, wall friction and
bore friction overrides off.

Keep the original file and use the same Lumen version. The loader checks
the version and the JSON content hash. Replays require the exact file SHA-256
and matching friction and stiffness. These checks detect
changes, not who made the file. Pass `--device-file "$FIT"` again with
`lumen view head-neck-cta --replay "$WORK/run.json" --out "$WORK/replay.html"`
to display saved frames. To repeat the controls, build the same environment
and call `record.verify_device(env, record.load(path, device_file=fit_path))`
from `lumen.viewer.record` (import with `from lumen.viewer import record`).
For local practice, pass the same flag to
`lumen agent run --model scripted --tasks pair-left-m1` and `lumen agent verify`.
Choose only microwire tasks.
The default suite mixes both wire sizes. The board excludes calibrated runs.
In Python use `task.make_env(device_file=fit_path)`
with `Session` and `suite.verify(episode, device_file=fit_path)`.

## Sim-to-real status

The [device sheets](WIRE_DATA.md#drawing-parameters) give the parameter ranges
and show how changing one setting at a time affected 45 simulated routes.
At fixed settings the wire reached 26 targets within the overlap limit.
Raising either wall friction or wire stiffness to the top of its range gave 29.
With both devices, lowering bore friction reduced that count from five to three.

On synthetic recordings with known inputs, Lumen recovered both friction
coefficients and the wire stiffness scale within the [recovery tolerances](#how-the-fit-chooses-values). The
fit reduced mean tip error for both tools on a separate synthetic maneuver.
The first simulator-versus-phantom error in millimetres needs synchronized
motion and tip recordings from a physical rig.

## Capture/export checklist for separately authorized recordings

1. Use only permitted, nonclinical planar phantom recordings. Keep raw videos, exports, fitted parameters and results private on the verified volume. The operator is responsible for storage verification, consent and accurate provenance; schema validation cannot establish them. Never include identifying footage in reports or source control. This CLI neither captures video nor controls a rig.
2. Reserve **whole independent runs** before inspecting outcomes. Give each a stable `run_id`, a `recording_id` identifying its original recording (shared by all derivatives), and phantom, tool, camera-calibration and sensor IDs. Retain source hashes, capture order, tool configuration, fluid and synchronization residuals in the private capture log. Use only one derivative per original recording anywhere in the study. Never segment one maneuver into calibration and evaluation examples. The software rejects repeated IDs and identical signed measured motion sequences, not all possible near-duplicates or dishonest lineage.
3. Use the demo’s `plan.json`, `cal01.json` and `hold01.json` as format examples, not data templates to relabel. Place one `<run_id>.json` per complete run beside the plan. Set `provenance` to `authorized_phantom` only for authorized phantom data and `consent` to true only when permission exists. Record `clock_sync.reference` and `clock_sync.evidence`. Use the same registered planar setup and axis conventions across both splits.
4. Export synchronized samples on a **20 ms clock** (at most 3001 samples). Keep controller demand in `command` with channel meanings and units, separately from measured positions. `wire` and optional `catheter` are `[insertion_mm, unwrapped_rotation_deg]`, relative to the registered reset pose, independently measured **at the tool exit**. Specify `motion_exit.source` (`external_tracker` or `tool_exit`) and an evidence reference. Store axis polarities under `signs` in insertion, rotation order. Do not fill missing measurements with commands, motor current, carriage steps or interpolated tip points. If the driving axes are missing, the maneuver is not replayable. A wholly absent catheter stream models a wire alone, not an unknown moving catheter.
5. For each tip, record `visibility`, `confidence`, and `measured_xy` in calibrated plane mm. Supply the pixel-to-plane 3×3 homography and `raw_pixel`, or identify the already-calibrated XY producer in `measured_xy_source`. Preserve missing coordinates as null. A single camera supplies **no depth**. Camera X maps to model X and camera Y to model Z; positive model Z runs from inlet toward the fork. Document any image flips in the homography. Branch overlap, a moving camera or an unregistered phantom can invalidate this comparison.
6. If instrumented, export signed axial reaction in newtons at the phantom inlet, including `inlet_sensor.site: inlet_axial`, calibration ID and signed-axis convention. Otherwise use null. The current simulator supplies **no homologous inlet reaction**. Results retain measurements but do not calculate force error. `BenchTrace` requires actual torque as well as force: this export uses `BenchTraceMetadata` and `lumen.data.Step` records rather than inventing a torque channel.

## Recording for a friction and stiffness fit

Record what went into the phantom and what moved at the far end on the
same clock. A video gives only the second half. The fit uses measured motion and tip positions. It also
corrects the camera origin at reset. Only synthetic recordings have been replayed here.

### Run file and sampling

Use the checklist above. Each run is a JSON object with `metadata` and a
`rows` array. Keep each input file within the CLI limit of 8 MiB. Set
`metadata.units` exactly as follows, even when force is absent:

```json
{"insertion":"mm","rotation":"deg_unwrapped","t_s":"s","measured_xy":"mm","inlet_force_n":"N"}
```

- **Clock.** `phantom_capture.admit` accepts 1 to 3001 rows with finite,
  nonnegative, strictly increasing `t_s`. Replay also requires 20 ms spacing.
  For fitting, sample at 50 Hz from reset (`t_s` = 0, 0.020, 0.040, …).
  A reset alone cannot measure dynamics. Keep native time stamps, clock
  offsets and dropped-frame records in the private log.
- **Drive.** Include `command` on every row (null if unavailable). Replay
  uses the differences between measured positions, never the demand.
  Supply `wire` at every sample and `catheter` throughout a paired run,
  even during a hold. For wire alone use `catheter: null` throughout.
  Zero both axes of each active tool at reset. Give both tools integer
  sign pairs (each entry +1 or -1), even for wire alone. See the travel limits
  under “What the comparison means”.
- **Camera.** Supply `metadata.homography` as a finite numeric 3×3 matrix.
  Admission divides the matrix by its entry of largest absolute value,
  retaining that entry’s sign. The absolute determinant after normalization
  must exceed `1e-9`. For each supplied pixel the absolute projection
  denominator must also exceed `1e-9` with this normalized matrix. Check a
  sample export with `admit` before recording the study.
- **Image.** Key `measured_xy`, `visibility`, `confidence` and, if supplied,
  `raw_pixel` by both `wire` and `catheter`. Use a boolean for visibility and
  a number in [0, 1] or null for confidence. An invisible tip has null
  coordinates and pixels. Keep full precision: admission checks projected
  pixels against XY per coordinate with `math.isclose` (absolute tolerance
  0.001 mm, relative tolerance `1e-9`). XY without pixels requires
  `metadata.measured_xy_source`. Capture a visible, measured wire tip at
  each calibration reset. Keep the row when a later tip is missing.
- **Load.** Include `inlet_force_n` on every row. Use null for missing
  readings, never zero by default. Record the calibrated signed inlet
  reaction during contact and reversal if available. This single channel
  cannot separate the loads on two tools.

### Which runs distinguish the parameters?

The replay varies the reference wire stiffness, one wall coefficient for
sliding along and across the wire, and internal friction for paired runs.
These proposed bench checks can distinguish physical causes of similar tip
tracks. The solver does not yet predict matching sensor readings.

| Parameter | Calibration maneuver | Measurement to compare |
|---|---|---|
| Wire bending stiffness scale (multiplier of the reference rigidity) | Bend the wire against a known transverse load at a known free length, without sliding contact. | Deflection in mm at the same load in N and the same point along the wire. A free tip path alone gives no absolute load scale. |
| Wall friction coefficient | With stiffness constrained, advance and withdraw the wire alone through the same bend. Include a low-contact reference to measure background drag. | Compare signed inlet reaction and tip lag on opposite passes at matched insertion and speed. Account for normal loading; axial resistance in N is not a coefficient. |
| Wire-in-catheter friction | Hold the catheter fixed, slide and reverse the wire inside it, then compare with both moving together. Control curvature, exposed length and external contact. | Use measured relative travel and both tips. Compare wire feed force at matched speed against a drive-only baseline. A combined inlet reading can miss equal and opposite internal forces. |

### Optional load records

Keep the row keys, units map and inlet channel unchanged. Two optional
objects at the top of the run file share its permissions and source hash.
Omit them when unavailable rather than writing null. Each must carry the run's `recording_id`.

- `bend_test`: include the sensor fields below and a positive `free_length_mm`,
  `load_position_mm`, `deflection_position_mm` (both positions greater
  than zero and at most the free length, measured from the clamp), `load_n` (signed nonzero transverse load),
  `orientation`, `deflection_mm` from the unloaded pose and `t_s` on the
  run clock within the recorded interval.
- `feed_forces`: include `tools`, an object keyed by `wire` and, for paired
  runs, `catheter`. Each tool needs the sensor fields, a distinct
  `baseline_recording_id` for the drive-only run and `samples` in row order.
  Each sample has the exact row `t_s` and signed `force_n` or null for a gap.

Sensor fields: `tool_id` from the run, `site` (not `inlet_axial`),
`positive_direction`, `tare_n`, `calibration_id` and `calibration_sha256`
(64 lowercase hex digits). Keep the original calibration file privately.
Admission checks the reference format, not the certificate itself.
Neither channel enters the trajectory fit.

### Calibration and holdout

Reserve 1 to 32 whole runs per split in `plan.json`. Keep phantom, tool ID
map, camera calibration, homography, signs, units and provenance consistent.
Use distinct motion histories. Include independent paired runs in both
splits to test a paired fit. Use calibration data alone to choose parameters,
check sensitivity against measurement uncertainty and freeze the fit, input
hashes and scoring rules. If different values still explain the observations
equally well, report the parameter as unidentified and omit its estimate.
Only then open the holdout. Compare fitted and default tip errors in mm on
the same observed samples per run and tool, with the same reset correction.
Report coverage alongside error. Never refit on a held-out maneuver.

## Freeze fitting before evaluation

```sh
python -m lumen.experiments.phantom_replay calibrate "$WORK/study"
# Preserve the printed fit SHA-256 independently, before opening the holdout.
python -m lumen.experiments.phantom_replay evaluate "$WORK/study" --fit-sha256 "$FIT_SHA"
```

Calibration opens only the assigned calibration files. Both comparisons use the same 2-D translation: mean measured minus default simulated **wire reset endpoint**, with one vote per complete calibration run; any reset residual above 5 mm is refused. No camera scale, rotation, time shift or thresholds are fitted. `fit.json` binds the method, split and calibration input digests. Evaluation checks the frozen digest and calibration inputs, then checks holdout identities and motion fingerprints before writing a fresh `evaluation/`. No pooling of calibration and holdout scores. A directory without `complete.json` is not a completed evaluation. Preserve failed outputs; use a fresh workspace for an authorized rerun, not repeated tuning on the same holdout.

### How the fit chooses values

Use `lumen-phantom/2:left-fork:tip-grid` in the plan. Run files keep their
format. Start a new study rather than relabel a version 1 fit. The paired
fork now uses the same graded micro wire and wall friction as the single
wire, with the straight catheter's bore friction. The earlier paired fork
used the bare solver defaults. Catheter stiffness stays fixed.

The grid uses [the micro profile ranges](WIRE_DATA.md): wall endpoints and
default, wire scale endpoints, 1 and the midpoint from 1 to the upper bound
rounded to two decimals. A pair adds five logarithmically spaced bore
coefficients including both endpoints. That makes 12 replays per wire run
or 60 per pair. A solver refusal stops calibration.

For each tool and run with at least six matched samples, subtract the mean
XY residual and sum squared distances. This scores trajectory shape without
letting a constant camera offset choose the friction. Evaluation uses the
frozen reset correction instead, without centering. The following are model
settings, not instrument specifications or confidence intervals:

- Assume 0.05 mm noise per coordinate. For each parameter, compare the best
  total loss with the best loss at any other grid value, allowing the other
  parameters to change. A gap at most nine times the noise variance means
  `unidentified`. All candidates see the same measurements. For identical
  predicted paths the two losses cancel exactly, even on long noisy tracks.
  This threshold compares total losses, not mean errors. A larger gap with residual RMS above twice the noise
  means `poor_fit`. RMS counts two coordinates per matched sample after
  removing one sample per centered track.
- Only `identified` values enter `fit.json` under `parameters`. The rest
  keep defaults. If that combination exceeds either the RMS limit or the
  best loss plus nine noise variances, withhold all estimates. The
  `identifiability` entries give statuses and gaps in mm². Separation on
  this grid does not establish a unique physical coefficient.
- The five-row demo exercises the missing-information path. For a noisy
  recovery example run `python -m pytest -q tests/test_phantom_fit.py`.
  The paired test generates calibration with `synthetic_track` at wall
  friction 0.039, wire scale 1.36 and bore friction 0.008. Absolute test
  tolerances for this off-grid example are 0.003, 0.06 and 0.012 respectively. It freezes the fit
  before generating a different motion with independent camera noise.

Each holdout JSON gives `default_metrics` and fitted `metrics`. Read
`matched_xy_errors` for the count and mean distance per tool. The HTML
shows both means and the fraction of matched samples. A missing estimate
is not a measured default.

## What the comparison means

- Model: default planar 50 mm trunk, 50 mm daughters at ±35°, a fixed left-route rail and shaped wire reset, with optional modeled second rod. Shape and left-route bias are not learned branch choice. Other geometries, arbitrary starting poses and sampling schedules are unsupported. Both measured axes start at zero; after sign conversion, insertion stays within 0–49 mm and roll within ±360°. Each 20 ms step supports at most 2 mm and 30° per tool. Deltas drive four 5 ms substeps; there is no clipping or time warping. A model penetration guard refuses an incomplete replay; it is not a physical force limit.
- The simulated tip is the distal endpoint of the last rod segment, projected into the fork plane. The table compares matched observations of the **same tool** at the same sample. Confidence is retained, not used as an uncertainty model. The JSON reports missing coverage and separate wire/catheter errors. No force, torque or distal contact value is derived from 2-D tracking.
- Branch sign `-` denotes the left daughter, `+` the right. Identification requires membership in only one projected daughter corridor. Reported times are first sampled observations, not continuous-time event estimates. A gap before entry makes entry time unavailable. Straight-trunk reversal lag compares the last peak before a confirmed pullback after >0.5 mm advance, using the corresponding proximal and tip channels. Missing or incomparable events remain null.
- The first consequential discrepancy is the earliest comparable **planar error >5 mm, different observed daughter, or matched event timing error >2 s**. These are fixed reporting thresholds for this software, not validated experimental or safety limits. Null means none identifiable under the available observations, not proof of agreement.
