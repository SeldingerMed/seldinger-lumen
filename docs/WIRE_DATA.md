# Wire data

`lumen wires` prints the guidewire sheets followed by the [catheter sheets](#catheter-presets). Pick one with `lumen wires sl-10` or add `--json` for machine-readable rows. Each JSON sheet has a `wire` or `catheter` key. In Python, use `wire_sheet("micro")` or `catheter_sheet("sl-10")` from `lumen.wire_data`.

## How Lumen's forces get units

The rod solver works in its own force unit. Its bending stiffness is a per-joint torque per radian, so a wire's flexural rigidity is `EI = k x 2 mm` in solver units. One factor turns solver forces into newtons. It is fitted once, to one measurement: the distal flexural rigidity of a 0.035 inch Glidewire, 6 N·mm² (Qiu et al. 2023, three-point bending, Table 1). That is the wire Lumen's `0.035` preset stands for. The same conversion applies to both rods. The sheets distinguish measured inputs, model parameters and predictions.

The factor refers to the device, not to an anatomy or a phantom. In slow motion the wall pushes back exactly as hard as the wire's bending pushes on it, so contact forces carry the same factor (`lumen.wire_data.device_force_n`). Native wall load stays in solver units, as `lumen.safety` describes. A device-referenced force is reported beside it, never instead of it.

The buckling and bending values come from the solver's own stiffness and two standard beam results: Euler buckling of a fixed-free column, `P = pi² EI / (4 a²)`, and a centre-loaded beam on two supports, `F = 48 EI d / L³`. `tests/test_wire_data.py` loads the simulated wire's tip and checks that it buckles where the first formula says.

## The sheets

| Wire | Quantity | Lumen | Published | Basis |
|---|---|---|---|---|
| 0.035 | Distal EI | 6 N·mm² | Glidewire 6, Stiff Glidewire 10, Glide Advantage 4, Stiff Amplatz 6, Extra Stiff Amplatz 7, Roadrunner 3, Stiff Roadrunner 4, Bentson 2, J-wire 15 (Qiu 2023) | calibration point |
| 0.035 | Tip buckling, distal 10 mm | 0.148 N (15 gf) | none found | prediction |
| micro | Distal EI | 0.33 N·mm² | none found | prediction |
| micro | Tip buckling, distal 10 mm | 0.0082 N (0.84 gf) | Traxcess 14 0.0065, Synchro2 0.010, pORTAL 14 0.013, Transend EX 0.014 N (phenox) | prediction, in range |
| micro | Three-point bend, 10 mm span, 1 mm | 0.038 N at its stiffest joint, 28 mm back (0.016 N at the tip) | 0.04 to 0.07 N, 20 to 40 mm from the tip (phenox) | model parameter, just under the range |
| micro | Tip rotation after one hub turn | 360° | 190 to 300° (phenox, ICA to MCA in an SL-10) | model limit |
| micro | Force to advance through a microcatheter | 0.016 N mean bore drag | 0.14 to 0.36 N (phenox, ICA to ACA in an SL-10, manufacturer data) | simulation, below range |
| both | Wall friction coefficient | 0.03 | 0.02 to 0.04, catheter on porcine aorta with the glycocalyx intact (Lin 2020) | model parameter, in range |
| both | Largest push before the hand's grip slips | 1.33 N | needed to advance: 0.14 to 0.36 N (phenox) | model parameter |

The microwire's tip buckles like real neuro microwires, though nothing about the tip was fitted. Like real microwires, it stiffens back from the tip: it keeps the tip's stiffness for 10 mm, then ramps towards 2.5 times it at 30 mm, the bottom of the published range 20 to 40 mm back. The hand holds the wire at 30 mm, so its stiffest bending joint, 28 mm back, reaches 2.35 times the tip (0.038 N in the three-point test, just under the published 0.04 N). On the 45 real-anatomy routes of the navigation bench, the graded wire reached 28 safely against 26 for a uniform one, with a lower worst overlap (0.26 against 0.28 mm) and 11% fewer steps; a 3.6 times grade, the middle of the range, reached 29 but pushed one route to 0.46 mm. The sheet also states where Lumen still differs:

- The hand turns the simulated wire 30 mm from its tip, so twist arrives without the lag a full-length wire shows in tortuous anatomy.
- The hand can push with up to 1.33 N before its grip slips, about four times the force real operators need to advance a microwire.

## Catheter presets

Choose `catheter="chaperon-5f"` for the straight guide or `catheter="sl-10"` for the microcatheter. Both start straight at rest. Each uses the same diameters and bending stiffness along the entire simulated section.

| Catheter | Quantity | Lumen | Published | Basis |
|---|---|---|---|---|
| `chaperon-5f` | Outer / inner diameter | 1.68 / 1.50 mm | 1.68 / 1.50 mm (Terumo Neuro GC595ST) | manufacturer data |
| `chaperon-5f` | Uniform EI | 6 N·mm² | none found | model parameter, same as the `0.035` wire |
| `sl-10` | Distal outer / inner diameter | 0.56 / 0.42 mm | 0.56 / 0.42 mm (Stryker Japan) | manufacturer data |
| `sl-10` | Uniform EI | 1.0625 N·mm² | 0.425 N·mm/rad at 2.5 mm interior spacing (Takashima 2017) | derived model parameter |
| Both | Wire against bore, friction coefficient | 0.1 | none found | model parameter |

Takashima and colleagues measured bending rigidity in a three-point test. Table 2 reports the joint stiffness they calculated for their model. Multiplying by the interior spacing gives the equivalent EI above. Lumen uses that value at its own 2 mm spacing. Their catheter had a 0.60 mm outer diameter. Lumen uses Stryker Japan's distal specification instead. The EI transfer is an assumption, not an independent measurement of that configuration.

For a 10 mm free length, the Euler loads are 0.148 N for the guide and 0.0262 N for the microcatheter. In `tests/test_wire_data.py` each outer rod bends sideways by less than 1 mm at 70% of its predicted load and more than 1 mm at 160%, with the wire coupling off. This checks the solver against the beam equation.

```python
from lumen.assets.procedural import straight_tube
from lumen.envs.tree_nav import TreeNavEnv

for wire, catheter in [("0.035", "chaperon-5f"), ("micro", "sl-10")]:
    env = TreeNavEnv(straight_tube(), wire=wire, catheter=catheter, device="cpu")
    info = env.step([0.1, 0, 0, 0])[-1]
    print(catheter, info["wire"]["advance_force_n"], info["unsafe"])
```

With `wire="auto"`, Lumen switches to the microwire if the route calls for a wire too large for the bore. Explicit wire sizes must fit. The `0.035` wire is 0.90 mm across in Lumen. It fits the guide but not the SL-10. The `micro` wire is 0.40 mm across, leaving just 0.01 mm on each side inside the SL-10. On a scan, a bend can prevent seating even when the diameters fit. The SL-10 also fits inside the guide by diameter, including its wider 0.79 mm proximal shaft (Stryker Japan). The simulation runs one wire and one catheter at a time.

`straight` keeps the original model parameters: outer diameter 1.30 mm, bore 1.00 mm, uniform EI 1 N·mm² and bore friction coefficient 0.1. The [advance force](#force-to-advance-the-wire) below uses this profile.

## Force to advance the wire

On the shipped `head-neck-cta` scan, the first 1 mm push took 50 ms and met **0.016 N** of mean friction inside the catheter. The route starts in the left internal carotid artery and runs through the left anterior cerebral artery toward the right anterior cerebral artery (`j14` to `end9`). The `straight` catheter bends with the vessel. Its simulated shaft spans about 16 mm between the openings. With the wire centred in a straight tube, the same push met less than 0.000001 N of drag.

```python
from lumen import cases

env = cases.make_env("head-neck-cta", "right anterior cerebral artery",
                     device="cpu", wire="micro", catheter="straight")
info = env.step([0.5, 0, 0, 0])[-1]  # hold the catheter hand still
print(info["wire"]["advance_force_n"])
```

The reading covers friction inside the bore, not the total push at the hand. For comparison, phenox measured the average force to insert four wires through an Excelsior SL-10 in a solid anatomical model, from the internal carotid to the anterior cerebral artery. Its chart shows about 0.14, 0.16, 0.21 and 0.36 N (manufacturer data, [KIF-0039B, page 10](https://phenox.net/international/wp-content/uploads/2020/02/KIF-0039B.pdf#page=10)). The comparison uses different catheter lengths and shapes. Lumen's coefficient of 0.1 is a model parameter, not a measurement from that chart.

Paired `TreeNavEnv` steps and `lumen.viewer.record.record` frames store the signed force in `wire.advance_force_n` and the elapsed seconds in `dt_s`. Supply a four-control policy to record the pair. If a solve diverges, the last reading and elapsed time go in `outcome.failed_step` rather than a frame with invalid positions. Forward wire sliding gives positive resistance and withdrawal reverses the sign. Set `catheter=Catheter(bore_friction=0)` with `Catheter` from `lumen.catheter` for the frictionless comparison. Single-wire runs have no bore contact.

## Wall friction

In the vessel-tree navigation environment (`TreeNavEnv`: every shipped scan, the agent suite and the branching benchmark tasks) the wall resists sliding with Coulomb friction, coefficient 0.03 (`tree_nav.WALL_FRICTION`, or `wall_friction=` per environment; 0 makes the wall frictionless). The single-tube environments keep a frictionless wall. Lin et al. (2020) measured 0.02 to 0.04 for a catheter sliding on porcine aorta in phosphate-buffered saline with the endothelial glycocalyx intact, and 0.35 to 0.6 once the glycocalyx was stripped. Their catheter had no hydrophilic coat, so a coated wire should be no grippier. For comparison, stEVE uses 0.1 by default. CathSim sets 0.1 on its wire and phantom but gives both MuJoCo's `condim 1`, which is frictionless contact.

On the 45 real-anatomy routes the scripted operator reached 26 safely at 0.03, against 28 with a frictionless wall. The difference is in small intracranial vessels.

## Wall force in runs

Each step's peak wall load is also reported as a device-referenced force, `info["wall_force_n"]`, beside the native `wall_load_max`. Recorded runs (`lumen view --run`, `--save-run`) store it with every frame, together with the wire's tightest bend radius and how far the hand and the tip have turned, and the viewer plots it under the replay.

It is the largest load on any one patch of wall during the step, so it can exceed the hand's push. A wire bent inside a narrow vessel presses on the wall with its own stiffness. In vessels under about 1 mm across, the wall's contact band (it starts pushing 0.3 mm before the wire touches) adds to that, and the largest readings come from there.

## Drawing parameters

Set `draw_physics=True` on `TreeNavEnv`, `cases.make_env` or `lumen.scan.pipeline.make_env` to draw new friction coefficients and bending stiffness scales at each reset. Leave it off for the fixed presets. This example records the first five controls or stops earlier if the episode ends.

```python
from lumen import cases
from lumen.viewer import record
from lumen.wire_data import parameter_ranges

env = cases.make_env("head-neck-cta", "right anterior cerebral artery",
                     draw_physics=True, physics_seed=17, device="cpu")
print(parameter_ranges(env.wire), env.physics)
run = record.record(env, steps=5, seed=17)
assert record.verify_draw(env, run)
```

`physics_seed` selects the first draw at construction. `reset(seed=17)` repeats it. A reset without a seed advances the sequence. `record.record` resets too, so pass its `seed` to select a particular episode. Use the same anatomy, device presets, overrides, solver and software versions for replay. `record.save(run, path)` and `record.load(path)` preserve the seed, ranges, draw and controls. `verify_draw` reruns the controls, including the last one if the solver failed, and compares all recorder fields at their saved precision. It does not verify extra reports attached by the caller.

Both reset and step return the draw in `info["physics"]` and the seed in `info["physics_seed"]`. To vary just one quantity, pass a dictionary instead of `True`, e.g. `draw_physics={"wall_friction": (0.025, 0.035)}`. Each interval must lie inside `parameter_ranges(env.wire, paired=True)` for a pair, or `parameter_ranges(env.wire)` for a wire alone. Equal endpoints pin a value. Omitted quantities stay fixed. The draws are independent and uniform, a modelling choice rather than a distribution measured in devices. Friction draws replace the configured coefficients. Each scale multiplies the configured bending stiffness, preserving any grading along the wire.

| Name | Range (rounded for display) | Basis |
|---|---|---|
| `wall_friction` | 0.02 to 0.04 | Lin et al., Fig. 5, control catheter sliding on porcine aorta in buffer. Lumen applies this proxy to contact with the vessel wall. |
| `wire_scale`, `0.035` | 0.333 to 2.5 | Distal EI of 2 to 15 N·mm² divided by the 6 N·mm² preset (Qiu et al., Table 1). |
| `wire_scale`, `micro` | 0.790 to 1.702 | Tip buckling loads over 10 mm, 0.0065 to 0.014 N from the phenox manufacturer chart above, divided by the preset’s predicted load. At fixed length the Euler load scales with EI. |
| `bore_friction`, pair only | 0.003 to 0.1 | [Zhao et al. (2026)](https://doi.org/10.1299/jamdsm.2026jamdsm0014), Figs. 6 and 8a. Coated guidewire against PTFE: about 0.003 in heparinized saline at 0.2 mm/s and 0.015 N, about 0.1 in saline at 0.1 mm/s. These two conditions anchor a model interval, not the extrema of all tests or a measurement inside a specific catheter. |
| `catheter_scale`, pair only | 0.296 to 1.296 | Qiu et al., Table 1: the five intermediate guides had distal EI of 8 to 35 N·mm², median 27. Lumen transfers their relative spread to each catheter, not their absolute stiffness. |

### Which settings changed the result?

The wire reached the target without exceeding the overlap limit on 26 of 45 routes at the fixed settings. Raising either wire stiffness or wall friction to the top of its range gave 29 safe reaches. Lowering wire stiffness left the count at 26 but changed which routes succeeded: two gained a safe reach and two lost one.

With both devices, the fixed settings gave five safe reaches. The low and middle bore coefficients lost the same two routes. Both ends of the catheter stiffness range lost the same one route. The high bore coefficient (0.1) repeated the fixed setting and matched it on all 45 routes, including the unrounded peaks. All four parameters changed wall forces. These tests compare settings within each setup, not the performance of one device against two.

| Setup | Setting | Safe reaches | Reaches | Median peak (N) | Largest peak (N) |
|---|---|---:|---:|---:|---:|
| Wire | Fixed | 26 | 27 | 2.4269 | 16.5526 |
| Wire | Wall friction low | 28 | 28 | 2.4228 | 24.5418 |
| Wire | Wall friction high | 29 | 29 | 2.5142 | 17.8112 |
| Wire | Wire stiffness low | 26 | 26 | 2.6442 | 14.3203 |
| Wire | Wire stiffness high | 29 | 29 | 3.4237 | 15.1282 |
| Pair | Fixed | 5 | 5 | 3.7086 | 58.4011 |
| Pair | Bore friction low | 3 | 3 | 2.0651 | 178.9909 |
| Pair | Bore friction mid | 3 | 3 | 2.3683 | 60.7620 |
| Pair | Bore friction high | 5 | 5 | 3.7086 | 58.4011 |
| Pair | Catheter stiffness low | 4 | 4 | 3.3599 | 91.1048 |
| Pair | Catheter stiffness high | 4 | 4 | 3.4726 | 87.2656 |

Each row covers the 45 named targets in the five shipped scans. We ran `lumen.experiments.parameter_sweep.attempt` on CPU at `c662968`, once per target and setting. The wire used `FollowPolicy`. The pair used the `straight` catheter and the `alternate` two-hand script. Both used automatic guide placement and wire choice (31 micro, 14 larger), and ran to termination or 400 controls. Some targets were within reach on the first control. Reach means the wire met the environment's endpoint test, not that the catheter parked. A safe reach also required at most 0.3 mm of wall overlap throughout. This is a simulator score, not a clinical safety limit.

For each target, run `base = attempt(case, target, paired)` first. Then use `attempt(case, target, paired, parameter, level, wire=base["wire"])` with the parameter name above and `level` set to `"low"` or `"high"` (the interval endpoints), or `"mid"` for bore friction (0.0515). All other parameters stay fixed. Count a refusal to seat both rods as a failed start, not as a zero force.

Of 495 attempts, 488 started and none diverged. The bore check refused seven starts on two head and neck CTA targets: the aneurysm and the right middle cerebral artery. Force columns use the peak `wall_force_n` of each started run, including failed runs. That gives 44 peaks for low bore friction, 43 for middle bore friction and each catheter stiffness extreme, and 45 elsewhere. Restricting the paired comparison to the 43 targets that always started gives the same reach counts. The largest model force, 178.9909 N, came from a failed left infraclinoid carotid attempt on the head MRA with 4.27 mm of overlap and a bore stop. It is a solver result, not a measured device load.

## Modelling limits

- Only the distal 30 mm of the wire is simulated. The hand drives its proximal end, so the shaft behind it is perfectly stiff and transmits push and twist without loss.
- The microwire's bending stiffness ramps from its tip value at 10 mm to 2.5 times it at 30 mm; the 0.035 inch wire is uniform.
- In `TreeNavEnv`, wall friction is isotropic Coulomb at 0.03; the single-tube environments are frictionless. It acts on the wall's contact force, which starts 0.3 mm before the wire touches, so in vessels under about 1 mm across the wire feels wall load and friction without touching.
- Motion is quasi-static: the wire settles each step, so it has no realistic inertia or whip.

## Sources

- Qiu MY, Suskin CB, Becerra-Garcia JJ, Roberts SH, et al. *Quantification of the flexural rigidity of endovascular surgical devices using three-point bending tests.* Research Square preprint (2023). doi:10.21203/rs.3.rs-3736325/v1. CC BY 4.0. Not peer reviewed.
- Lin C, Kaper HJ, Li W, Splinter R, Sharma PK. *Role of endothelial glycocalyx in sliding friction at the catheter-blood vessel interface.* Sci Rep 10, 11855 (2020). doi:10.1038/s41598-020-68870-x. CC BY 4.0.
- phenox GmbH. *pORTAL 14 steerable hydrophilic guidewire*, brochure KIF-0039B (2020). Manufacturer data on file. Values are read off its charts, to about half a gridline. The tip-buckling chart prints no unit; newtons is the only reading that fits the makers' published tips of about 1 gram-force.
- Terumo Neuro. [Chaperon specifications](https://www.terumoneuro.com/products/chaperon), MM1333 WW 05/23, 5F Single GC595ST, STR. Manufacturer data, metric columns.
- Stryker Japan. [Excelsior SL-10, Microcatheter options / Coil compatibility](https://www.stryker.com/jp/ja/neurovascular/products/excelsior--sl-10--microcatheter.html), approval 21000BZY00720000. Manufacturer data, metric columns.
- Takashima K, Oike A, Yoshinaka K, et al. [Evaluation of the effect of catheter on the guidewire motion in a blood vessel model by physical and numerical simulations](https://doi.org/10.1299/jbse.17-00181). J Biomech Sci Eng 12 (2017), section 2.2 and Tables 1 and 2.
