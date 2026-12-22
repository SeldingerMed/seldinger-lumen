# Wire data

`lumen wires` prints a data sheet for each of Lumen's guidewires, next to published measurements of real wires. `lumen wires --json` gives the same as JSON, and `lumen.wire_data.wire_sheet()` gives it in Python.

## How Lumen's forces get units

The rod solver works in its own force unit. Its bending stiffness is a per-joint torque per radian, so a wire's flexural rigidity is `EI = k x 2 mm` in solver units. One factor turns solver forces into newtons. It is fitted once, to one measurement: the distal flexural rigidity of a 0.035 inch Glidewire, 6 N·mm² (Qiu et al. 2023, three-point bending, Table 1). That is the wire Lumen's `0.035` preset stands for. Every other number on the sheet is a prediction that the published data can confirm or refute.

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
| micro | Force to advance through a microcatheter | 0.018 N mean bore drag | 0.14 to 0.36 N (phenox, ICA to ACA in an SL-10, manufacturer data) | simulation, below range |
| both | Wall friction coefficient | 0.03 | 0.02 to 0.04, catheter on porcine aorta with the glycocalyx intact (Lin 2020) | model parameter, in range |
| both | Largest push before the hand's grip slips | 1.33 N | needed to advance: 0.14 to 0.36 N (phenox) | model parameter |

The microwire's tip buckles like real neuro microwires, though nothing about the tip was fitted. Like real microwires, it stiffens back from the tip: it keeps the tip's stiffness for 10 mm, then ramps towards 2.5 times it at 30 mm, the bottom of the published range 20 to 40 mm back. The hand holds the wire at 30 mm, so its stiffest bending joint, 28 mm back, reaches 2.35 times the tip (0.038 N in the three-point test, just under the published 0.04 N). On the 45 real-anatomy routes of the navigation bench, the graded wire reached 28 safely against 26 for a uniform one, with a lower worst overlap (0.26 against 0.28 mm) and 11% fewer steps; a 3.6 times grade, the middle of the range, reached 29 but pushed one route to 0.46 mm. The sheet also states where Lumen still differs:

- The hand turns the simulated wire 30 mm from its tip, so twist arrives without the lag a full-length wire shows in tortuous anatomy.
- The hand can push with up to 1.33 N before its grip slips, about four times the force real operators need to advance a microwire.

## Force to advance the wire

On the shipped `head-neck-cta` scan, the first 1 mm push took 50 ms and met **0.018 N** of mean friction inside the catheter. The route starts in the left internal carotid artery and runs through the left anterior cerebral artery toward the right anterior cerebral artery (`j14` to `end9`). The `straight` catheter bends with the vessel. Its simulated shaft spans about 16 mm between the openings. With the wire centred in a straight tube, the same push met less than 0.000001 N of drag.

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

## Modelling limits

- Only the distal 30 mm of the wire is simulated. The hand drives its proximal end, so the shaft behind it is perfectly stiff and transmits push and twist without loss.
- The microwire's bending stiffness ramps from its tip value at 10 mm to 2.5 times it at 30 mm; the 0.035 inch wire is uniform.
- In `TreeNavEnv`, wall friction is isotropic Coulomb at 0.03; the single-tube environments are frictionless. It acts on the wall's contact force, which starts 0.3 mm before the wire touches, so in vessels under about 1 mm across the wire feels wall load and friction without touching.
- Motion is quasi-static: the wire settles each step, so it has no realistic inertia or whip.

## Sources

- Qiu MY, Suskin CB, Becerra-Garcia JJ, Roberts SH, et al. *Quantification of the flexural rigidity of endovascular surgical devices using three-point bending tests.* Research Square preprint (2023). doi:10.21203/rs.3.rs-3736325/v1. CC BY 4.0. Not peer reviewed.
- Lin C, Kaper HJ, Li W, Splinter R, Sharma PK. *Role of endothelial glycocalyx in sliding friction at the catheter-blood vessel interface.* Sci Rep 10, 11855 (2020). doi:10.1038/s41598-020-68870-x. CC BY 4.0.
- phenox GmbH. *pORTAL 14 steerable hydrophilic guidewire*, brochure KIF-0039B (2020). Manufacturer data on file. Values are read off its charts, to about half a gridline. The tip-buckling chart prints no unit; newtons is the only reading that fits the makers' published tips of about 1 gram-force.
