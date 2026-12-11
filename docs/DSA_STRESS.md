# Physical DSA Visual Stressors and Distribution Calibration

`lumen.sensors.dsa_stress` extends Lumen's detector-physics seam (`lumen.sensors.realism`) with
parameterized, deterministic visual stressors modeled on the failure modes of real digital
subtraction angiography (DSA) and endovascular fluoroscopy.

All outputs are non-clinical simulation diagnostics for robustness testing and sim-to-real
calibration studies, not clinical validation.

## Stressor axes

`DSAStressParams` defaults to an exact identity/no-op (`is_identity == True`), preserving
backwards compatibility with existing road-map rendering in `lumen.agent.render`.

1. **Anatomical bone background and mask-vs-contrast motion (`bone_contrast`, `motion_shift_px`,
   `motion_rot_deg`, `motion_warp_px`):** synthesizes cranial/osseous cortical ridges shifted by
   C-arm angles and applies rigid plus non-rigid warp between the mask and contrast frames. Log
   subtraction (`B_warped - B`) produces bipolar bright and dark subtraction halos.
2. **Graph-propagated contrast bolus (`bolus_phase`, `bolus_width`, `bolus_attenuation_scale`,
   `venous_overlap`):** computes shortest-path geodesic distances from the inlet node across
   `VascularTree` edges so contrast fills proximal-to-distal (early arterial), peaks, and washes
   out distally with late-phase diffuse parenchymal/venous blush.
3. **Radiopaque device clutter and perspective (`clutter_count`, `clutter_opacity`,
   `coil_mass_radius_px`, `perspective_sdd_mm`):** overlays companion catheters, surgical clips,
   and dense target-zone coil packs, and optionally enables finite-SDD pinhole projection in
   `lumen.agent.render.View`.
4. **Detector physics and temporal sparsity (`i0`, `psf_sigma`, `scatter_frac`, `beam_hardening`,
   `read_noise`, `frame_stride`):** delegates photon-domain quantum noise, focal-spot/MTF blur,
   scatter glow (with automatic brightness normalization), and beam hardening to
   `lumen.sensors.realism.degrade`.

## Presets

`DSA_STRESS_PRESETS` provides ordered composite presets (`clean`, `mild`, `moderate`, `severe`)
and single-axis ablation presets (`motion_halo`, `bolus_washout`, `low_dose`, `device_clutter`):

```python
from lumen.agent import render
from lumen.sensors import DSA_STRESS_PRESETS

base = render.roadmap(asset, view, stress="moderate")
gray = render.frame(base, view, wire_nodes, target=target, seed=0, stress="moderate")
```

## Real-DSA distribution calibration

`measure_dsa_stats(gray)` extracts scalar image statistics (`vessel_cnr`, `bg_noise_std`,
`halo_residual_energy`, `dynamic_range_p05_p95`, `wire_contrast_drop`) on simulated frames or
user-supplied real DIAS/CathAction frames. `calibrate_stress_to_stats(render_fn, target_stats)`
runs deterministic coordinate search to align `DSAStressParams` to any target distribution
(including scalar reference targets in `REFERENCE_DISTRIBUTIONS`).

## Tip localization and closed-loop stress benchmarking

- `lumen.sensors.tip_eval` evaluates 2-D guidewire tip detectors (`detect_wire_tip_dark`,
  `evaluate_tip_detector`, `tip_stress_sweep`, `evaluate_external_pairs`) across presets with
  perspective magnification scaling, pulsed-fluoroscopy lag (`frame_stride`), recall, false-positive
  rate, and 2 mm / 5 mm failure rates.
- `lumen.agent.Session(..., stress=...)` applies the stressor seam (including pulsed-fluoro frame
  holding and replay-verified episode stress metadata) during closed-loop navigation.
- `lumen.agent.stress_bench` provides `FluoroTipAgent` (a deterministic fluoroscopy-only baseline)
  and `run_visual_stress_suite`, exposed through `lumen agent run --stress`, `lumen agent board --by-stress`,
  and `lumen agent stress-eval`.
- `lumen.registration_pack.stress` generates stressed `lumen-registration/1` cases (`generate_stress_pack`,
  `generate_stressed_case`, `python -m lumen.registration_pack.stress`) through the calibrated pinhole
  `CArm` with graph-propagated branch bolus visibility ground truth and scores pose and visibility
  estimates across severities (`score_registration_case`, `score_registration_stress_sweep`).
