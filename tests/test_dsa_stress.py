"""Pure-NumPy tests for physical DSA visual stressors and real-DSA distribution calibration."""

from __future__ import annotations

import numpy as np
import pytest

from lumen.agent import render
from lumen.assets import procedural
from lumen.sensors.dsa_stress import (
    DSA_STRESS_PRESETS,
    PRESET_ORDER,
    REFERENCE_DISTRIBUTIONS,
    DSAStressParams,
    apply_detector_stress,
    calibrate_stress_to_stats,
    clutter_attenuation,
    distribution_distance,
    edge_bolus_weights,
    measure_dsa_stats,
    resolve_stress,
    subtraction_halo_attenuation,
)


def _branching_asset():
    return procedural.bifurcation(
        trunk=45.0,
        branch=40.0,
        radius=2.4,
        angle_deg=35.0,
    )


def _default_view(asset, *, size=128, sdd_mm=None):
    pts = np.concatenate([np.asarray(asset.edge_arrays(e)[0], float) for e in asset.edges], axis=0)
    center = tuple(float(x) for x in 0.5 * (pts.min(0) + pts.max(0)))
    field = float(max(np.max(pts.max(0) - pts.min(0)) * 1.3, 40.0))
    return render.View(0.0, 0.0, center, field, size=size, sdd_mm=sdd_mm)


def test_clean_preset_preserves_exact_render_identity():
    asset = _branching_asset()
    view = _default_view(asset, size=96)
    pts0 = np.asarray(asset.edge_arrays(asset.edges[0])[0], float)
    wire = pts0[:8]
    target = pts0[-1]

    base_plain = render.roadmap(asset, view)
    base_clean = render.roadmap(asset, view, stress="clean")
    assert np.array_equal(base_plain, base_clean)

    img_plain = render.frame(base_plain, view, wire, target=target, seed=42)
    img_clean = render.frame(base_clean, view, wire, target=target, seed=42, stress="clean")
    assert np.array_equal(img_plain, img_clean)
    assert DSAStressParams().is_identity is True


def test_dsa_stress_params_validation_and_roundtrip():
    for preset_name, params in DSA_STRESS_PRESETS.items():
        restored = DSAStressParams.from_dict(params.to_dict())
        assert restored == params
        assert resolve_stress(preset_name) == params

    with pytest.raises(ValueError, match="Unknown DSA stress preset"):
        resolve_stress("nonexistent")
    with pytest.raises(ValueError, match="bone_contrast"):
        DSAStressParams(bone_contrast=1.5)
    with pytest.raises(ValueError, match="i0"):
        DSAStressParams(i0=0.0)
    with pytest.raises(ValueError, match="bolus_phase"):
        DSAStressParams(bolus_phase=1.2)
    with pytest.raises(ValueError, match="frame_stride"):
        DSAStressParams(frame_stride=0)
    with pytest.raises(ValueError, match="Unknown DSAStressParams fields"):
        DSAStressParams.from_dict({"extra_key": 1})
    with pytest.raises(ValueError, match="Unsupported DSA stress schema"):
        DSAStressParams.from_dict({"schema": "wrong/99"})


def test_subtraction_halo_is_bipolar_and_zero_without_motion():
    no_motion = DSAStressParams(bone_contrast=0.5, motion_shift_px=0.0)
    halo_zero = subtraction_halo_attenuation((96, 96), no_motion)
    assert np.all(halo_zero == 0.0)

    motion = DSA_STRESS_PRESETS["motion_halo"]
    halo = subtraction_halo_attenuation((96, 96), motion, lao_deg=20.0, cra_deg=10.0, seed=5)
    # Genuine subtraction halos have both positive (dark) and negative (bright) lobes.
    assert halo.max() > 0.05
    assert halo.min() < -0.05
    # Deterministic for identical inputs and angle-sensitive when C-arm moves.
    halo_same = subtraction_halo_attenuation((96, 96), motion, lao_deg=20.0, cra_deg=10.0, seed=5)
    halo_rot = subtraction_halo_attenuation((96, 96), motion, lao_deg=-35.0, cra_deg=15.0, seed=5)
    assert np.array_equal(halo, halo_same)
    assert not np.allclose(halo, halo_rot)


def test_graph_propagated_bolus_fills_proximal_before_distal():
    asset = _branching_asset()
    early = DSAStressParams(bolus_phase=0.12, bolus_width=0.22)
    late = DSAStressParams(bolus_phase=0.88, bolus_width=0.22)

    w_early = edge_bolus_weights(asset, early)
    w_late = edge_bolus_weights(asset, late)
    assert len(w_early) == len(asset.edges)

    # Edge 0 is the proximal trunk; edges 1+ are distal daughter branches.
    trunk_early = float(np.mean(w_early[0]))
    distal_early = float(np.mean([np.mean(w) for w in w_early[1:]]))
    trunk_late = float(np.mean(w_late[0]))
    distal_late = float(np.mean([np.mean(w) for w in w_late[1:]]))

    assert trunk_early > distal_early * 2.0
    assert distal_late > trunk_late * 1.5


def test_clutter_and_coil_mass_increase_attenuation_near_target():
    p = DSA_STRESS_PRESETS["device_clutter"]
    att = clutter_attenuation((128, 128), p, target_uv=(64.0, 64.0), seed=3)
    assert att.max() > 1.0
    # Dense coil pack concentrates radiopacity around the target coordinates.
    patch_mean = float(att[50:78, 50:78].mean())
    corner_mean = float(att[:20, :20].mean())
    assert patch_mean > corner_mean + 0.1


def test_pinhole_perspective_magnifies_near_source_and_minifies_far():
    v_par = render.View(0.0, 0.0, (0.0, 0.0, 0.0), 100.0, size=100)
    v_persp = render.View(0.0, 0.0, (0.0, 0.0, 0.0), 100.0, size=100, sdd_mm=600.0)
    # At AP (0, 0), view direction d = (0, -1, 0): source sits at y = +360, detector at y = -240.
    p_iso = [10.0, 0.0, 0.0]
    p_near_src = [10.0, 80.0, 0.0]
    p_near_det = [10.0, -80.0, 0.0]

    uv_par = v_par.project([p_iso, p_near_src, p_near_det])
    uv_persp = v_persp.project([p_iso, p_near_src, p_near_det])

    # Isocenter matches parallel projection identically.
    assert np.allclose(uv_persp[0], uv_par[0], atol=1e-6)
    # Point closer to X-ray source magnifies further from image center (col 50).
    assert abs(uv_persp[1, 0] - 50.0) > abs(uv_par[1, 0] - 50.0)
    # Point closer to detector minifies closer to image center.
    assert abs(uv_persp[2, 0] - 50.0) < abs(uv_par[2, 0] - 50.0)


def test_abc_scatter_normalization_avoids_background_white_clipping():
    trans = np.full((64, 64), 0.80, dtype=np.float32)
    trans[26:38, 10:54] = 0.25
    p = DSAStressParams(scatter_frac=0.35, psf_sigma=0.8)
    out = apply_detector_stress(trans, p, seed=0)
    # Background stays near 0.80 (not clipped to 1.0) while vessel contrast is washed out.
    assert 0.72 < float(np.median(out[:15, :15])) < 0.86
    assert float(out[32, 32]) > 0.28


def test_preset_progression_monotonically_degrades_cnr_and_adds_halo_energy():
    asset = _branching_asset()
    view = _default_view(asset, size=128)
    pts0 = np.asarray(asset.edge_arrays(asset.edges[0])[0], float)
    wire = pts0[:8]
    target = pts0[-1]
    clean_base = render.roadmap(asset, view)
    vessel_mask = clean_base < (render.BACKGROUND - 0.04)

    stats = {}
    for name in PRESET_ORDER:
        base = render.roadmap(asset, view, stress=name, seed=7)
        img = render.frame(base, view, wire, target=target, seed=7, stress=name)
        stats[name] = measure_dsa_stats(img, vessel_mask=vessel_mask)

    # Severe stress has substantially higher noise & halo residual and lower vessel CNR than clean.
    assert stats["severe"]["bg_noise_std"] > stats["clean"]["bg_noise_std"] * 1.4
    assert stats["severe"]["halo_residual_energy"] > stats["clean"]["halo_residual_energy"] * 2.0
    assert stats["severe"]["vessel_cnr"] < stats["clean"]["vessel_cnr"] * 0.6


def test_calibrate_stress_to_stats_reduces_distribution_distance():
    asset = _branching_asset()
    view = _default_view(asset, size=96)
    pts0 = np.asarray(asset.edge_arrays(asset.edges[0])[0], float)
    wire = pts0[:6]
    clean_base = render.roadmap(asset, view)
    vessel_mask = clean_base < (render.BACKGROUND - 0.04)

    def render_for(p: DSAStressParams) -> np.ndarray:
        base = render.roadmap(asset, view, stress=p, seed=p.seed)
        return render.frame(base, view, wire, seed=p.seed, stress=p)

    # Calibrate toward the DIAS scalar reference stats.
    target = REFERENCE_DISTRIBUTIONS["dias_dsa_reference"]
    fitted, report = calibrate_stress_to_stats(
        render_for,
        target,
        vessel_mask=vessel_mask,
        initial=DSAStressParams(),
        max_iters=2,
        seed=11,
    )
    assert report["final_distance"] < report["initial_distance"]
    assert fitted.preset == "calibrated"
    assert np.isfinite(distribution_distance(report["final_stats"], target))
