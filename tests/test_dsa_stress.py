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
    stats = {}
    for name in PRESET_ORDER:
        st = resolve_stress(name, seed=7)
        proj_view = render._effective_view(view, st)
        clean_proj = render.roadmap(asset, proj_view)
        vessel_mask = clean_proj < (render.BACKGROUND - 0.04)
        base = render.roadmap(asset, view, stress=st)
        img = render.frame(base, view, wire, target=target, seed=7, stress=st)
        stats[name] = measure_dsa_stats(img, vessel_mask=vessel_mask)

    # Severe stress has substantially higher noise & halo residual and lower vessel CNR than clean.
    assert stats["severe"]["bg_noise_std"] > stats["clean"]["bg_noise_std"] * 1.4
    assert stats["severe"]["halo_residual_energy"] > stats["clean"]["halo_residual_energy"] * 1.5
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
    # Paired halo search activates bone_contrast + motion_shift_px even from clean init.
    assert fitted.bone_contrast > 0.0 and fitted.motion_shift_px > 0.0

    # Starting from halo-active params with a high halo_residual_energy target must keep
    # both bone_contrast and motion_shift_px positive and yield a non-zero halo field.
    halo_init = DSAStressParams(
        bone_contrast=0.45,
        motion_shift_px=2.5,
        motion_rot_deg=0.5,
        motion_warp_px=1.0,
        i0=400.0,
    )
    high_halo_target = {
        "vessel_cnr": 4.0,
        "bg_noise_std": 0.04,
        "halo_residual_energy": 0.16,
        "dynamic_range_p05_p95": 0.45,
    }
    fitted_halo, _ = calibrate_stress_to_stats(
        render_for,
        high_halo_target,
        vessel_mask=vessel_mask,
        initial=halo_init,
        max_iters=2,
        seed=11,
    )
    assert fitted_halo.bone_contrast > 0.0 and fitted_halo.motion_shift_px > 0.0
    assert fitted_halo.motion_rot_deg == halo_init.motion_rot_deg
    assert fitted_halo.motion_warp_px == halo_init.motion_warp_px
    halo_field = subtraction_halo_attenuation((96, 96), fitted_halo, seed=fitted_halo.seed)
    assert float(np.abs(halo_field).max()) > 1e-3


def test_perspective_wire_does_not_bridge_behind_source_and_scales_thickness():
    # Source at y=+240 (sdd=400, sod=240); midpoint y=+300 is behind the source (depth=-60).
    view = render.View(0.0, 0.0, (0.0, 0.0, 0.0), 100.0, size=100, sdd_mm=400.0)
    base = np.full((100, 100), render.BACKGROUND, dtype=np.float32)
    wire_gap = [
        [-30.0, 0.0, 0.0],
        [-20.0, 0.0, 0.0],
        [0.0, 300.0, 0.0],  # behind source -> NaN
        [20.0, 0.0, 0.0],
        [30.0, 0.0, 0.0],
    ]
    img_gap = render.frame(base, view, wire_gap, wire_radius_mm=0.5, seed=0)
    # Center column (x=50, row=50) must NOT be bridged by a dark stroke across the NaN gap.
    assert float(img_gap[50, 50]) > 150.0

    # Wire segment near source (y=+100) must project wider than isocenter, and far near detector
    # (y=-100) must minify thinner than isocenter even for the default 0.2 mm wire radius.
    wire_near = [[-10.0, 100.0, 0.0], [10.0, 100.0, 0.0]]
    wire_iso = [[-10.0, 0.0, 0.0], [10.0, 0.0, 0.0]]
    wire_far = [[-10.0, -100.0, 0.0], [10.0, -100.0, 0.0]]
    img_near = render.frame(base, view, wire_near, wire_radius_mm=0.2, seed=0)
    img_iso = render.frame(base, view, wire_iso, wire_radius_mm=0.2, seed=0)
    img_far = render.frame(base, view, wire_far, wire_radius_mm=0.2, seed=0)
    # Integrated darkness across the central column measures sub-pixel stroke thickness cleanly.
    dark_near = float((255.0 - img_near[:, 45:55].astype(float)).sum())
    dark_iso = float((255.0 - img_iso[:, 45:55].astype(float)).sum())
    dark_far = float((255.0 - img_far[:, 45:55].astype(float)).sum())
    assert dark_near > dark_iso > dark_far


def test_frame_stride_quantizes_pulsed_frames_and_rejects_read_noise_without_i0():
    with pytest.raises(ValueError, match="read_noise requires"):
        DSAStressParams(read_noise=5.0, i0=None)

    base = np.full((64, 64), render.BACKGROUND, dtype=np.float32)
    view = render.View(0.0, 0.0, (0.0, 0.0, 0.0), 80.0, size=64)
    wire = [[-15.0, 0.0, 0.0], [15.0, 0.0, 0.0]]
    pulsed = DSAStressParams(i0=300.0, frame_stride=2, seed=5)
    f0 = render.frame(base, view, wire, stress=pulsed, frame_index=0)
    f1 = render.frame(base, view, wire, stress=pulsed, frame_index=1)
    f2 = render.frame(base, view, wire, stress=pulsed, frame_index=2)
    assert np.array_equal(f0, f1)
    assert not np.array_equal(f0, f2)

    # Stride-only stress leaves roadmap pixels untouched while quantizing frame pulses.
    stride_only = DSAStressParams(frame_stride=2, seed=5)
    assert stride_only.has_visual_stress is False and stride_only.is_identity is False
    sf0 = render.frame(base, view, wire, stress=stride_only, frame_index=0)
    sf1 = render.frame(base, view, wire, stress=stride_only, frame_index=1)
    sf2 = render.frame(base, view, wire, stress=stride_only, frame_index=2)
    assert np.array_equal(sf0, sf1)
    assert not np.array_equal(sf0, sf2)


def test_bolus_handles_cycles_disconnected_components_and_unknown_inlet():
    class _Node:
        def __init__(self, nid, pos):
            self.id = nid
            self.position_mm = np.asarray(pos, float)

    class _Edge:
        def __init__(self, eid, a, b, pts):
            self.id = eid
            self.node_a = a
            self.node_b = b
            self._pts = np.asarray(pts, float)

    class _GraphAsset:
        def __init__(self):
            self.nodes = [
                _Node("inlet", [0, 0, 0]),
                _Node("left", [-10, 0, 10]),
                _Node("right", [10, 0, 10]),
                _Node("iso_a", [50, 0, 0]),
                _Node("iso_b", [50, 0, 20]),
            ]
            # Symmetric cycle (communicating artery between left & right) + disconnected vessel.
            self.edges = [
                _Edge("e_l", "inlet", "left", np.linspace([0, 0, 0], [-10, 0, 10], 5)),
                _Edge("e_r", "inlet", "right", np.linspace([0, 0, 0], [10, 0, 10], 5)),
                _Edge("comm", "left", "right", np.linspace([-10, 0, 10], [10, 0, 10], 9)),
                _Edge("disc", "iso_a", "iso_b", np.linspace([50, 0, 0], [50, 0, 20], 5)),
            ]

        def edge_arrays(self, e):
            return e._pts, None

    asset = _GraphAsset()
    p = DSAStressParams(bolus_phase=0.95, bolus_width=0.25)
    weights = edge_bolus_weights(asset, p, inlet_node="inlet")
    # Communicating edge midpoint is farther from inlet than its two endpoints -> stronger weight at phase=0.95.
    comm_w = weights[2]
    assert float(comm_w[4]) > float(comm_w[0])
    # Disconnected vessel receives zero contrast from this injection inlet.
    assert np.all(weights[3] == 0.0)

    with pytest.raises(ValueError, match="Unknown inlet_node"):
        edge_bolus_weights(asset, p, inlet_node="missing_node")


def test_chord_layer_uses_winning_geodesic_sample_weight_without_bleed():
    # Straight horizontal tube along x in [-20, 20] mm with a sharp step in bolus weight
    # at x = 0 (1.0 on the left, 0.2 on the right) and radius 4 mm (8 px at 80 mm / 160 px).
    view = render.View(0.0, 0.0, (0.0, 0.0, 0.0), 80.0, size=160)
    xs = np.linspace(-20.0, 20.0, 161)
    pts = np.column_stack([xs, np.zeros_like(xs), np.zeros_like(xs)])
    radii = np.full(len(xs), 4.0)
    weights = np.where(xs < 0.0, 1.0, 0.2).astype(np.float32)

    layer = render._chord_layer(view, pts, radii, weights=weights)
    # 2 pixels (1 mm) to the right of the step, well inside the 8 px disc radius of the
    # high-weight neighbor: the winning geometric sample owns the pixel, so chord is
    # 2 * 4.0 * 0.2 = 1.6 mm rather than being overwritten by the x < 0 neighbor (~7.7 mm).
    row = 80
    col_left = 76   # x = -2 mm -> weight 1.0 -> chord ~ 8.0 mm
    col_right = 82  # x = +1 mm -> weight 0.2 -> chord ~ 1.6 mm
    assert float(layer[row, col_left]) == pytest.approx(8.0, abs=0.15)
    assert float(layer[row, col_right]) == pytest.approx(1.6, abs=0.15)


def test_measure_dsa_stats_handles_uint16_images():
    img16 = np.full((64, 64), 52000, dtype=np.uint16)
    img16[28:36, 10:54] = 18000
    st = measure_dsa_stats(img16)
    assert 0.70 < st["bg_median"] < 0.85
    assert st["dynamic_range_p05_p95"] > 0.35


def test_bipolar_halo_preserved_without_white_clipping():
    asset = _branching_asset()
    view = _default_view(asset, size=160)
    # Standard motion_halo preset shows clear bright and dark lobes around BACKGROUND.
    rm_preset = render.roadmap(asset, view, stress="motion_halo")
    assert rm_preset.max() > render.BACKGROUND + 0.04
    assert rm_preset.min() < render.BACKGROUND - 0.04
    assert rm_preset.max() < 1.0

    # Extreme valid bone+motion settings still preserve bright gradients without clipping to 1.0.
    extreme = DSAStressParams(
        bone_contrast=1.0,
        motion_shift_px=12.0,
        motion_rot_deg=3.0,
        motion_warp_px=3.0,
    )
    rm_ext = render.roadmap(asset, view, stress=extreme)
    assert rm_ext.max() > render.BACKGROUND + 0.12
    assert rm_ext.max() < 0.995
    assert int(np.sum(rm_ext >= 0.999)) == 0


def test_frame_seed_reseeds_clutter_and_perspective_wire_minifies():
    # Clutter responds to the seed kwarg passed to render.frame and distinguishes mirrored C-arm angles.
    view_ortho = render.View(0.0, 0.0, (0.0, 0.0, 0.0), 80.0, size=128)
    base = np.full((128, 128), render.BACKGROUND, dtype=np.float32)
    f_a = render.frame(base, view_ortho, np.zeros((0, 3)), stress="device_clutter", seed=3)
    f_b = render.frame(base, view_ortho, np.zeros((0, 3)), stress="device_clutter", seed=9)
    mask_a = f_a < 140
    mask_b = f_b < 140
    assert mask_a.sum() > 50 and mask_b.sum() > 50
    assert not np.array_equal(mask_a, mask_b)

    clut = DSA_STRESS_PRESETS["device_clutter"]
    c_pos = clutter_attenuation((96, 96), clut, lao_deg=20.0, cra_deg=10.0, seed=5)
    c_neg = clutter_attenuation((96, 96), clut, lao_deg=-20.0, cra_deg=-10.0, seed=5)
    c_flip = clutter_attenuation((96, 96), clut, lao_deg=-20.0, cra_deg=10.0, seed=5)
    assert not np.allclose(c_pos, c_neg)
    assert not np.allclose(c_pos, c_flip)

    # Default 0.2 mm wire minifies when farther from X-ray source than isocenter.
    # For AP (lao=0, cra=0), view_direction is (0, -1, 0), so y = -240 is farther from source
    # than isocenter (y = 0) and y = +180 is closer to source.
    view_persp = render.View(0.0, 0.0, (0.0, 0.0, 0.0), 60.0, size=160, sdd_mm=800.0)
    base_p = np.full((160, 160), render.BACKGROUND, dtype=np.float32)
    wire_iso = np.array([[0.0, 0.0, -15.0], [0.0, 0.0, 15.0]])
    wire_far = np.array([[0.0, -240.0, -15.0], [0.0, -240.0, 15.0]])
    wire_near = np.array([[0.0, 180.0, -15.0], [0.0, 180.0, 15.0]])

    def _mean_row_darkness(pts):
        f = render.frame(base_p, view_persp, pts, wire_radius_mm=0.2, seed=0)
        # Measure effective wire cross-section integral across the horizontal midline.
        mid = f[75:85, :].astype(float) / 255.0
        return float(np.clip(render.BACKGROUND - mid, 0.0, 1.0).sum(axis=1).mean())

    w_far = _mean_row_darkness(wire_far)
    w_iso = _mean_row_darkness(wire_iso)
    w_near = _mean_row_darkness(wire_near)
    assert w_far < w_iso < w_near


def test_session_set_view_preserves_perspective_sdd_mm():
    from lumen.agent.session import AgentTask, Session

    class _Sim:
        def body_positions(self):
            return np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 10.0]])

    class _Route:
        points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 40.0]])
        cum_s = np.array([0.0, 40.0])

        def project(self, _pt):
            return type("Proj", (), {"s": 0.0})()

    class _Node:
        def __init__(self, nid, pos):
            self.id = nid
            self.position_mm = np.asarray(pos, float)

    class _Asset:
        nodes = [_Node("target", [0.0, 0.0, 40.0])]
        edges = []

    class _FakeEnv:
        sim = _Sim()
        route_frame = _Route()
        asset = _Asset()
        target_node = "target"
        device_radius_mm = 0.2
        steps = 0
        L = 40.0
        _tip_best = 0.0

        def reset(self):
            return None, {}

    task = AgentTask("stub", "stub", "target", "easy")
    session = Session(task, agent="test", size=64, env=_FakeEnv())
    session.view = render.View(0.0, 0.0, session.view.center, session.view.field_mm, 64, sdd_mm=1000.0)
    session.call("set_view", {"lao_deg": 25.0, "cra_deg": 10.0, "field_mm": 30.0})
    assert session.view.sdd_mm == 1000.0
    assert session.view.lao == 25.0
    assert session.view.cra == 10.0


