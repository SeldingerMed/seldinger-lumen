"""Tests for the stressed 2D-3D registration pack generator and stress scorer."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lumen.registration_pack import generate as gen
from lumen.registration_pack import score as reg_score
from lumen.registration_pack import stress as reg_stress
from lumen.sensors.dsa_stress import DSAStressParams


def _rot_z(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    m = np.eye(4)
    m[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    return m


def test_clean_stressed_render_matches_generate_byte_for_byte():
    branches = gen.build_tree()
    pose = reg_stress._reference_pose_matrix()
    expected_img, expected_ov, expected_masks = gen.render(branches, pose)
    img, ov, masks, meta = reg_stress.render_stressed(branches, pose, stress="clean")
    np.testing.assert_array_equal(img, expected_img)
    np.testing.assert_array_equal(ov, expected_ov)
    for k in expected_masks:
        np.testing.assert_array_equal(masks[k], expected_masks[k])
    assert meta["visibility"]["hidden"] == []
    assert len(meta["visibility"]["visible"]) == len(branches)


def test_bolus_weights_follow_tree_geodesic_and_reject_cycles():
    branches = gen.build_tree()
    early = reg_stress.branch_bolus_weights(
        branches, DSAStressParams(bolus_phase=0.15, bolus_width=0.20)
    )
    late = reg_stress.branch_bolus_weights(
        branches, DSAStressParams(bolus_phase=0.90, bolus_width=0.22)
    )
    # Root inlet b00 fills early and washes out late; distal leaf b08 fills late.
    assert float(early["b00"].mean()) > float(early["b08"].mean())
    assert float(late["b08"].mean()) > float(late["b00"].mean())

    cyclic = [
        {"id": "a", "parent": "b", "points_mm": [[0, 0, 0], [0, 0, 10]]},
        {"id": "b", "parent": "a", "points_mm": [[0, 0, 10], [0, 0, 20]]},
    ]
    with pytest.raises(ValueError, match="Cycle"):
        reg_stress.branch_bolus_weights(cyclic, DSAStressParams(bolus_phase=0.5))


def test_stressed_render_preserves_bipolar_halos_and_degrades_cnr():
    from lumen.sensors.realism import _gaussian_blur

    branches = gen.build_tree()
    pose = reg_stress._reference_pose_matrix()
    img_clean, _, masks_clean, meta_clean = reg_stress.render_stressed(branches, pose, stress="clean")
    img_halo, _, _, meta_halo = reg_stress.render_stressed(branches, pose, stress="motion_halo")
    img_severe, _, _, meta_severe = reg_stress.render_stressed(branches, pose, stress="severe")
    img_wash, _, _, meta_wash = reg_stress.render_stressed(branches, pose, stress="bolus_washout")

    # Motion halo keeps bright lobes strictly below white clip (255) and bipolar around bg
    # in far-from-vessel background pixels (where clean is completely uniform at 1.0).
    vmask = np.zeros_like(img_clean, dtype=bool)
    for m in masks_clean.values():
        vmask |= m
    far_bg = _gaussian_blur(vmask.astype(float), 10.0) < 0.01
    clean_bg = img_clean[far_bg].astype(float) / 255.0
    halo_bg = img_halo[far_bg].astype(float) / 255.0

    assert float(clean_bg.std()) == 0.0
    assert img_halo.max() < 255
    assert float(halo_bg.max()) > reg_stress.STRESSED_BACKGROUND + 0.025
    assert float(halo_bg.min()) < reg_stress.STRESSED_BACKGROUND - 0.025
    assert float(halo_bg.std()) > 0.003
    assert meta_severe["image_stats"]["vessel_cnr"] < meta_clean["image_stats"]["vessel_cnr"]
    assert not np.array_equal(img_clean, img_severe)
    # Bolus washout dims proximal inlet relative to distal branches and omits hidden branches
    # completely from both the rendered image and territory masks.
    assert meta_wash["visibility"]["branch_contrast"]["b00"] < meta_wash["visibility"]["branch_contrast"]["b08"]
    # Explicit bolus-only phase where proximal b00 falls strictly below visibility_threshold:
    bolus_only = DSAStressParams(bolus_phase=0.92, bolus_width=0.22, bolus_attenuation_scale=0.6)
    img_bo, _, masks_bo, meta_bo = reg_stress.render_stressed(
        branches, pose, stress=bolus_only, visibility_threshold=0.25
    )
    assert "b00" in meta_bo["visibility"]["hidden"]
    assert not masks_bo["inlet"].any()
    # Pixels in the hidden inlet-only region must remain at STRESSED_BACKGROUND (no painted vessel).
    inlet_only = masks_clean["inlet"] & ~(
        masks_clean["west"] | masks_clean["apical"] | masks_clean["east"]
    )
    assert inlet_only.sum() > 200
    expected_bg = int(round(reg_stress.STRESSED_BACKGROUND * 255.0))
    assert np.all(np.abs(img_bo[inlet_only].astype(int) - expected_bg) <= 1)
    # Effective stress records the actual CArm SDD_MM and single-frame stride.
    assert meta_severe["effective_stress"]["perspective_sdd_mm"] == gen.SDD_MM
    assert meta_severe["effective_stress"]["frame_stride"] == 1


def test_generated_pack_is_blind_deterministic_and_passes_standalone_score_py(tmp_path):
    pack_a = reg_stress.generate_stress_pack(
        tmp_path / "pack_a",
        presets=("clean", "mild", "moderate", "severe"),
        seed=5,
    )
    pack_b = reg_stress.generate_stress_pack(
        tmp_path / "pack_b",
        presets=("clean", "mild", "moderate", "severe"),
        seed=5,
    )
    score_script = Path(reg_score.__file__)

    for name, case_a in pack_a.items():
        case_b = pack_b[name]
        # Blind problem/ has exact 3 files and exact 6 manifest keys (no stress leakage).
        assert {p.name for p in (case_a / "problem").iterdir()} == {
            "image.png",
            "geometry.json",
            "problem.json",
        }
        manifest = json.loads((case_a / "problem" / "problem.json").read_text())
        assert set(manifest) == {"schema", "case_id", "provenance", "geometry", "image", "camera"}
        assert manifest["provenance"] == "procedural"
        assert (case_a / "answer" / "stress.json").is_file()
        assert (case_a / "answer" / "visibility.json").is_file()

        # Byte-identical deterministic rebuild.
        assert (case_a / "problem" / "image.png").read_bytes() == (
            case_b / "problem" / "image.png"
        ).read_bytes()

        # Official standalone stdlib score.py accepts the generated case and scores 0.0 on answer pose.
        proc = subprocess.run(
            [sys.executable, "-I", "-S", str(score_script), str(case_a), str(case_a / "answer" / "pose.json")],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        out = json.loads(proc.stdout)
        assert out["rms_3d_mm"] == pytest.approx(0.0, abs=1e-9)
        assert out["rms_reprojection_px"] == pytest.approx(0.0, abs=1e-9)


def test_score_registration_stress_sweep_exact_se3_visibility_and_breaking_point(tmp_path):
    cases = reg_stress.generate_stress_pack(
        tmp_path / "sweep",
        presets=("clean", "moderate", "severe"),
        seed=3,
    )
    ref_pose = reg_stress._reference_pose_matrix()

    def _est(case_dir: Path, delta_rot_deg: float, dt: tuple[float, float, float]) -> dict:
        cid = json.loads((case_dir / "problem" / "problem.json").read_text())["case_id"]
        delta = _rot_z(delta_rot_deg)
        delta[:3, 3] = list(dt)
        # Apply delta in camera space: T_est = delta @ T_ref
        t_est = delta @ ref_pose
        return {
            "schema": reg_score.SCHEMA,
            "case_id": cid,
            "model_to_camera_mm": t_est.tolist(),
        }

    estimates = {
        "clean": _est(cases["clean"], 0.0, (0.0, 0.0, 0.0)),
        "moderate": _est(cases["moderate"], 0.0, (3.0, 4.0, 0.0)),  # exact 5 mm translation
        "severe": _est(cases["severe"], 10.0, (0.0, 0.0, 12.0)),    # 10 deg + 12 mm depth
    }
    vis_preds = {}
    for name, cdir in cases.items():
        vis = json.loads((cdir / "answer" / "visibility.json").read_text())
        vis_preds[name] = list(vis["visible"])

    report = reg_stress.score_registration_stress_sweep(
        cases,
        estimates,
        visibility_preds_by_preset=vis_preds,
        rms_3d_limit_mm=6.0,
        reproj_limit_px=4.0,
    )
    assert report["results"]["clean"]["rms_3d_mm"] == pytest.approx(0.0, abs=1e-9)
    assert report["results"]["clean"]["rotation_error_deg"] == pytest.approx(0.0, abs=1e-6)
    assert report["results"]["moderate"]["translation_error_mm"] == pytest.approx(5.0, abs=1e-9)
    assert report["results"]["moderate"]["rms_3d_mm"] == pytest.approx(5.0, abs=1e-9)
    assert report["results"]["moderate"]["in_plane_error_mm"] == pytest.approx(5.0, abs=1e-9)
    assert report["results"]["moderate"]["depth_error_mm"] == pytest.approx(0.0, abs=1e-9)
    assert report["results"]["severe"]["rotation_error_deg"] == pytest.approx(10.0, abs=1e-6)
    assert report["results"]["severe"]["depth_error_mm"] == pytest.approx(12.0, abs=1e-6)
    assert report["results"]["severe"]["in_plane_error_mm"] == pytest.approx(0.0, abs=1e-6)
    assert report["results"]["severe"]["translation_error_mm"] == pytest.approx(12.0, abs=1e-6)
    assert report["breaking_point_3d_mm"] == "severe"
    assert report["results"]["clean"]["visibility"]["f1"] == 1.0
    assert "| Stress | 3D RMS (mm) |" in report["table"]

    # Unknown branch IDs in predicted_visible raise ValidationError.
    with pytest.raises(reg_score.ValidationError, match="unknown branch IDs"):
        reg_stress.score_registration_case(
            cases["clean"], estimates["clean"], predicted_visible=["b00", "not_a_branch"]
        )


def test_cli_generates_stressed_registration_pack_and_refuses_overwrite(tmp_path):
    dest = tmp_path / "cli-stress-pack"
    cmd = [
        sys.executable,
        "-m",
        "lumen.registration_pack.stress",
        str(dest),
        "--presets",
        "clean",
        "mild",
        "--seed",
        "2",
    ]
    r1 = subprocess.run(cmd, capture_output=True, text=True)
    assert r1.returncode == 0, r1.stderr
    assert (dest / "stress-clean-v1" / "problem" / "image.png").is_file()
    assert (dest / "stress-mild-v1" / "answer" / "stress.json").is_file()

    r2 = subprocess.run(cmd, capture_output=True, text=True)
    assert r2.returncode != 0 and "FileExistsError" in r2.stderr
