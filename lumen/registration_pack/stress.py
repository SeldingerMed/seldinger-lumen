"""Stressed 2D-3D registration case generator and pose/visibility stress scorer.

Extends ``lumen.registration_pack`` with deterministic physical DSA visual stressors
(graph-propagated contrast bolus, bone/skull subtraction halos, late venous blush,
radiopaque device/coil clutter, and detector physics via ``lumen.sensors.dsa_stress``)
while preserving the exact ``lumen-registration/1`` blind problem format and
``lumen-rigid-pose/1`` scoring contract enforced by ``lumen.registration_pack.score``.

All cases always render through ``generate.make_carm()``'s calibrated divergent-beam
pinhole C-arm (``SDD_MM = 600.0``) as single-frame exposures (``frame_stride = 1``) so
the camera intrinsics in ``problem/problem.json`` remain exact. Stressor metadata lives
only under ``answer/stress.json`` to prevent blind-problem leakage.

Pure NumPy and the Python standard library. All outputs are procedural, Apache-2.0,
and non-clinical simulation diagnostics.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from lumen.registration_pack import generate as gen
from lumen.registration_pack import score as reg_score
from lumen.sensors.dsa_stress import (
    DSA_STRESS_PRESETS,
    PRESET_ORDER,
    DSAStressParams,
    _bolus_wave,
    apply_detector_stress,
    clutter_attenuation,
    measure_dsa_stats,
    resolve_stress,
    subtraction_halo_attenuation,
    venous_blush_attenuation,
)

STRESSED_BACKGROUND = 0.85
DEFAULT_VISIBILITY_THRESHOLD = 0.25


def _reference_pose_matrix() -> np.ndarray:
    pose_path = Path(__file__).parent / gen.CASE_ID / "answer" / "pose.json"
    data = json.loads(pose_path.read_text(encoding="utf-8"))
    return np.asarray(data["model_to_camera_mm"], dtype=float)


def _pose_to_carm_angles_deg(pose: np.ndarray) -> tuple[float, float]:
    """Derive deterministic view-dependent (lao_deg, cra_deg) from a rigid pose matrix."""
    rot = np.asarray(pose[:3, :3], dtype=float)
    lao_deg = math.degrees(math.atan2(float(rot[0, 2]), float(rot[2, 2])))
    cra_deg = math.degrees(math.asin(float(np.clip(-rot[1, 2], -1.0, 1.0))))
    return lao_deg, cra_deg


def branch_bolus_weights(
    branches: Sequence[dict],
    params: DSAStressParams,
) -> dict[str, np.ndarray]:
    """Per-branch centerline contrast weights propagated by geodesic depth from tree root."""
    branch_list = list(branches)
    if not branch_list:
        return {}

    by_id = {b["id"]: b for b in branch_list}
    if len(by_id) != len(branch_list):
        raise ValueError("Duplicate branch IDs in registration geometry")
    arcs: dict[str, np.ndarray] = {}
    for b in branch_list:
        pts = np.asarray(b["points_mm"], dtype=float)
        if len(pts) < 2:
            arcs[b["id"]] = np.zeros(len(pts), dtype=float)
        else:
            arcs[b["id"]] = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]

    scale = float(params.bolus_attenuation_scale)
    if params.bolus_phase is None:
        return {
            b["id"]: np.full(len(arcs[b["id"]]), scale, dtype=np.float32)
            for b in branch_list
        }

    start_depth: dict[str, float] = {}

    def _start_depth(bid: str, visiting: set[str]) -> float:
        if bid in start_depth:
            return start_depth[bid]
        if bid in visiting:
            raise ValueError(f"Cycle detected in registration branch tree at {bid!r}")
        parent_id = by_id[bid].get("parent")
        if parent_id is None:
            start_depth[bid] = 0.0
            return 0.0
        if parent_id not in by_id:
            raise ValueError(f"Branch {bid!r} references unknown parent {parent_id!r}")
        visiting.add(bid)
        p_depth = _start_depth(parent_id, visiting) + float(arcs[parent_id][-1])
        visiting.remove(bid)
        start_depth[bid] = p_depth
        return p_depth

    depths: dict[str, np.ndarray] = {}
    max_depth = 0.0
    for b in branch_list:
        bid = b["id"]
        d = _start_depth(bid, set()) + arcs[bid]
        depths[bid] = d
        if d.size:
            max_depth = max(max_depth, float(d[-1]))

    max_depth = max(max_depth, 1e-6)
    return {
        bid: (scale * _bolus_wave(np.clip(d / max_depth, 0.0, 1.0), params.bolus_phase, params.bolus_width)).astype(np.float32)
        for bid, d in depths.items()
    }


def _resolve_pack_stress(
    stress: str | DSAStressParams | dict | None,
    *,
    seed: int | None = None,
) -> tuple[DSAStressParams, bool]:
    """Resolve stress for registration_pack's fixed CArm (SDD_MM=600) and single frame.

    Returns ``(effective_params, has_pack_stress)`` where ``has_pack_stress`` is True
    only when at least one stressor applicable to single-frame calibrated CArm rendering
    is active.
    """
    raw = resolve_stress(stress, seed=seed)
    pack_only = replace(raw, perspective_sdd_mm=None, frame_stride=1)
    effective = replace(pack_only, perspective_sdd_mm=gen.SDD_MM)
    return effective, pack_only.has_visual_stress


def render_stressed(
    branches: Sequence[dict],
    pose: np.ndarray,
    stress: str | DSAStressParams | dict | None = "clean",
    *,
    seed: int | None = None,
    visibility_threshold: float = DEFAULT_VISIBILITY_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict]:
    """Render a stressed divergent-beam DRR of ``branches`` through ``generate.make_carm()``.

    When ``stress`` has no pack-applicable visual stressors (e.g. ``"clean"``), output
    pixels match ``lumen.registration_pack.generate.render`` identically.

    Returns ``(image_u8, overlay_rgb, masks_by_territory, metadata)`` where ``metadata``
    carries ``effective_stress``, ``visibility`` (``visible``, ``hidden``,
    ``branch_contrast``, ``visibility_threshold``), and ``image_stats``.
    """
    if isinstance(visibility_threshold, bool) or not isinstance(visibility_threshold, (int, float)) or not (
        0.0 < float(visibility_threshold) <= 2.0
    ):
        raise ValueError(f"visibility_threshold must be in (0, 2], got {visibility_threshold!r}")

    reg_score._validate_rigid(np.asarray(pose, dtype=float).tolist(), "pose")
    pose_arr = np.asarray(pose, dtype=float)
    st, has_pack_stress = _resolve_pack_stress(stress, seed=seed)
    branch_list = list(branches)

    weights = branch_bolus_weights(branch_list, st)
    raw_contrast = {
        b["id"]: float(np.mean(weights[b["id"]])) if len(weights[b["id"]]) else 0.0
        for b in branch_list
    }
    branch_contrast = {bid: round(val, 4) for bid, val in raw_contrast.items()}
    visible = [b["id"] for b in branch_list if raw_contrast[b["id"]] >= visibility_threshold]
    visible_set = set(visible)
    hidden = [b["id"] for b in branch_list if b["id"] not in visible_set]
    active_branches = [b for b in branch_list if b["id"] in visible_set]

    if not has_pack_stress:
        img, overlay, masks = gen.render(active_branches, pose_arr)
        vessel_mask = np.zeros((gen.NV, gen.NU), dtype=bool)
        for m in masks.values():
            vessel_mask |= m
        meta = {
            "effective_stress": st.to_dict(),
            "visibility": {
                "visibility_threshold": float(visibility_threshold),
                "visible": visible,
                "hidden": hidden,
                "branch_contrast": branch_contrast,
            },
            "image_stats": measure_dsa_stats(img, vessel_mask=vessel_mask if vessel_mask.any() else None),
        }
        return img, overlay, masks, meta

    carm = gen.make_carm()
    big = gen.NU * gen.SS
    attn = np.zeros((gen.NV * gen.SS, big), dtype=float)
    terr_attn = np.zeros((len(gen.TERRITORY_NAMES), gen.NV * gen.SS, big), dtype=float)
    terr_idx = {t: i for i, t in enumerate(gen.TERRITORY_NAMES)}
    mm_per_px = gen.WIDTH_MM * gen.OBJECT_DEPTH_MM / gen.SDD_MM / big

    apical_uvs: list[tuple[float, float]] = []
    all_uvs: list[tuple[float, float]] = []

    for b in branch_list:
        pts = np.asarray(b["points_mm"], dtype=float)
        cam = (pose_arr[:3, :3] @ pts.T).T + pose_arr[:3, 3]
        uv = np.array([carm.project(p) for p in cam])
        cols, rows = uv[:, 0], (big - 1) - uv[:, 1]
        valid_uv = np.isfinite(cols) & np.isfinite(rows)
        if valid_uv.any():
            native_c = float(np.mean(cols[valid_uv])) / gen.SS
            native_r = float(np.mean(rows[valid_uv])) / gen.SS
            all_uvs.append((native_c, native_r))
            if b["territory"] == "apical":
                apical_uvs.append((native_c, native_r))
        # Hidden branches contribute zero vessel attenuation and claim no territory mask,
        # matching selective exposure semantics so visibility.json agrees with image pixels.
        if b["id"] not in visible_set:
            continue
        w_branch = weights[b["id"]]
        r0 = b["radius_mm"]
        ti = terr_idx[b["territory"]]
        for i in range(len(pts) - 1):
            x0, y0, x1, y1 = cols[i], rows[i], cols[i + 1], rows[i + 1]
            if not all(np.isfinite([x0, y0, x1, y1])):
                continue
            w_seg = 0.5 * (float(w_branch[i]) + float(w_branch[i + 1]))
            if w_seg <= 1e-6:
                continue
            depth = 0.5 * (cam[i, 2] + cam[i + 1, 2])
            mag = gen.SDD_MM / max(depth, 1e-6)
            r_mm = r0 * (1.0 - 0.4 * i / max(1, len(pts) - 2))
            r_px = max(1.0, r_mm * mag * big / gen.WIDTH_MM)
            gen._paint(attn, terr_attn[ti], x0, y0, x1, y1, r_px, mm_per_px * w_seg)

    attn_ds = attn.reshape(gen.NV, gen.SS, gen.NU, gen.SS).mean(axis=(1, 3))
    terr_ds = terr_attn.reshape(len(gen.TERRITORY_NAMES), gen.NV, gen.SS, gen.NU, gen.SS).mean(
        axis=(2, 4)
    )
    claimed = terr_ds.sum(axis=0) > 1e-9
    terr_map = terr_ds.argmax(axis=0)
    masks = {t: claimed & (terr_map == i) for t, i in terr_idx.items()}

    # Compose optical-depth stressors over STRESSED_BACKGROUND so bipolar bright/dark
    # subtraction halos stay strictly below 1.0 without flat-clipping.
    lao_deg, cra_deg = _pose_to_carm_angles_deg(pose_arr)
    shape = (gen.NV, gen.NU)
    att = gen.MU_PER_MM * attn_ds
    halo = subtraction_halo_attenuation(shape, st, lao_deg=lao_deg, cra_deg=cra_deg, seed=st.seed)
    if halo.any():
        headroom = float(-np.log(STRESSED_BACKGROUND / 0.99))
        halo = np.where(halo < 0.0, headroom * np.tanh(halo / headroom), halo)
    att = att + halo
    att = att + venous_blush_attenuation(shape, st.venous_overlap, seed=st.seed)

    target_uv = None
    if apical_uvs:
        target_uv = (
            float(np.mean([p[0] for p in apical_uvs])),
            float(np.mean([p[1] for p in apical_uvs])),
        )
    elif all_uvs:
        target_uv = (
            float(np.mean([p[0] for p in all_uvs])),
            float(np.mean([p[1] for p in all_uvs])),
        )
    att = att + clutter_attenuation(
        shape, st, target_uv=target_uv, lao_deg=lao_deg, cra_deg=cra_deg, seed=st.seed
    )

    trans = np.clip(STRESSED_BACKGROUND * np.exp(-att), 0.01, 0.995).astype(np.float32)
    trans = apply_detector_stress(trans, st, seed=st.seed)
    img = np.clip(trans * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

    base_rgb = np.stack([img, img, img], axis=2)
    overlay = base_rgb.copy()
    for t in terr_idx:
        sel = masks[t] & (attn_ds > 0.05)
        color = np.asarray(gen.TERRITORY_RGB[t], dtype=float)
        overlay[sel] = (0.35 * overlay[sel] + 0.65 * color).astype(np.uint8)

    vessel_mask = claimed & (attn_ds > 0.05)
    meta = {
        "effective_stress": st.to_dict(),
        "visibility": {
            "visibility_threshold": float(visibility_threshold),
            "visible": visible,
            "hidden": hidden,
            "branch_contrast": branch_contrast,
        },
        "image_stats": measure_dsa_stats(
            img, vessel_mask=vessel_mask if vessel_mask.any() else None
        ),
    }
    return img, overlay, masks, meta


def generate_stressed_case(
    case_dir: Path | str,
    stress: str | DSAStressParams | dict | None = "clean",
    *,
    pose: np.ndarray | None = None,
    seed: int | None = None,
    case_id: str | None = None,
    visibility_threshold: float = DEFAULT_VISIBILITY_THRESHOLD,
) -> Path:
    """Write one stressed ``lumen-registration/1`` case into a fresh directory."""
    out = Path(case_dir)
    st = resolve_stress(stress, seed=seed)
    cid = case_id or f"stress-{st.preset or 'custom'}-v1"
    pose_arr = _reference_pose_matrix() if pose is None else np.asarray(pose, dtype=float)
    reg_score._validate_rigid(pose_arr.tolist(), "pose")

    branches = gen.build_tree()
    img, overlay, masks, meta = render_stressed(
        branches,
        pose_arr,
        st,
        seed=st.seed,
        visibility_threshold=visibility_threshold,
    )

    out.mkdir(parents=True, exist_ok=False)
    problem, answer = out / "problem", out / "answer"
    problem.mkdir()
    answer.mkdir()

    gen.write_png(problem / "image.png", img)
    gen._json(problem / "geometry.json", {"branches": branches})
    # Blind manifest matches exact lumen-registration/1 schema (no stress/answer leakage).
    (problem / "problem.json").write_text(
        json.dumps(
            {
                "schema": "lumen-registration/1",
                "case_id": cid,
                "provenance": gen.PROVENANCE,
                "geometry": "geometry.json",
                "image": "image.png",
                "camera": gen._camera_params(),
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )

    (answer / "pose.json").write_text(
        json.dumps(
            {
                "schema": reg_score.SCHEMA,
                "case_id": cid,
                "model_to_camera_mm": pose_arr.tolist(),
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    terr_map = {t: f"mask_{t}.png" for t, m in masks.items() if m.any()}
    for t, fname in terr_map.items():
        gen.write_png(answer / fname, (masks[t] * 255).astype(np.uint8))
    (answer / "territories.json").write_text(
        json.dumps(terr_map, indent=1) + "\n", encoding="utf-8"
    )
    gen.write_png(answer / "overlay.png", overlay)
    (answer / "visibility.json").write_text(
        json.dumps(meta["visibility"], indent=1) + "\n", encoding="utf-8"
    )
    (answer / "stress.json").write_text(
        json.dumps(
            {
                "stress": meta["effective_stress"],
                "image_stats": meta["image_stats"],
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    return out


def generate_stress_pack(
    destination: Path | str,
    *,
    presets: Sequence[str] = PRESET_ORDER,
    seed: int | None = None,
    pose: np.ndarray | None = None,
    visibility_threshold: float = DEFAULT_VISIBILITY_THRESHOLD,
) -> dict[str, Path]:
    """Generate a directory of stressed registration cases, one per preset."""
    preset_list = list(presets)
    if not preset_list:
        raise ValueError("presets must be non-empty")
    if len(set(preset_list)) != len(preset_list):
        raise ValueError(f"Duplicate presets in {preset_list!r}")
    # Validate all presets before creating destination directory.
    resolved = [(name, resolve_stress(name, seed=seed)) for name in preset_list]

    root = Path(destination)
    root.mkdir(parents=True, exist_ok=False)
    out: dict[str, Path] = {}
    for name, st in resolved:
        cid = f"stress-{name}-v1"
        out[name] = generate_stressed_case(
            root / cid,
            stress=st,
            pose=pose,
            case_id=cid,
            visibility_threshold=visibility_threshold,
        )
    return out


def pose_error_metrics(pose_ref, pose_est) -> dict[str, float]:
    """Compute camera-frame SE(3) rotation (deg) and translation (mm) errors.

    Decomposes the left-multiplied camera-frame relative transform
    ``T_rel = T_est @ inv(T_ref)`` (so ``T_est = T_rel @ T_ref``):
    ``R_rel = R_est @ R_ref.T`` and ``t_rel = t_est - R_rel @ t_ref``.
    """
    r_ref_list, t_ref_list = reg_score._validate_rigid(pose_ref, "pose_ref")
    r_est_list, t_est_list = reg_score._validate_rigid(pose_est, "pose_est")
    r_ref = np.asarray(r_ref_list, dtype=float)
    r_est = np.asarray(r_est_list, dtype=float)
    t_ref = np.asarray(t_ref_list, dtype=float)
    t_est = np.asarray(t_est_list, dtype=float)

    r_rel = r_est @ r_ref.T
    # Numerically accurate SO(3) geodesic angle near both 0 and 180 deg via atan2(sin, cos).
    vee = np.array(
        [
            r_rel[2, 1] - r_rel[1, 2],
            r_rel[0, 2] - r_rel[2, 0],
            r_rel[1, 0] - r_rel[0, 1],
        ],
        dtype=float,
    )
    sin_theta = 0.5 * float(np.linalg.norm(vee))
    cos_theta = 0.5 * (float(np.trace(r_rel)) - 1.0)
    rot_err_deg = math.degrees(math.atan2(sin_theta, cos_theta))
    t_rel = t_est - r_rel @ t_ref
    return {
        "rotation_error_deg": rot_err_deg,
        "translation_error_mm": float(np.linalg.norm(t_rel)),
        "in_plane_error_mm": float(math.hypot(float(t_rel[0]), float(t_rel[1]))),
        "depth_error_mm": float(abs(float(t_rel[2]))),
    }


def score_registration_case(
    case_dir: Path | str,
    estimate: Path | str | Mapping,
    *,
    predicted_visible: Sequence[str] | None = None,
) -> dict:
    """Score one pose estimate (and optional visible-branch prediction) on a registration case."""
    root = Path(case_dir)
    if isinstance(estimate, Mapping):
        est_obj = dict(estimate)
        with tempfile.TemporaryDirectory() as td:
            est_path = Path(td) / "estimate.json"
            est_path.write_text(json.dumps(est_obj), encoding="utf-8")
            base = reg_score.score(str(root), str(est_path))
    else:
        est_path = Path(estimate)
        base = reg_score.score(str(root), str(est_path))
        est_obj = json.loads(est_path.read_text(encoding="utf-8"))

    ref_obj = json.loads((root / "answer" / "pose.json").read_text(encoding="utf-8"))
    se3 = pose_error_metrics(ref_obj["model_to_camera_mm"], est_obj["model_to_camera_mm"])
    result = {**base, **se3}

    if predicted_visible is not None:
        vis_path = root / "answer" / "visibility.json"
        if not vis_path.is_file():
            raise reg_score.ValidationError(f"missing visibility ground truth: {vis_path}")
        vis = json.loads(vis_path.read_text(encoding="utf-8"))
        gt_visible = set(vis["visible"])
        gt_hidden = set(vis["hidden"])
        all_ids = gt_visible | gt_hidden
        pred_set = set(predicted_visible)
        unknown = sorted(pred_set - all_ids)
        if unknown:
            raise reg_score.ValidationError(
                f"predicted_visible contains unknown branch IDs: {unknown}"
            )
        tp = len(pred_set & gt_visible)
        fp = len(pred_set & gt_hidden)
        fn = len(gt_visible - pred_set)
        tn = len(gt_hidden - pred_set)
        prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if not gt_visible else 0.0)
        rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        acc = (tp + tn) / max(len(all_ids), 1)
        result["visibility"] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "accuracy": round(acc, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }
    return result


def score_registration_stress_sweep(
    cases_by_preset: Mapping[str, Path | str],
    estimates_by_preset: Mapping[str, Path | str | Mapping],
    *,
    visibility_preds_by_preset: Mapping[str, Sequence[str]] | None = None,
    rms_3d_limit_mm: float = 5.0,
    reproj_limit_px: float = 4.0,
) -> dict:
    """Score registration pose (and optional visibility) estimates across DSA stress presets."""
    if not cases_by_preset:
        raise ValueError("cases_by_preset must be non-empty")
    if rms_3d_limit_mm <= 0 or not math.isfinite(rms_3d_limit_mm):
        raise ValueError(f"rms_3d_limit_mm must be positive and finite, got {rms_3d_limit_mm!r}")
    if reproj_limit_px <= 0 or not math.isfinite(reproj_limit_px):
        raise ValueError(f"reproj_limit_px must be positive and finite, got {reproj_limit_px!r}")

    presets = list(cases_by_preset.keys())
    results: dict[str, dict] = {}
    bp_3d: str | None = None
    bp_reproj: str | None = None

    for name in presets:
        if name not in estimates_by_preset:
            raise KeyError(f"Missing pose estimate for stress preset {name!r}")
        pred_vis = (
            visibility_preds_by_preset.get(name)
            if visibility_preds_by_preset is not None
            else None
        )
        res = score_registration_case(
            cases_by_preset[name],
            estimates_by_preset[name],
            predicted_visible=pred_vis,
        )
        results[name] = res
        if bp_3d is None and res["rms_3d_mm"] > rms_3d_limit_mm:
            bp_3d = name
        if bp_reproj is None and res["rms_reprojection_px"] > reproj_limit_px:
            bp_reproj = name

    has_vis = any("visibility" in r for r in results.values())
    if has_vis:
        lines = [
            "| Stress | 3D RMS (mm) | Reproj RMS (px) | Rot err (deg) | Trans err (mm) | Vis F1 |",
            "|---|---|---|---|---|---|",
        ]
    else:
        lines = [
            "| Stress | 3D RMS (mm) | Reproj RMS (px) | Rot err (deg) | Trans err (mm) |",
            "|---|---|---|---|---|",
        ]
    for name in presets:
        r = results[name]
        row = (
            f"| {name} | {r['rms_3d_mm']:.2f} | {r['rms_reprojection_px']:.2f} | "
            f"{r['rotation_error_deg']:.2f} | {r['translation_error_mm']:.2f} |"
        )
        if has_vis:
            vis = r.get("visibility")
            row += f" {vis['f1']:.3f} |" if vis is not None else " - |"
        lines.append(row)

    return {
        "presets": presets,
        "results": results,
        "breaking_point_3d_mm": bp_3d,
        "breaking_point_reproj_px": bp_reproj,
        "table": "\n".join(lines),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="lumen.registration_pack.stress",
        description="Generate stressed 2D-3D registration cases across DSA visual-stress presets.",
    )
    ap.add_argument("destination", type=Path, help="New output directory for stressed cases.")
    ap.add_argument(
        "--presets",
        nargs="+",
        choices=sorted(DSA_STRESS_PRESETS),
        default=list(PRESET_ORDER),
        help="DSA visual-stress presets to generate (default: clean mild moderate severe).",
    )
    ap.add_argument("--seed", type=int, default=0, help="Deterministic stressor seed.")
    args = ap.parse_args(argv)
    if args.seed < 0:
        ap.error("--seed must be non-negative")
    cases = generate_stress_pack(args.destination, presets=args.presets, seed=args.seed)
    print(f"wrote {len(cases)} stressed registration cases under {args.destination}")
    return 0


__all__ = [
    "DEFAULT_VISIBILITY_THRESHOLD",
    "STRESSED_BACKGROUND",
    "branch_bolus_weights",
    "generate_stress_pack",
    "generate_stressed_case",
    "pose_error_metrics",
    "render_stressed",
    "score_registration_case",
    "score_registration_stress_sweep",
]


if __name__ == "__main__":
    sys.exit(main())
