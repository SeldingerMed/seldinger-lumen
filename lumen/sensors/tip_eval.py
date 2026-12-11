"""Guidewire tip-localization evaluation under DSA visual stressors.

Provides:
- ``decode_png_gray``: pure-stdlib 8-bit grayscale PNG decoder (filter types 0..4).
- ``detect_wire_tip_dark``: pure-NumPy baseline dark-guidewire tip detector.
- ``evaluate_tip_detector`` and ``tip_stress_sweep``: controlled synthetic stress
  evaluation with exact projected 3D tip ground truth, perspective magnification
  scaling, and pulsed-fluoroscopy frame holding.
- ``evaluate_external_pairs``: identical metric harness for caller-supplied external
  fluoroscopy frames (e.g., local CathAction subsets) without shipping patient data.

Pure NumPy and the Python standard library. All outputs are non-clinical simulation
diagnostics.
"""

from __future__ import annotations

import math
import struct
import zlib
from collections import deque
from typing import TYPE_CHECKING, Callable, Sequence

import numpy as np

from lumen.sensors.dsa_stress import (
    PRESET_ORDER,
    DSAStressParams,
    _to_unit_gray,
    effective_frame_index,
    resolve_stress,
)
from lumen.sensors.realism import _gaussian_blur

if TYPE_CHECKING:
    from lumen.agent import render

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png_gray(png_bytes: bytes) -> np.ndarray:
    """Decode an 8-bit non-interlaced grayscale PNG into a 2-D uint8 array."""
    if not isinstance(png_bytes, (bytes, bytearray)) or len(png_bytes) < 24:
        raise ValueError("Invalid PNG byte buffer")
    if png_bytes[:8] != _PNG_SIGNATURE:
        raise ValueError("Input does not start with a valid PNG signature")

    pos = 8
    n = len(png_bytes)
    ihdr = None
    idat_parts: list[bytes] = []
    seen_iend = False
    while pos + 12 <= n:
        (length,) = struct.unpack(">I", png_bytes[pos : pos + 4])
        tag = bytes(png_bytes[pos + 4 : pos + 8])
        end = pos + 8 + length
        if end + 4 > n:
            raise ValueError("Truncated PNG chunk")
        data = bytes(png_bytes[pos + 8 : end])
        if tag == b"IHDR":
            if length != 13:
                raise ValueError("Malformed PNG IHDR chunk")
            ihdr = struct.unpack(">IIBBBBB", data)
        elif tag == b"IDAT":
            idat_parts.append(data)
        elif tag == b"IEND":
            seen_iend = True
            break
        pos = end + 4

    if ihdr is None or not idat_parts or not seen_iend:
        raise ValueError("Incomplete PNG stream (missing IHDR, IDAT, or IEND)")
    w, h, bit_depth, color_type, compression, filter_method, interlace = ihdr
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid PNG dimensions: {w}x{h}")
    if bit_depth != 8 or color_type != 0 or compression != 0 or filter_method != 0 or interlace != 0:
        raise ValueError(
            "decode_png_gray supports only 8-bit non-interlaced grayscale PNGs "
            f"(got depth={bit_depth}, color={color_type}, interlace={interlace})"
        )

    raw = zlib.decompress(b"".join(idat_parts))
    stride = w + 1
    if len(raw) != h * stride:
        raise ValueError(f"Decompressed PNG length {len(raw)} != expected {h * stride}")

    out = np.empty((h, w), dtype=np.uint8)
    prev = bytearray(w)
    for row_idx in range(h):
        base = row_idx * stride
        flt = raw[base]
        scan = raw[base + 1 : base + stride]
        if flt == 0:
            cur = bytearray(scan)
        elif flt == 1:
            cur = bytearray(w)
            for x in range(w):
                left = cur[x - 1] if x > 0 else 0
                cur[x] = (scan[x] + left) & 0xFF
        elif flt == 2:
            cur = bytearray((scan[x] + prev[x]) & 0xFF for x in range(w))
        elif flt == 3:
            cur = bytearray(w)
            for x in range(w):
                left = cur[x - 1] if x > 0 else 0
                up = prev[x]
                cur[x] = (scan[x] + ((left + up) >> 1)) & 0xFF
        elif flt == 4:
            cur = bytearray(w)
            for x in range(w):
                left = cur[x - 1] if x > 0 else 0
                up = prev[x]
                up_left = prev[x - 1] if x > 0 else 0
                cur[x] = (scan[x] + _paeth(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG filter type {flt}")
        out[row_idx] = np.frombuffer(cur, dtype=np.uint8)
        prev = cur
    return out


def _best_component_pixels(
    mask: np.ndarray,
    weights: np.ndarray,
    *,
    min_pixels: int = 3,
    min_peak: float = 0.0,
) -> list[tuple[int, int]]:
    """Return the 8-connected component with highest integrated weight, or [] if none qualify."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(ys) < min_pixels:
        return []
    visited = np.zeros((h, w), dtype=bool)
    best_pixels: list[tuple[int, int]] = []
    best_score = -1.0

    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        q: deque[tuple[int, int]] = deque([(sy, sx)])
        visited[sy, sx] = True
        comp: list[tuple[int, int]] = []
        score = 0.0
        peak = 0.0
        while q:
            r, c = q.popleft()
            comp.append((r, c))
            val = float(weights[r, c])
            score += val
            if val > peak:
                peak = val
            for dr in (-1, 0, 1):
                nr = r + dr
                if nr < 0 or nr >= h:
                    continue
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nc = c + dc
                    if 0 <= nc < w and mask[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        q.append((nr, nc))
        if len(comp) >= min_pixels and peak >= min_peak and score > best_score:
            best_score = score
            best_pixels = comp
    return best_pixels


def detect_wire_tip_dark(
    gray: np.ndarray,
    *,
    base_roadmap: np.ndarray | None = None,
    reference_uv: tuple[float, float] | None = None,
    roi_center: tuple[float, float] | None = None,
    roi_radius_px: float | None = None,
    threshold_z: float = 2.5,
) -> tuple[float, float, bool]:
    """Baseline pure-NumPy dark-guidewire tip detector for 2-D fluoroscopy frames.

    Returns ``(col, row, present)`` in pixel coordinates (column, row). When
    ``base_roadmap`` is given, subtracts the live frame from the road-map; otherwise
    uses a local Gaussian surround to suppress slow vessel/bone background and isolate
    thin radiopaque wire pixels. Selects the highest-integrated dark connected component
    and returns the refined endpoint farthest from ``reference_uv`` (the proximal entry
    anchor, defaulting to bottom-center when omitted).
    """
    img = _to_unit_gray(gray)
    h, w = img.shape
    if base_roadmap is not None:
        base = _to_unit_gray(base_roadmap)
        if base.shape != img.shape:
            raise ValueError(f"base_roadmap shape {base.shape} != image shape {img.shape}")
        diff = base - img
    else:
        diff = _gaussian_blur(img, 2.5) - img

    # Ignore bright electronic overlays (target ring, collimator white masks)
    valid = img <= 0.92
    if roi_center is not None and roi_radius_px is not None:
        rc, rr = float(roi_center[0]), float(roi_center[1])
        rad = float(roi_radius_px)
        if math.isfinite(rc) and math.isfinite(rr) and math.isfinite(rad) and rad > 0.0:
            yy, xx = np.mgrid[0:h, 0:w]
            valid = valid & (((xx - rc) ** 2 + (yy - rr) ** 2) <= rad * rad)

    vals = diff[valid]
    if vals.size < 16:
        return (math.nan, math.nan, False)

    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    sigma = max(1.4826 * mad, 0.015)
    min_drop = 0.14 if base_roadmap is not None else 0.22
    thresh = max(min_drop, med + float(threshold_z) * sigma)

    cand = valid & (diff >= thresh)
    if base_roadmap is None:
        # Radiopaque wire is substantially darker than contrast-filled vessel lumen.
        bg_med = float(np.median(img[valid]))
        cand = cand & (img <= min(0.36, bg_med - 0.30))

    comp = _best_component_pixels(
        cand,
        np.clip(diff, 0.0, None),
        min_pixels=3,
        min_peak=0.31 if base_roadmap is None else 0.0,
    )
    if not comp:
        return (math.nan, math.nan, False)

    if reference_uv is not None and math.isfinite(float(reference_uv[0])) and math.isfinite(float(reference_uv[1])):
        ref_c, ref_r = float(reference_uv[0]), float(reference_uv[1])
    else:
        ref_c, ref_r = 0.5 * w, float(h - 1)

    pts = np.asarray(comp, dtype=float)  # (N, 2) as (row, col)
    d2 = (pts[:, 1] - ref_c) ** 2 + (pts[:, 0] - ref_r) ** 2
    far_idx = int(np.argmax(d2))
    tip_r0, tip_c0 = pts[far_idx, 0], pts[far_idx, 1]

    # Sub-pixel refinement over nearby pixels on the tip end of the component
    near = ((pts[:, 0] - tip_r0) ** 2 + (pts[:, 1] - tip_c0) ** 2) <= 2.5 * 2.5
    near_pts = pts[near]
    w_near = np.clip(diff[near_pts[:, 0].astype(int), near_pts[:, 1].astype(int)], 1e-4, None)
    tip_r = float(np.sum(near_pts[:, 0] * w_near) / np.sum(w_near))
    tip_c = float(np.sum(near_pts[:, 1] * w_near) / np.sum(w_near))
    return (tip_c, tip_r, True)


def _summarize_tip_errors(
    *,
    n_frames: int,
    n_positives: int,
    n_negatives: int,
    n_out_of_view: int,
    false_positives: int,
    errors_px: list[float],
    errors_mm: list[float] | None,
    gt_2mm: int | None,
    gt_5mm: int | None,
) -> dict:
    n_detected = len(errors_px)
    recall = round(n_detected / n_positives, 4) if n_positives > 0 else None
    fpr = round(false_positives / n_negatives, 4) if n_negatives > 0 else None

    mean_px = round(float(np.mean(errors_px)), 4) if errors_px else None
    median_px = round(float(np.median(errors_px)), 4) if errors_px else None
    p95_px = round(float(np.percentile(errors_px, 95.0)), 4) if errors_px else None

    if errors_mm is not None and errors_mm:
        mean_mm = round(float(np.mean(errors_mm)), 4)
        median_mm = round(float(np.median(errors_mm)), 4)
        p95_mm = round(float(np.percentile(errors_mm, 95.0)), 4)
    else:
        mean_mm = median_mm = p95_mm = None

    fail_2mm = (
        round(gt_2mm / n_positives, 4)
        if (gt_2mm is not None and n_positives > 0)
        else None
    )
    fail_5mm = (
        round(gt_5mm / n_positives, 4)
        if (gt_5mm is not None and n_positives > 0)
        else None
    )

    return {
        "n_frames": n_frames,
        "n_positives": n_positives,
        "n_negatives": n_negatives,
        "n_out_of_view": n_out_of_view,
        "n_detected": n_detected,
        "recall": recall,
        "false_positive_rate": fpr,
        "mean_error_px": mean_px,
        "median_error_px": median_px,
        "p95_error_px": p95_px,
        "mean_error_mm": mean_mm,
        "median_error_mm": median_mm,
        "p95_error_mm": p95_mm,
        "fail_rate_gt_2mm": fail_2mm,
        "fail_rate_gt_5mm": fail_5mm,
    }


def _valid_prediction(pred_c, pred_r, raw_present) -> tuple[float, float, bool]:
    if not raw_present:
        return math.nan, math.nan, False
    try:
        c, r = float(pred_c), float(pred_r)
    except (TypeError, ValueError):
        return math.nan, math.nan, False
    if not (math.isfinite(c) and math.isfinite(r)):
        return math.nan, math.nan, False
    return c, r, True


def evaluate_tip_detector(
    asset,
    view: render.View,
    wire_poses: Sequence[np.ndarray | None],
    detector_fn: Callable[[np.ndarray], tuple[float, float, bool]],
    *,
    stress: str | DSAStressParams | dict | None = "clean",
    target=None,
    wire_radius_mm: float = 0.2,
    inlet_node: str | None = None,
    seed: int | None = None,
) -> dict:
    """Evaluate a 2-D guidewire tip detector on synthetic fluoroscopy under DSA stress.

    Each entry in ``wire_poses`` is either an ``(N, 3)`` array of 3-D wire nodes in mm
    (``N >= 2``, tip at ``nodes[-1]``) or ``None`` / empty array for wire-absent frames
    used to measure false-positive rate. When ``stress.frame_stride > 1``, intermediate
    frames hold the previous pulsed exposure while scored against the true current tip
    pose, capturing pulsed-fluoroscopy motion lag.
    """
    poses = list(wire_poses)
    if not poses:
        raise ValueError("wire_poses must contain at least one frame")

    from lumen.agent import render

    st = resolve_stress(stress, seed=seed)
    eff_view = render._effective_view(view, st)
    base = render.roadmap(asset, view, stress=st, inlet_node=inlet_node, seed=st.seed)

    n_positives = 0
    n_negatives = 0
    n_out_of_view = 0
    false_positives = 0
    errors_px: list[float] = []
    errors_mm: list[float] = []
    gt_2mm = 0
    gt_5mm = 0

    last_pulse_idx: int | None = None
    last_img: np.ndarray | None = None
    last_rendered_has_wire = False

    for idx, raw_pose in enumerate(poses):
        if raw_pose is None:
            nodes = np.zeros((0, 3), dtype=float)
        else:
            nodes = np.asarray(raw_pose, dtype=float).reshape(-1, 3)

        pulse_idx = effective_frame_index(idx, st)
        if st.frame_stride > 1 and last_img is not None and pulse_idx == last_pulse_idx:
            img = last_img
            displayed_has_wire = last_rendered_has_wire
        else:
            img = render.frame(
                base,
                view,
                nodes,
                target=target,
                wire_radius_mm=wire_radius_mm,
                seed=st.seed,
                stress=st,
                frame_index=idx,
            )
            last_pulse_idx = pulse_idx
            last_img = img
            last_rendered_has_wire = len(nodes) >= 2
            displayed_has_wire = last_rendered_has_wire

        pred_c, pred_r, pred_ok = _valid_prediction(*detector_fn(img))

        if len(nodes) < 2:
            # Only evaluate empty-frame false positives when the displayed exposure was
            # rendered without a wire; do not penalize a detector for finding a wire still
            # visible on a held pulsed-fluoroscopy exposure.
            if not displayed_has_wire:
                n_negatives += 1
                if pred_ok:
                    false_positives += 1
            continue

        tip_3d = nodes[-1:]
        true_uv = eff_view.project(tip_3d)[0]
        mag_tip = float(eff_view.magnification(tip_3d)[0])
        in_bounds = (
            np.all(np.isfinite(true_uv))
            and math.isfinite(mag_tip)
            and mag_tip > 0.0
            and 0.0 <= float(true_uv[0]) < eff_view.size
            and 0.0 <= float(true_uv[1]) < eff_view.size
        )
        if not in_bounds:
            n_out_of_view += 1
            continue

        n_positives += 1
        if not pred_ok:
            gt_2mm += 1
            gt_5mm += 1
            continue

        px_mm_tip = (eff_view.field_mm / eff_view.size) / mag_tip
        err_px = math.hypot(float(pred_c) - float(true_uv[0]), float(pred_r) - float(true_uv[1]))
        err_mm = err_px * px_mm_tip
        errors_px.append(err_px)
        errors_mm.append(err_mm)
        if err_mm > 2.0:
            gt_2mm += 1
        if err_mm > 5.0:
            gt_5mm += 1

    summary = _summarize_tip_errors(
        n_frames=len(poses),
        n_positives=n_positives,
        n_negatives=n_negatives,
        n_out_of_view=n_out_of_view,
        false_positives=false_positives,
        errors_px=errors_px,
        errors_mm=errors_mm,
        gt_2mm=gt_2mm,
        gt_5mm=gt_5mm,
    )
    summary["preset"] = st.preset or "custom"
    summary["stress"] = st.to_dict()
    return summary


def tip_stress_sweep(
    asset,
    view: render.View,
    wire_poses: Sequence[np.ndarray | None],
    detector_fn: Callable[[np.ndarray], tuple[float, float, bool]],
    *,
    presets: Sequence[str] = PRESET_ORDER,
    target=None,
    wire_radius_mm: float = 0.2,
    inlet_node: str | None = None,
    seed: int | None = None,
    fail_threshold: float = 0.20,
) -> dict:
    """Run ``evaluate_tip_detector`` across DSA stress presets and report breaking points."""
    preset_list = list(presets)
    if not preset_list:
        raise ValueError("presets must be non-empty")
    if not (0.0 <= fail_threshold <= 1.0):
        raise ValueError(f"fail_threshold must be in [0, 1], got {fail_threshold}")

    results: dict[str, dict] = {}
    bp_2mm: str | None = None
    bp_5mm: str | None = None

    for name in preset_list:
        res = evaluate_tip_detector(
            asset,
            view,
            wire_poses,
            detector_fn,
            stress=name,
            target=target,
            wire_radius_mm=wire_radius_mm,
            inlet_node=inlet_node,
            seed=seed,
        )
        results[name] = res
        f2 = res["fail_rate_gt_2mm"]
        f5 = res["fail_rate_gt_5mm"]
        mean_mm = res["mean_error_mm"]
        if bp_2mm is None and res["n_positives"] > 0 and (
            mean_mm is None or mean_mm > 2.0 or (f2 is not None and f2 > fail_threshold)
        ):
            bp_2mm = name
        if bp_5mm is None and res["n_positives"] > 0 and (
            mean_mm is None or mean_mm > 5.0 or (f5 is not None and f5 > fail_threshold)
        ):
            bp_5mm = name

    return {
        "presets": preset_list,
        "results": results,
        "breaking_point_2mm": bp_2mm,
        "breaking_point_5mm": bp_5mm,
    }


def evaluate_external_pairs(
    pairs: Sequence[tuple[np.ndarray, tuple[float, float] | np.ndarray | None]],
    detector_fn: Callable[[np.ndarray], tuple[float, float, bool]],
    *,
    px_mm: float | None = None,
) -> dict:
    """Evaluate a tip detector on caller-supplied ``(image, ground_truth)`` pairs.

    ``ground_truth`` may be:
    - ``None`` (negative / wire-absent frame),
    - a ``(col, row)`` coordinate pair, or
    - a 2-D tip mask matching ``image.shape`` (centroid used if non-empty, else negative).
    """
    items = list(pairs)
    if not items:
        raise ValueError("pairs must contain at least one (image, ground_truth) item")
    if px_mm is not None:
        if isinstance(px_mm, bool) or not isinstance(px_mm, (int, float)) or not math.isfinite(px_mm) or px_mm <= 0.0:
            raise ValueError(f"px_mm must be a positive finite number, got {px_mm!r}")
        px_scale = float(px_mm)
    else:
        px_scale = None

    n_positives = 0
    n_negatives = 0
    false_positives = 0
    errors_px: list[float] = []
    errors_mm: list[float] | None = [] if px_scale is not None else None
    gt_2mm: int | None = 0 if px_scale is not None else None
    gt_5mm: int | None = 0 if px_scale is not None else None

    for img_raw, gt in items:
        img = np.asarray(img_raw)
        if img.ndim != 2:
            raise ValueError(f"Expected 2-D grayscale frame, got shape {img.shape}")

        gt_uv: tuple[float, float] | None = None
        if gt is None:
            gt_uv = None
        elif isinstance(gt, np.ndarray) and gt.ndim == 2:
            if gt.shape != img.shape:
                raise ValueError(f"Ground-truth mask shape {gt.shape} != image shape {img.shape}")
            ys, xs = np.nonzero(gt > 0)
            if ys.size > 0:
                gt_uv = (float(np.mean(xs)), float(np.mean(ys)))
        else:
            coords = np.asarray(gt, dtype=float).ravel()
            if coords.size != 2 or not np.all(np.isfinite(coords)):
                raise ValueError(f"Invalid ground-truth tip coordinate: {gt!r}")
            gt_uv = (float(coords[0]), float(coords[1]))

        pred_c, pred_r, pred_ok = _valid_prediction(*detector_fn(img))

        if gt_uv is None:
            n_negatives += 1
            if pred_ok:
                false_positives += 1
            continue

        n_positives += 1
        if not pred_ok:
            if gt_2mm is not None and gt_5mm is not None:
                gt_2mm += 1
                gt_5mm += 1
            continue

        err_px = math.hypot(float(pred_c) - gt_uv[0], float(pred_r) - gt_uv[1])
        errors_px.append(err_px)
        if px_scale is not None and errors_mm is not None and gt_2mm is not None and gt_5mm is not None:
            err_mm = err_px * px_scale
            errors_mm.append(err_mm)
            if err_mm > 2.0:
                gt_2mm += 1
            if err_mm > 5.0:
                gt_5mm += 1

    return _summarize_tip_errors(
        n_frames=len(items),
        n_positives=n_positives,
        n_negatives=n_negatives,
        n_out_of_view=0,
        false_positives=false_positives,
        errors_px=errors_px,
        errors_mm=errors_mm,
        gt_2mm=gt_2mm,
        gt_5mm=gt_5mm,
    )


__all__ = [
    "decode_png_gray",
    "detect_wire_tip_dark",
    "evaluate_external_pairs",
    "evaluate_tip_detector",
    "tip_stress_sweep",
]
