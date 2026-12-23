"""Fluoroscopy frames for an agent: what a C-arm shows of the wire on a contrast road-map.

The agent sees the vessels as they look after a contrast run (a road-map), the wire on top of
them, and a ring around the target, the way an interventionalist marks a road-map. Each
pixel's darkness is ``exp(-mu * length)`` over a soft-tissue background, where ``length`` is
the path the ray takes through contrast-filled lumen (each vessel a tube of the asset's own
radii), and the wire is a radiopaque line. Quantum noise is added from a fixed seed, so a
frame is reproducible.

Angles follow the viewer's C-arm convention (``lumen.viewer``): coordinates are the anatomy's
millimetres (LPS for imported scans), LAO is positive and RAO negative, cranial positive and
caudal negative, and patient right is on the left of an AP image. The projection is parallel:
the magnification differences a real cone beam has across one field are left out.

Only numpy and the standard library are used, so the agent interface needs no image package.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

import numpy as np

from lumen.sensors.dsa_stress import (
    DSAStressParams,
    apply_detector_stress,
    clutter_attenuation,
    edge_bolus_weights,
    effective_frame_index,
    resolve_stress,
    subtraction_halo_attenuation,
    venous_blush_attenuation,
)

BACKGROUND = 0.80          # soft tissue transmission
MU_CONTRAST = 0.10         # 1/mm, contrast-filled lumen
WIRE_LEVEL = 0.12          # transmission under the radiopaque wire
NOISE = 0.025


def view_direction(lao_deg: float, cra_deg: float) -> np.ndarray:
    """Unit vector from the patient to the image intensifier for C-arm angles."""
    a, c = np.radians(lao_deg), np.radians(cra_deg)
    return np.array([np.sin(a) * np.cos(c), -np.cos(a) * np.cos(c), np.sin(c)])


def _image_axes(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(up @ direction)) > 0.99:
        up = np.array([0.0, -1.0, 0.0])
    up = up - direction * float(up @ direction)
    up /= np.linalg.norm(up)
    right = np.cross(-direction, up)
    return right / np.linalg.norm(right), up


@dataclass(frozen=True)
class View:
    """A C-arm position and field: angles in degrees, the field's centre and width in mm.

    When ``sdd_mm`` is None (default), projection is parallel orthographic. When set to a
    finite source-to-detector distance (mm), uses pinhole perspective with the isocenter at
    ``0.6 * sdd_mm`` from the X-ray source so ``field_mm`` remains exact at ``center`` while
    off-center anatomy experiences true depth-dependent magnification and foreshortening.
    """
    lao: float
    cra: float
    center: tuple
    field_mm: float
    size: int = 384
    sdd_mm: float | None = None

    def magnification(self, points) -> np.ndarray:
        """Per-point pinhole magnification factor (1.0 everywhere in orthographic mode)."""
        p = np.asarray(points, float).reshape(-1, 3) - np.asarray(self.center, float)
        if self.sdd_mm is None:
            return np.ones(len(p), dtype=float)
        d = view_direction(self.lao, self.cra)
        sod = 0.6 * float(self.sdd_mm)
        depth = sod + (p @ d)
        valid = depth > 1e-3
        return np.where(valid, sod / np.where(valid, depth, 1.0), np.nan)

    def project(self, points) -> np.ndarray:
        """Pixel coordinates (column, row) of 3-D points; row 0 is the top of the image."""
        d = view_direction(self.lao, self.cra)
        right, up = _image_axes(d)
        p = np.asarray(points, float).reshape(-1, 3) - np.asarray(self.center, float)
        scale = self.magnification(points) * (self.size / self.field_mm)
        col = (p @ right) * scale + self.size / 2.0
        row = self.size / 2.0 - (p @ up) * scale
        return np.stack([col, row], axis=1)

    def describe(self) -> str:
        lr = f"LAO {self.lao:.0f}" if self.lao >= 0 else f"RAO {-self.lao:.0f}"
        cc = f"cranial {self.cra:.0f}" if self.cra >= 0 else f"caudal {-self.cra:.0f}"
        return f"{lr}, {cc}, {self.field_mm:.0f} mm field"


def _densify(points: np.ndarray, radii: np.ndarray, step: float):
    pts, rs = [points[:1]], [radii[:1]]
    for a, b, ra, rb in zip(points[:-1], points[1:], radii[:-1], radii[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        t = (np.arange(1, n + 1) / n)[:, None]
        pts.append(a + (b - a) * t)
        rs.append(ra + (rb - ra) * t[:, 0])
    return np.concatenate(pts), np.concatenate(rs)


def _chord_layer(
    view: View,
    points: np.ndarray,
    radii: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Path length (mm) through one tube: the deepest chord of its discs at each pixel."""
    size = view.size
    px_mm = view.field_mm / size
    step = max(px_mm, 0.25)
    if weights is None:
        pts, rs = _densify(points, radii, step=step)
        ws = None
    else:
        pts, rs, ws = _densify_with_weights(points, radii, weights, step=step)
        if not np.any(ws > 1e-6):
            return np.zeros((size, size), np.float32)
    uv = view.project(pts)
    mag = view.magnification(pts) if view.sdd_mm is not None else None
    out = np.zeros((size, size), np.float32)
    w_map = np.zeros((size, size), np.float32) if ws is not None else None
    for idx, ((c, r), rad) in enumerate(zip(uv, rs)):
        if not (np.isfinite(c) and np.isfinite(r)):
            continue
        m_val = 1.0 if mag is None else float(mag[idx])
        if not np.isfinite(m_val) or m_val <= 0.0:
            continue
        rad_eff = rad * m_val
        rp = rad_eff / px_mm
        c0, c1 = int(np.floor(c - rp)), int(np.ceil(c + rp)) + 1
        r0, r1 = int(np.floor(r - rp)), int(np.ceil(r + rp)) + 1
        if c1 <= 0 or r1 <= 0 or c0 >= size or r0 >= size:
            continue
        c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, size), min(r1, size)
        cc, rr = np.meshgrid(np.arange(c0, c1) + 0.0, np.arange(r0, r1) + 0.0)
        d2 = ((cc - c) ** 2 + (rr - r) ** 2) * (px_mm / m_val) ** 2
        chord = (2.0 * np.sqrt(np.clip(rad ** 2 - d2, 0.0, None))).astype(np.float32)
        patch = out[r0:r1, c0:c1]
        if w_map is None:
            np.maximum(patch, chord, out=patch)
        else:
            better = chord > patch
            patch[better] = chord[better]
            w_map[r0:r1, c0:c1][better] = float(ws[idx])
    if w_map is not None:
        out *= w_map
    return out


def _densify_with_weights(
    points: np.ndarray,
    radii: np.ndarray,
    weights: np.ndarray,
    step: float,
):
    pts, rs, ws = [points[:1]], [radii[:1]], [weights[:1]]
    for a, b, ra, rb, wa, wb in zip(
        points[:-1], points[1:], radii[:-1], radii[1:], weights[:-1], weights[1:]
    ):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        t = (np.arange(1, n + 1) / n)[:, None]
        t1 = t[:, 0]
        pts.append(a + (b - a) * t)
        rs.append(ra + (rb - ra) * t1)
        ws.append(wa + (wb - wa) * t1)
    return np.concatenate(pts), np.concatenate(rs), np.concatenate(ws)


def _effective_view(view: View, stress: DSAStressParams) -> View:
    if stress.perspective_sdd_mm is not None and view.sdd_mm is None:
        return View(
            view.lao,
            view.cra,
            view.center,
            view.field_mm,
            view.size,
            sdd_mm=stress.perspective_sdd_mm,
        )
    return view


def roadmap(
    asset,
    view: View,
    *,
    stress: str | DSAStressParams | dict | None = None,
    inlet_node: str | None = None,
    seed: int | None = None,
) -> np.ndarray:
    """The contrast road-map's transmission image (1 = clear) for every vessel of an asset."""
    st = resolve_stress(stress, seed=seed)
    eff_view = _effective_view(view, st)
    use_bolus = st.bolus_phase is not None or st.bolus_attenuation_scale != 1.0
    bolus_weights = (
        edge_bolus_weights(asset, st, inlet_node=inlet_node) if use_bolus else None
    )
    length = np.zeros((eff_view.size, eff_view.size), np.float32)
    for idx, e in enumerate(asset.edges):
        pts, field = asset.edge_arrays(e)
        pts = np.asarray(pts, float)
        # the lumen's mean radius around the circumference, along the centreline
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        s = arc * (field.s[-1] / arc[-1]) if arc[-1] > 0 else arc
        radii = np.interp(s, field.s, field.R.mean(axis=1))
        w = None if bolus_weights is None else bolus_weights[idx]
        length += _chord_layer(eff_view, pts, radii, weights=w)

    if not st.has_visual_stress:
        return BACKGROUND * np.exp(-MU_CONTRAST * length)

    att = MU_CONTRAST * length
    shape = (eff_view.size, eff_view.size)
    halo = subtraction_halo_attenuation(
        shape, st, lao_deg=eff_view.lao, cra_deg=eff_view.cra, seed=st.seed
    )
    if halo.any():
        # Preserve bipolar bright/dark subtraction lobes without flat-clipping to 1.0:
        # soft-bound negative halo attenuation inside available bright headroom.
        headroom = float(-np.log(BACKGROUND / 0.99))
        halo = np.where(halo < 0.0, headroom * np.tanh(halo / headroom), halo)
    att = att + halo
    att = att + venous_blush_attenuation(shape, st.venous_overlap, seed=st.seed)
    return np.clip(BACKGROUND * np.exp(-att), 0.01, 0.995).astype(np.float32)


def _stroke(
    img: np.ndarray,
    uv: np.ndarray,
    width_px: float | np.ndarray,
    level: float,
):
    """Stroke contiguous finite polyline segments with optional per-vertex widths.

    Segments with any non-finite endpoint or both endpoints far outside the detector
    bounds are skipped so behind-source gaps are never bridged and near-source extreme
    projections never cause unbounded raster loops.
    """
    size = img.shape[0]
    widths = np.broadcast_to(np.asarray(width_px, float), (len(uv),))
    max_width = 0.25 * size
    for idx, (a, b) in enumerate(zip(uv[:-1], uv[1:])):
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            continue
        w_seg = float(0.5 * (widths[idx] + widths[idx + 1]))
        if not np.isfinite(w_seg) or w_seg <= 0.0:
            continue
        w_seg = min(w_seg, max_width)
        half = w_seg / 2.0
        pad = half + 2.0
        # Liang-Barsky clip to padded image box [-pad, size + pad] so huge near-source
        # coordinates only step across the visible portion of the segment.
        lo, hi = -pad, size + pad
        t0, t1 = 0.0, 1.0
        dx, dy = float(b[0] - a[0]), float(b[1] - a[1])
        visible = True
        for p_val, q_val in (
            (-dx, float(a[0]) - lo),
            (dx, hi - float(a[0])),
            (-dy, float(a[1]) - lo),
            (dy, hi - float(a[1])),
        ):
            if abs(p_val) < 1e-12:
                if q_val < 0.0:
                    visible = False
                    break
            else:
                r_val = q_val / p_val
                if p_val < 0.0:
                    if r_val > t1:
                        visible = False
                        break
                    t0 = max(t0, r_val)
                else:
                    if r_val < t0:
                        visible = False
                        break
                    t1 = min(t1, r_val)
        if not visible:
            continue
        pa = a + (b - a) * t0
        pb = a + (b - a) * t1
        seg_px = float(np.linalg.norm(pb - pa))
        n = max(1, int(np.ceil(seg_px * 2.0)))
        for t in np.linspace(0.0, 1.0, n + 1):
            c, r = pa + (pb - pa) * t
            c0, c1 = int(np.floor(c - half - 1)), int(np.ceil(c + half + 1)) + 1
            r0, r1 = int(np.floor(r - half - 1)), int(np.ceil(r + half + 1)) + 1
            c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, size), min(r1, size)
            if c1 <= c0 or r1 <= r0:
                continue
            cc, rr = np.meshgrid(np.arange(c0, c1) + 0.0, np.arange(r0, r1) + 0.0)
            cover = np.clip(half + 0.5 - np.hypot(cc - c, rr - r), 0.0, 1.0)
            patch = img[r0:r1, c0:c1]
            np.minimum(patch, 1.0 - cover * (1.0 - level), out=patch)


def _ring(img: np.ndarray, center, radius_px: float, level: float, width_px: float = 1.6):
    size = img.shape[0]
    c, r = center
    if not (np.isfinite(c) and np.isfinite(r)):
        return
    cc, rr = np.meshgrid(np.arange(size) + 0.0, np.arange(size) + 0.0)
    cover = np.clip(width_px / 2.0 + 0.5 - np.abs(np.hypot(cc - c, rr - r) - radius_px), 0, 1)
    np.maximum(img, cover * level, out=img)


def frame(
    base: np.ndarray,
    view: View,
    wire_nodes,
    target=None,
    *,
    wire_radius_mm=0.2,
    catheter_nodes=None,
    catheter_radius_mm=None,
    seed: int | None = None,
    stress: str | DSAStressParams | dict | None = None,
    frame_index: int | None = None,
) -> np.ndarray:
    """One fluoroscopy frame as 8-bit grey: road-map, wire, target ring and noise.

    With default ``stress=None`` (or ``"clean"``), preserves exact baseline output.
    When ``stress`` is active, applies per-vertex pinhole wire magnification when
    perspective is enabled, overlays radiopaque clutter/coil occluders, passes the
    scene through ``lumen.sensors.realism.degrade``, and overlays the electronic
    road-map target ring last. When ``frame_index`` is supplied and
    ``stress.frame_stride > 1``, the pulse index is quantized via
    ``effective_frame_index`` so intermediate pulses share the same stochastic pulse seed.
    """
    st = resolve_stress(stress, seed=seed)
    eff_view = _effective_view(view, st)
    eff_seed = st.seed
    if frame_index is not None:
        eff_seed = eff_seed * 1_000_003 + effective_frame_index(frame_index, st)

    img = base.copy()
    if catheter_nodes is not None:
        if catheter_radius_mm is None:
            raise ValueError("a catheter requires its outer radius")
        # Display window for paired views only. Overlapping contrast-filled
        # vessels can project almost black on the neck and head scans. Reserve
        # the dark end for both devices before adding detector stress and noise.
        floor = .40
        below = img < BACKGROUND
        img[below] = floor + (BACKGROUND - floor) * np.sqrt(
            np.clip(img[below] / BACKGROUND, 0., 1.))
        # Display parameters: a lighter shaft around the wire and a dark distal band.
        cath = np.asarray(catheter_nodes, float).reshape(-1, 3)
        pixels = 2.0 * eff_view.size / eff_view.field_mm
        width = max(4., pixels * catheter_radius_mm, pixels * wire_radius_mm + 2.)
        mag = eff_view.magnification(cath) if eff_view.sdd_mm is not None else np.ones(len(cath))
        projected = eff_view.project(cath)
        _stroke(img, projected, width * mag, .26)
        _stroke(img, projected[-2:], (width + 2.) * mag[-2:], .05)
    pts = np.asarray(wire_nodes, float).reshape(-1, 3)
    uv = eff_view.project(pts)
    base_width = 2.0 * wire_radius_mm * eff_view.size / eff_view.field_mm
    if eff_view.sdd_mm is not None:
        mag = eff_view.magnification(pts)
        widths = max(1.6, base_width) * mag
    else:
        widths = max(1.6, base_width)
    if len(uv) >= 2:
        _stroke(img, uv, widths, WIRE_LEVEL)

    if not st.has_visual_stress:
        if target is not None:
            _ring(
                img,
                eff_view.project(target)[0],
                radius_px=max(7.0, 0.025 * eff_view.size),
                level=0.97,
            )
        rng = np.random.default_rng(eff_seed)
        img = img + rng.normal(0.0, NOISE, img.shape) * np.sqrt(np.clip(img, 0.05, 1.0))
        return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    target_uv = tuple(eff_view.project(target)[0]) if target is not None else None
    clutter = clutter_attenuation(
        img.shape,
        st,
        target_uv=target_uv,
        lao_deg=eff_view.lao,
        cra_deg=eff_view.cra,
        seed=st.seed,
    )
    if clutter.any():
        img = np.clip(img * np.exp(-clutter), 0.01, 1.0)

    img = apply_detector_stress(img, st, seed=eff_seed)
    if st.i0 is None:
        # Preserve mild quantum texture when only non-dose stressors (e.g. motion halo) are active
        rng = np.random.default_rng(eff_seed)
        img = img + rng.normal(0.0, NOISE, img.shape) * np.sqrt(np.clip(img, 0.05, 1.0))
    if target is not None and target_uv is not None:
        _ring(img, target_uv, radius_px=max(7.0, 0.025 * eff_view.size), level=0.97)
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def png(gray: np.ndarray) -> bytes:
    """Encode an 8-bit greyscale image as PNG with the standard library."""
    gray = np.ascontiguousarray(gray, np.uint8)
    h, w = gray.shape
    raw = b"".join(b"\x00" + gray[r].tobytes() for r in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
