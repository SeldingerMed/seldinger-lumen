"""Physical DSA visual stressor model and real-angiography distribution calibration.

Extends Lumen's detector-physics seam (``lumen.sensors.realism``) to model the four
visual degradation mechanisms that break perception, 2D-3D registration, and
closed-loop wire navigation on real digital subtraction angiography (DSA):

1. Anatomical bone/skull background with rigid and non-rigid mask-vs-contrast motion
   warp, producing bipolar bright/dark subtraction halos.
2. Graph-propagated contrast bolus along the patient's ``VascularTree`` (proximal-to-
   distal arterial wash-in, peak fill, and late venous/parenchymal wash-out).
3. Radiopaque device/coil/clip clutter and optional pinhole perspective foreshortening.
4. Detector physics via ``lumen.sensors.realism.degrade`` (Poisson quantum dose,
   focal-spot/MTF blur, X-ray scatter, beam hardening, read noise) plus pulsed
   fluoroscopy frame thinning.

Pure NumPy and the Python standard library. Default ``DSAStressParams()`` is an exact
identity/no-op so clean rendering remains backwards compatible. All outputs are
non-clinical simulation diagnostics.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import asdict, dataclass, replace
from typing import Callable

import numpy as np

from lumen.sensors.realism import RealismParams, _gaussian_blur, degrade

STRESS_SCHEMA = "lumen-dsa-stress/1"


def _check_finite(name: str, value: float, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not lo <= fval <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {fval}")
    return fval


def _check_int(name: str, value: int, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}], got {value!r}")
    return value


@dataclass(frozen=True)
class DSAStressParams:
    """Parameterized DSA visual stressors; all defaults produce clean identity."""

    # 1. Bone background + mask-vs-contrast motion -> bipolar subtraction halos
    bone_contrast: float = 0.0
    motion_shift_px: float = 0.0
    motion_rot_deg: float = 0.0
    motion_warp_px: float = 0.0

    # 2. Graph-propagated contrast bolus + late venous parenchymal blush
    bolus_phase: float | None = None
    bolus_width: float = 0.35
    bolus_attenuation_scale: float = 1.0
    venous_overlap: float = 0.0

    # 3. Radiopaque device/coil/clip clutter + optional pinhole perspective
    clutter_count: int = 0
    clutter_opacity: float = 0.0
    coil_mass_radius_px: float = 0.0
    perspective_sdd_mm: float | None = None

    # 4. Detector physics (delegated to lumen.sensors.realism.RealismParams)
    i0: float | None = None
    psf_sigma: float = 0.0
    scatter_frac: float = 0.0
    scatter_sigma: float = 8.0
    beam_hardening: float = 0.0
    read_noise: float = 0.0

    # 5. Pulsed fluoroscopy temporal frame thinning
    frame_stride: int = 1

    # Reproducibility seed + optional preset name tag
    seed: int = 0
    preset: str | None = None

    def __post_init__(self):
        object.__setattr__(
            self, "bone_contrast", _check_finite("bone_contrast", self.bone_contrast, 0.0, 1.0)
        )
        object.__setattr__(
            self,
            "motion_shift_px",
            _check_finite("motion_shift_px", self.motion_shift_px, 0.0, 12.0),
        )
        object.__setattr__(
            self, "motion_rot_deg", _check_finite("motion_rot_deg", self.motion_rot_deg, 0.0, 6.0)
        )
        object.__setattr__(
            self, "motion_warp_px", _check_finite("motion_warp_px", self.motion_warp_px, 0.0, 6.0)
        )
        if self.bolus_phase is not None:
            object.__setattr__(
                self, "bolus_phase", _check_finite("bolus_phase", self.bolus_phase, 0.0, 1.0)
            )
        object.__setattr__(
            self, "bolus_width", _check_finite("bolus_width", self.bolus_width, 0.05, 2.0)
        )
        object.__setattr__(
            self,
            "bolus_attenuation_scale",
            _check_finite("bolus_attenuation_scale", self.bolus_attenuation_scale, 0.05, 2.0),
        )
        object.__setattr__(
            self,
            "venous_overlap",
            _check_finite("venous_overlap", self.venous_overlap, 0.0, 0.6),
        )
        object.__setattr__(
            self, "clutter_count", _check_int("clutter_count", self.clutter_count, 0, 12)
        )
        object.__setattr__(
            self,
            "clutter_opacity",
            _check_finite("clutter_opacity", self.clutter_opacity, 0.0, 1.0),
        )
        object.__setattr__(
            self,
            "coil_mass_radius_px",
            _check_finite("coil_mass_radius_px", self.coil_mass_radius_px, 0.0, 40.0),
        )
        if self.perspective_sdd_mm is not None:
            object.__setattr__(
                self,
                "perspective_sdd_mm",
                _check_finite("perspective_sdd_mm", self.perspective_sdd_mm, 200.0, 2500.0),
            )
        if self.i0 is not None:
            object.__setattr__(self, "i0", _check_finite("i0", self.i0, 10.0, 1e7))
        object.__setattr__(
            self, "psf_sigma", _check_finite("psf_sigma", self.psf_sigma, 0.0, 5.0)
        )
        object.__setattr__(
            self, "scatter_frac", _check_finite("scatter_frac", self.scatter_frac, 0.0, 1.5)
        )
        object.__setattr__(
            self, "scatter_sigma", _check_finite("scatter_sigma", self.scatter_sigma, 1.0, 64.0)
        )
        object.__setattr__(
            self, "beam_hardening", _check_finite("beam_hardening", self.beam_hardening, 0.0, 1.0)
        )
        object.__setattr__(
            self, "read_noise", _check_finite("read_noise", self.read_noise, 0.0, 500.0)
        )
        if self.read_noise > 0.0 and self.i0 is None:
            raise ValueError("read_noise requires a finite photon budget i0")
        object.__setattr__(
            self, "frame_stride", _check_int("frame_stride", self.frame_stride, 1, 16)
        )
        object.__setattr__(self, "seed", _check_int("seed", self.seed, 0, 2**63 - 1))
        if self.preset is not None and (not isinstance(self.preset, str) or not self.preset):
            raise ValueError("preset must be a non-empty string or None")

    @property
    def has_visual_stress(self) -> bool:
        """True when any spatial, bolus, clutter, perspective, or detector stressor is active."""
        halo_active = self.bone_contrast > 0.0 and (
            self.motion_shift_px > 0.0
            or self.motion_rot_deg > 0.0
            or self.motion_warp_px > 0.0
        )
        clutter_active = (
            self.clutter_count > 0 and self.clutter_opacity > 0.0
        ) or self.coil_mass_radius_px > 0.0
        bolus_active = self.bolus_phase is not None or self.bolus_attenuation_scale != 1.0
        detector_active = (
            self.i0 is not None
            or self.psf_sigma > 0.0
            or self.scatter_frac > 0.0
            or self.beam_hardening > 0.0
            or self.read_noise > 0.0
        )
        return (
            halo_active
            or clutter_active
            or bolus_active
            or self.venous_overlap > 0.0
            or self.perspective_sdd_mm is not None
            or detector_active
        )

    @property
    def is_identity(self) -> bool:
        """True when every visual and temporal stressor is disabled (exact clean road-map mode)."""
        return (not self.has_visual_stress) and self.frame_stride == 1

    def to_realism_params(self, *, seed: int | None = None) -> RealismParams:
        """Build the matching ``lumen.sensors.realism.RealismParams`` instance."""
        return RealismParams(
            i0=self.i0,
            psf_sigma=self.psf_sigma,
            scatter_frac=self.scatter_frac,
            scatter_sigma=self.scatter_sigma,
            beam_hardening=self.beam_hardening,
            read_noise=self.read_noise,
            seed=self.seed if seed is None else int(seed),
        )

    def to_dict(self) -> dict:
        data = asdict(self)
        data["schema"] = STRESS_SCHEMA
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "DSAStressParams":
        if not isinstance(data, dict):
            raise ValueError("DSAStressParams dict must be a mapping")
        schema = data.get("schema")
        if schema is not None and schema != STRESS_SCHEMA:
            raise ValueError(f"Unsupported DSA stress schema {schema!r}")
        allowed = set(cls.__dataclass_fields__)
        extra = set(data) - allowed - {"schema"}
        if extra:
            raise ValueError(f"Unknown DSAStressParams fields: {sorted(extra)}")
        kwargs = {k: v for k, v in data.items() if k in allowed}
        return cls(**kwargs)


DSA_STRESS_PRESETS: dict[str, DSAStressParams] = {
    "clean": DSAStressParams(preset="clean"),
    "mild": DSAStressParams(
        preset="mild",
        bone_contrast=0.18,
        motion_shift_px=0.8,
        motion_rot_deg=0.15,
        bolus_attenuation_scale=0.88,
        i0=1200.0,
        psf_sigma=0.45,
        scatter_frac=0.10,
        beam_hardening=0.05,
    ),
    "moderate": DSAStressParams(
        preset="moderate",
        bone_contrast=0.36,
        motion_shift_px=1.8,
        motion_rot_deg=0.45,
        motion_warp_px=0.8,
        bolus_phase=0.68,
        bolus_width=0.42,
        bolus_attenuation_scale=0.72,
        venous_overlap=0.12,
        clutter_count=3,
        clutter_opacity=0.45,
        coil_mass_radius_px=8.0,
        i0=450.0,
        psf_sigma=0.80,
        scatter_frac=0.22,
        beam_hardening=0.10,
    ),
    "severe": DSAStressParams(
        preset="severe",
        bone_contrast=0.55,
        motion_shift_px=3.5,
        motion_rot_deg=1.0,
        motion_warp_px=1.6,
        bolus_phase=0.82,
        bolus_width=0.34,
        bolus_attenuation_scale=0.52,
        venous_overlap=0.24,
        clutter_count=6,
        clutter_opacity=0.70,
        coil_mass_radius_px=14.0,
        perspective_sdd_mm=1000.0,
        i0=160.0,
        psf_sigma=1.25,
        scatter_frac=0.35,
        beam_hardening=0.18,
        frame_stride=2,
    ),
    # Isolated single-axis stressor presets for controlled ablations
    "motion_halo": DSAStressParams(
        preset="motion_halo",
        bone_contrast=0.50,
        motion_shift_px=3.0,
        motion_rot_deg=0.8,
        motion_warp_px=1.4,
    ),
    "bolus_washout": DSAStressParams(
        preset="bolus_washout",
        bolus_phase=0.84,
        bolus_width=0.32,
        bolus_attenuation_scale=0.55,
        venous_overlap=0.22,
    ),
    "low_dose": DSAStressParams(
        preset="low_dose",
        i0=140.0,
        psf_sigma=1.1,
        scatter_frac=0.30,
        beam_hardening=0.15,
    ),
    "device_clutter": DSAStressParams(
        preset="device_clutter",
        clutter_count=6,
        clutter_opacity=0.75,
        coil_mass_radius_px=13.0,
    ),
}

PRESET_ORDER = ("clean", "mild", "moderate", "severe")


def resolve_stress(
    stress: str | DSAStressParams | dict | None,
    *,
    seed: int | None = None,
) -> DSAStressParams:
    """Resolve a preset name, dict, or ``DSAStressParams`` to a validated instance."""
    if stress is None:
        base = DSA_STRESS_PRESETS["clean"]
    elif isinstance(stress, DSAStressParams):
        base = stress
    elif isinstance(stress, str):
        if stress not in DSA_STRESS_PRESETS:
            raise ValueError(
                f"Unknown DSA stress preset {stress!r}; valid presets: {sorted(DSA_STRESS_PRESETS)}"
            )
        base = DSA_STRESS_PRESETS[stress]
    elif isinstance(stress, dict):
        base = DSAStressParams.from_dict(stress)
    else:
        raise TypeError(f"Unsupported stress specification: {type(stress).__name__}")
    if seed is not None:
        validated_seed = _check_int("seed", seed, 0, 2**63 - 1)
        if validated_seed != base.seed:
            return replace(base, seed=validated_seed)
    return base


def effective_frame_index(frame_index: int, stress: DSAStressParams) -> int:
    """Quantize a frame counter under pulsed-fluoroscopy ``frame_stride``."""
    idx = _check_int("frame_index", frame_index, 0, 2**31 - 1)
    if stress.frame_stride <= 1:
        return idx
    return (idx // stress.frame_stride) * stress.frame_stride


# -- 1. Anatomical bone background + mask-vs-contrast subtraction halo -----------------------


def _bilinear_sample(img: np.ndarray, yy: np.ndarray, xx: np.ndarray) -> np.ndarray:
    h, w = img.shape
    yc = np.clip(yy, 0.0, h - 1.0)
    xc = np.clip(xx, 0.0, w - 1.0)
    y0 = np.floor(yc).astype(np.intp)
    x0 = np.floor(xc).astype(np.intp)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = yc - y0
    wx = xc - x0
    return (
        (1.0 - wy) * (1.0 - wx) * img[y0, x0]
        + (1.0 - wy) * wx * img[y0, x1]
        + wy * (1.0 - wx) * img[y1, x0]
        + wy * wx * img[y1, x1]
    )


def synthetic_bone_field(
    shape: tuple[int, int],
    bone_contrast: float,
    *,
    lao_deg: float = 0.0,
    cra_deg: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Deterministic cranial/osseous attenuation map with sharp cortical ridges.

    C-arm angles shift ridge positions coherently so mask-vs-contrast motion produces
    realistic bipolar subtraction halos at high-gradient bone boundaries.
    """
    h, w = shape
    if bone_contrast <= 0.0:
        return np.zeros((h, w), dtype=np.float32)

    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, h, dtype=np.float32),
        np.linspace(-1.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    a_rad = math.radians(lao_deg)
    c_rad = math.radians(cra_deg)

    # Outer calvarial vault + petrous / orbital cortical rims
    field = 0.35 * np.exp(-((xx - 0.12 * math.sin(a_rad)) ** 2 / 0.85 + (yy + 0.1 * math.sin(c_rad)) ** 2 / 0.9))
    r_vault = np.hypot((xx - 0.08 * math.sin(a_rad)) / 0.88, (yy - 0.05 * math.sin(c_rad)) / 0.92)
    # Sharp inner/outer cortical table edges generate distinct dark/bright halos on motion
    field = field + 0.55 * (1.0 / (1.0 + np.exp(-24.0 * (r_vault - 0.78))))
    field = field - 0.30 * (1.0 / (1.0 + np.exp(-20.0 * (r_vault - 0.94))))

    # Seeded petrous ridges and trabecular bands tilted by C-arm view
    rng = np.random.default_rng(int(seed) + 104729)
    for _ in range(5):
        cx = float(rng.uniform(-0.65, 0.65)) + 0.15 * math.sin(a_rad)
        cy = float(rng.uniform(-0.65, 0.65)) + 0.15 * math.sin(c_rad)
        ang = float(rng.uniform(0.0, math.pi)) + 0.25 * a_rad
        half_len = float(rng.uniform(0.28, 0.72))
        half_w = float(rng.uniform(0.03, 0.08))
        dx = xx - cx
        dy = yy - cy
        u = dx * math.cos(ang) + dy * math.sin(ang)
        v = -dx * math.sin(ang) + dy * math.cos(ang)
        along = np.clip(1.0 - (u / half_len) ** 2, 0.0, 1.0)
        ridge = np.exp(-0.5 * (v / half_w) ** 2) * np.sqrt(along)
        field = field + float(rng.uniform(0.25, 0.55)) * ridge

    field = np.clip(field, 0.0, None)
    peak = float(np.max(field))
    if peak > 1e-6:
        field = field / peak
    return (float(bone_contrast) * field).astype(np.float32)


def subtraction_halo_attenuation(
    shape: tuple[int, int],
    params: DSAStressParams,
    *,
    lao_deg: float = 0.0,
    cra_deg: float = 0.0,
    seed: int | None = None,
) -> np.ndarray:
    """Bipolar log-subtraction residual ``B_warped - B`` from mask-vs-contrast motion."""
    if params.bone_contrast <= 0.0 or (
        params.motion_shift_px == 0.0
        and params.motion_rot_deg == 0.0
        and params.motion_warp_px == 0.0
    ):
        return np.zeros(shape, dtype=np.float32)

    s = params.seed if seed is None else int(seed)
    bone = synthetic_bone_field(
        shape, params.bone_contrast, lao_deg=lao_deg, cra_deg=cra_deg, seed=s
    )
    h, w = shape
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    cy, cx = (h - 1) * 0.5, (w - 1) * 0.5

    rng = np.random.default_rng(s + 31337)
    shift_angle = float(rng.uniform(0.0, 2.0 * math.pi))
    dx_rigid = params.motion_shift_px * math.cos(shift_angle)
    dy_rigid = params.motion_shift_px * math.sin(shift_angle)

    rot_sign = 1.0 if float(rng.random()) >= 0.5 else -1.0
    theta = math.radians(rot_sign * params.motion_rot_deg)
    ct, st = math.cos(theta), math.sin(theta)
    rx = (xx - cx) * ct - (yy - cy) * st + cx + dx_rigid
    ry = (xx - cx) * st + (yy - cy) * ct + cy + dy_rigid

    if params.motion_warp_px > 0.0:
        ph1, ph2 = float(rng.uniform(0, 2 * math.pi)), float(rng.uniform(0, 2 * math.pi))
        rx = rx + params.motion_warp_px * np.sin(2.0 * math.pi * yy / max(h, 1) + ph1)
        ry = ry + params.motion_warp_px * np.cos(2.0 * math.pi * xx / max(w, 1) + ph2)

    warped = _bilinear_sample(bone, ry, rx)
    return (warped - bone).astype(np.float32)


def venous_blush_attenuation(
    shape: tuple[int, int],
    venous_overlap: float,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Late-phase diffuse capillary/venous parenchymal blush in attenuation space."""
    if venous_overlap <= 0.0:
        return np.zeros(shape, dtype=np.float32)
    h, w = shape
    rng = np.random.default_rng(int(seed) + 7717)
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, h, dtype=np.float32),
        np.linspace(-1.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    blush = np.zeros((h, w), dtype=np.float32)
    for _ in range(4):
        cx = float(rng.uniform(-0.45, 0.45))
        cy = float(rng.uniform(-0.45, 0.45))
        sx = float(rng.uniform(0.28, 0.58))
        sy = float(rng.uniform(0.28, 0.58))
        blush = blush + np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
    peak = float(np.max(blush))
    if peak > 1e-6:
        blush = blush / peak
    return (float(venous_overlap) * 0.45 * blush).astype(np.float32)


# -- 2. Graph-propagated contrast bolus along VascularTree -----------------------------------


def _bolus_wave(u: np.ndarray, phase: float, width: float) -> np.ndarray:
    """Asymmetric contrast wave along normalized vessel depth ``u`` in [0, 1].

    Steep leading edge (unfilled distal arteries ahead of the bolus front) and slower
    proximal washout tail behind the peak.
    """
    lead_sigma = max(0.03, 0.55 * width)
    trail_sigma = max(0.05, 1.15 * width)
    delta = u - phase
    sigma = np.where(delta >= 0.0, lead_sigma, trail_sigma)
    return np.exp(-0.5 * (delta / sigma) ** 2).astype(np.float32)


def edge_bolus_weights(
    asset,
    params: DSAStressParams,
    *,
    inlet_node: str | None = None,
) -> list[np.ndarray]:
    """Per-edge centerline contrast opacity weights for ``asset.edges``.

    When ``params.bolus_phase`` is ``None``, returns uniform ``bolus_attenuation_scale``
    arrays. Otherwise computes shortest-path geodesic distances from the inlet node
    across the vascular graph so contrast fills proximal-to-distal and washes out.
    """
    edges = list(asset.edges)
    if not edges:
        return []

    edge_pts: list[np.ndarray] = []
    edge_arcs: list[np.ndarray] = []
    for e in edges:
        pts, _ = asset.edge_arrays(e)
        p = np.asarray(pts, float)
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        edge_pts.append(p)
        edge_arcs.append(arc)

    scale = float(params.bolus_attenuation_scale)
    if params.bolus_phase is None:
        return [np.full(len(p), scale, dtype=np.float32) for p in edge_pts]

    # Build graph geodesic distances if the asset carries node topology
    has_graph = all(hasattr(e, "node_a") and hasattr(e, "node_b") for e in edges)
    if not has_graph:
        max_len = max((float(a[-1]) for a in edge_arcs), default=1.0)
        max_len = max(max_len, 1e-6)
        return [
            scale * _bolus_wave(arc / max_len, params.bolus_phase, params.bolus_width)
            for arc in edge_arcs
        ]

    adj: dict[str, list[tuple[str, float]]] = {}
    for e, arc in zip(edges, edge_arcs):
        length = max(float(arc[-1]), 1e-6)
        adj.setdefault(e.node_a, []).append((e.node_b, length))
        adj.setdefault(e.node_b, []).append((e.node_a, length))

    if inlet_node is not None:
        if inlet_node not in adj:
            raise ValueError(f"Unknown inlet_node {inlet_node!r} not present in vascular graph")
        start = inlet_node
    else:
        spawn = getattr(asset, "device_spawn", None)
        start = getattr(spawn, "node_id", None)
        if start is None or start not in adj:
            # Caudal-most node fallback (lowest z coordinate in LPS/RAS)
            nodes = getattr(asset, "nodes", None)
            if nodes:
                candidates = [n for n in nodes if n.id in adj]
                if candidates:
                    start = min(candidates, key=lambda n: float(n.position_mm[2])).id
        if start is None or start not in adj:
            start = edges[0].node_a

    dist: dict[str, float] = {start: 0.0}
    heap: list[tuple[float, str]] = [(0.0, start)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, float("inf")):
            continue
        for v, w in adj.get(u, ()):
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(heap, (nd, v))

    # Exact shortest-path interior geodesic distance along each reachable edge:
    # min(da + s, db + (L - s)) is exact on both trees and cycles (communicating arteries)
    # and invariant to subdividing any edge into shorter sub-edges.
    edge_depths: list[np.ndarray | None] = []
    max_dist = 0.0
    for e, arc in zip(edges, edge_arcs):
        length = float(arc[-1])
        da = dist.get(e.node_a)
        db = dist.get(e.node_b)
        if da is None and db is None:
            # Disconnected vessel component receives no contrast from this injection inlet.
            edge_depths.append(None)
            continue
        if da is not None and db is not None:
            depth = np.minimum(da + arc, db + np.maximum(length - arc, 0.0))
        elif da is not None:
            depth = da + arc
        else:
            depth = db + np.maximum(length - arc, 0.0)
        edge_depths.append(depth)
        max_dist = max(max_dist, float(np.max(depth)))

    max_dist = max(max_dist, 1e-6)
    weights: list[np.ndarray] = []
    for arc, depth in zip(edge_arcs, edge_depths):
        if depth is None:
            weights.append(np.zeros(len(arc), dtype=np.float32))
            continue
        u = np.clip(depth / max_dist, 0.0, 1.0)
        weights.append(scale * _bolus_wave(u, params.bolus_phase, params.bolus_width))
    return weights


# -- 3. Radiopaque clutter & coil-mass occluders ---------------------------------------------


def _paint_segment_attenuation(
    att: np.ndarray,
    uv: np.ndarray,
    width_px: float,
    peak_att: float,
) -> None:
    """Paint one clutter polyline with sampling-invariant max-footprint attenuation."""
    h, w = att.shape
    half = max(0.5, width_px * 0.5)
    seg_att = np.zeros((h, w), dtype=np.float32)
    for a, b in zip(uv[:-1], uv[1:]):
        seg_len = float(np.linalg.norm(b - a))
        if not math.isfinite(seg_len) or seg_len > 4.0 * max(h, w):
            continue
        n = max(1, int(math.ceil(seg_len * 1.5)))
        for t in np.linspace(0.0, 1.0, n + 1):
            c, r = a + (b - a) * t
            c0 = max(int(math.floor(c - half - 1)), 0)
            c1 = min(int(math.ceil(c + half + 1)) + 1, w)
            r0 = max(int(math.floor(r - half - 1)), 0)
            r1 = min(int(math.ceil(r + half + 1)) + 1, h)
            if c1 <= c0 or r1 <= r0:
                continue
            cc, rr = np.meshgrid(
                np.arange(c0, c1, dtype=np.float32),
                np.arange(r0, r1, dtype=np.float32),
            )
            cover = np.clip(half + 0.5 - np.hypot(cc - c, rr - r), 0.0, 1.0)
            np.maximum(seg_att[r0:r1, c0:c1], (cover * peak_att).astype(np.float32), out=seg_att[r0:r1, c0:c1])
    att += seg_att


def clutter_attenuation(
    shape: tuple[int, int],
    params: DSAStressParams,
    *,
    target_uv: tuple[float, float] | None = None,
    lao_deg: float = 0.0,
    cra_deg: float = 0.0,
    seed: int | None = None,
) -> np.ndarray:
    """Radiopaque non-target clutter (clips, companion catheters, dense coil mass)."""
    att = np.zeros(shape, dtype=np.float32)
    h, w = shape
    s = params.seed if seed is None else int(seed)
    angle_key = int(round(lao_deg * 10)) * 10007 + int(round(cra_deg * 10))
    rng = np.random.default_rng((s * 65537 + angle_key) % (2**31 - 1))

    if params.clutter_count > 0 and params.clutter_opacity > 0.0:
        for idx in range(params.clutter_count):
            # Alternate between curved companion wires/catheters and short surgical clips
            if idx % 2 == 0:
                x0 = float(rng.uniform(0.05 * w, 0.95 * w))
                y0 = float(rng.uniform(0.05 * h, 0.95 * h))
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                span = float(rng.uniform(0.22, 0.55) * min(h, w))
                bend = float(rng.uniform(-0.22, 0.22) * span)
                ts = np.linspace(0.0, 1.0, 18)
                nx, ny = -math.sin(ang), math.cos(ang)
                xs = x0 + ts * span * math.cos(ang) + np.sin(math.pi * ts) * bend * nx
                ys = y0 + ts * span * math.sin(ang) + np.sin(math.pi * ts) * bend * ny
                uv = np.stack([xs, ys], axis=1)
                width_px = float(rng.uniform(1.2, 2.4))
                peak_att = 1.6 * params.clutter_opacity * float(rng.uniform(0.7, 1.0))
                _paint_segment_attenuation(att, uv, width_px, peak_att)
            else:
                cx = float(rng.uniform(0.15 * w, 0.85 * w))
                cy = float(rng.uniform(0.15 * h, 0.85 * h))
                ang = float(rng.uniform(0.0, math.pi))
                clip_len = float(rng.uniform(6.0, 14.0))
                uv = np.array(
                    [
                        [cx - 0.5 * clip_len * math.cos(ang), cy - 0.5 * clip_len * math.sin(ang)],
                        [cx + 0.5 * clip_len * math.cos(ang), cy + 0.5 * clip_len * math.sin(ang)],
                    ],
                    dtype=np.float32,
                )
                _paint_segment_attenuation(att, uv, 2.6, 2.2 * params.clutter_opacity)

    if params.coil_mass_radius_px > 0.0:
        draw_coil = True
        if target_uv is None:
            tc, tr = w * 0.5, h * 0.5
        elif np.all(np.isfinite(target_uv)) and -params.coil_mass_radius_px <= float(target_uv[0]) <= w + params.coil_mass_radius_px and -params.coil_mass_radius_px <= float(target_uv[1]) <= h + params.coil_mass_radius_px:
            tc, tr = float(target_uv[0]), float(target_uv[1])
        else:
            # Explicit target is behind the source or far off-detector; skip target coil pack.
            draw_coil = False
            tc, tr = 0.0, 0.0
        if draw_coil:
            rad = float(params.coil_mass_radius_px)
            bound = 1.25 * rad + 2.0
            off_ang = float(rng.uniform(0.0, 2.0 * math.pi))
            mc = tc + 0.35 * rad * math.cos(off_ang)
            mr = tr + 0.35 * rad * math.sin(off_ang)
            c0, c1 = max(int(math.floor(mc - bound)), 0), min(int(math.ceil(mc + bound)) + 1, w)
            r0, r1 = max(int(math.floor(mr - bound)), 0), min(int(math.ceil(mr + bound)) + 1, h)
            if c1 > c0 and r1 > r0:
                cc, rr = np.meshgrid(
                    np.arange(c0, c1, dtype=np.float32),
                    np.arange(r0, r1, dtype=np.float32),
                )
                dist_px = np.hypot(cc - mc, rr - mr)
                # Dense core + irregular coiled filament texture
                ang_px = np.arctan2(rr - mr, cc - mc)
                wobble = (
                    1.0
                    + 0.14 * np.sin(3.0 * ang_px + off_ang)
                    + 0.08 * np.cos(5.0 * ang_px)
                )
                core = np.clip(1.0 - (dist_px / (rad * wobble)) ** 2, 0.0, 1.0)
                att[r0:r1, c0:c1] += (2.4 * np.sqrt(core)).astype(np.float32)

    return att


def apply_detector_stress(
    transmission: np.ndarray,
    params: DSAStressParams,
    *,
    seed: int | None = None,
) -> np.ndarray:
    """Apply detector physics (``lumen.sensors.realism.degrade``) in attenuation space.

    When scatter is enabled, divides output transmission by ``1 + scatter_frac`` to
    model automatic brightness control (ABC) on the image intensifier, washing out
    vessel contrast without clipping background and bright subtraction halos to 1.0.
    """
    real_params = params.to_realism_params(seed=seed)
    att = -np.log(np.clip(np.asarray(transmission, float), 1e-5, 1.0))
    att_deg = degrade(att, real_params)
    out = np.exp(-att_deg)
    if real_params.scatter_frac > 0.0:
        out = out / (1.0 + real_params.scatter_frac)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# -- 4. Distributional statistics & real-DSA calibration -------------------------------------


# Illustrative scalar summary-stat target regimes for offline calibration checks
# (example neuro-DSA and endovascular fluoroscopy operating points; not raw patient data
# or empirically fit dataset exports). Callers calibrating to a specific DIAS/CathAction
# cohort should compute target_stats directly via ``measure_dsa_stats`` on their local data.
REFERENCE_DISTRIBUTIONS: dict[str, dict[str, float]] = {
    "dias_dsa_reference": {
        "vessel_cnr": 5.5,
        "bg_noise_std": 0.032,
        "halo_residual_energy": 0.095,
        "dynamic_range_p05_p95": 0.42,
    },
    "cathaction_fluoro_reference": {
        "vessel_cnr": 3.4,
        "bg_noise_std": 0.048,
        "halo_residual_energy": 0.140,
        "dynamic_range_p05_p95": 0.50,
    },
}


def _to_unit_gray(gray: np.ndarray) -> np.ndarray:
    raw = np.asarray(gray)
    arr = raw.astype(float, copy=False)
    if arr.ndim != 2 or min(arr.shape) < 8:
        raise ValueError(f"Expected 2-D image at least 8x8, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Image contains non-finite values")
    if raw.dtype == np.uint8:
        arr = arr / 255.0
    elif raw.dtype == np.uint16:
        arr = arr / 65535.0
    elif np.issubdtype(raw.dtype, np.integer) and arr.max() > 1.0:
        hi = float(arr.max())
        lo = float(arr.min())
        arr = (arr - lo) / max(hi - lo, 1.0)
    elif arr.max() > 1.0 + 1e-6:
        hi = float(arr.max())
        arr = arr / (255.0 if hi <= 255.0 else hi)
    return np.clip(arr, 0.0, 1.0)


def measure_dsa_stats(
    gray: np.ndarray,
    *,
    vessel_mask: np.ndarray | None = None,
    wire_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute scalar distributional statistics on a 2-D DSA or fluoroscopy frame.

    Works on both simulated frames and real DIAS/CathAction frames. When
    ``vessel_mask`` is omitted, foreground dark vessels are estimated automatically
    from local contrast deficit so unlabeled real DSA frames can be measured directly.
    """
    img = _to_unit_gray(gray)
    smooth = _gaussian_blur(img, 4.0)
    high_pass = img - smooth

    if vessel_mask is not None:
        vmask = np.asarray(vessel_mask, bool)
        if vmask.shape != img.shape:
            raise ValueError(f"vessel_mask shape {vmask.shape} != image shape {img.shape}")
    else:
        # Dark structures significantly below local surround
        thresh = float(np.percentile(high_pass, 8.0))
        vmask = high_pass <= min(thresh, -0.02)

    bg_mask = ~vmask
    if not bg_mask.any():
        bg_mask = np.ones_like(vmask, dtype=bool)
    bg_vals = img[bg_mask]
    bg_median = float(np.median(bg_vals))

    # Robust high-frequency background noise std via 2-D discrete Laplacian MAD
    # Var(4*x - x_n - x_s - x_e - x_w) = 20 * sigma^2 for i.i.d. noise
    lap = (
        4.0 * img[1:-1, 1:-1]
        - img[:-2, 1:-1]
        - img[2:, 1:-1]
        - img[1:-1, :-2]
        - img[1:-1, 2:]
    ) / math.sqrt(20.0)
    # Require the full 4-neighbor Laplacian stencil to lie inside background so vessel
    # boundaries do not inflate bg_noise_std; fall back only on tiny masks.
    bg_stencil = (
        bg_mask[1:-1, 1:-1]
        & bg_mask[:-2, 1:-1]
        & bg_mask[2:, 1:-1]
        & bg_mask[1:-1, :-2]
        & bg_mask[1:-1, 2:]
    )
    if int(bg_stencil.sum()) >= 16:
        lap_bg = lap[bg_stencil]
    else:
        lap_bg = lap[bg_mask[1:-1, 1:-1]]
    if lap_bg.size == 0:
        lap_bg = lap.ravel()
    mad = float(np.median(np.abs(lap_bg - np.median(lap_bg))))
    bg_noise_std = mad / 0.67448975

    if vmask.any():
        vessel_median = float(np.median(img[vmask]))
        vessel_cnr = max(0.0, (bg_median - vessel_median) / max(bg_noise_std, 1e-4))
    else:
        vessel_cnr = 0.0

    # Band-pass residual outside vessels captures bright/dark bone subtraction halos
    mid_blur = _gaussian_blur(img, 1.5)
    broad_blur = _gaussian_blur(img, 9.0)
    halo_band = np.abs(mid_blur - broad_blur)[bg_mask]
    halo_residual_energy = float(np.percentile(halo_band, 95.0)) if halo_band.size else 0.0

    p05, p95 = np.percentile(img, [5.0, 95.0])
    dynamic_range = float(max(0.0, p95 - p05))

    wire_contrast_drop = 0.0
    if wire_mask is not None:
        wmask = np.asarray(wire_mask, bool)
        if wmask.shape != img.shape:
            raise ValueError(f"wire_mask shape {wmask.shape} != image shape {img.shape}")
        if wmask.any():
            wire_contrast_drop = float(max(0.0, bg_median - float(np.median(img[wmask]))))

    return {
        "bg_median": round(bg_median, 5),
        "bg_noise_std": round(bg_noise_std, 5),
        "vessel_cnr": round(vessel_cnr, 4),
        "halo_residual_energy": round(halo_residual_energy, 5),
        "dynamic_range_p05_p95": round(dynamic_range, 5),
        "wire_contrast_drop": round(wire_contrast_drop, 5),
    }


_DEFAULT_DIST_SCALES = {
    "vessel_cnr": 5.0,
    "bg_noise_std": 0.02,
    "halo_residual_energy": 0.05,
    "dynamic_range_p05_p95": 0.20,
    "wire_contrast_drop": 0.25,
}


def distribution_distance(
    sim_stats: dict[str, float],
    target_stats: dict[str, float],
    *,
    scales: dict[str, float] | None = None,
) -> float:
    """Normalized L2 distance between simulated and target real-DSA summary stats."""
    sc = scales or _DEFAULT_DIST_SCALES
    terms = []
    for key, scale in sc.items():
        if key in sim_stats and key in target_stats:
            terms.append(((float(sim_stats[key]) - float(target_stats[key])) / max(scale, 1e-6)) ** 2)
    if not terms:
        raise ValueError("No overlapping metric keys between sim_stats and target_stats")
    return float(math.sqrt(sum(terms) / len(terms)))


def calibrate_stress_to_stats(
    render_fn: Callable[[DSAStressParams], np.ndarray],
    target_stats: dict[str, float],
    *,
    vessel_mask: np.ndarray | None = None,
    wire_mask: np.ndarray | None = None,
    initial: DSAStressParams | None = None,
    max_iters: int = 3,
    seed: int = 0,
) -> tuple[DSAStressParams, dict]:
    """Fit ``DSAStressParams`` via deterministic coordinate search to match real-DSA stats.

    ``render_fn(params)`` returns an 8-bit or float 2-D fluoroscopy frame for ``params``.
    Returns ``(fitted_params, report)`` with initial/final distances and trace.
    """
    if max_iters < 1 or max_iters > 12:
        raise ValueError(f"max_iters must be in [1, 12], got {max_iters}")

    current = replace(initial or DSA_STRESS_PRESETS["mild"], preset="calibrated", seed=seed)

    def _eval(p: DSAStressParams) -> tuple[float, dict[str, float]]:
        img = render_fn(p)
        st = measure_dsa_stats(img, vessel_mask=vessel_mask, wire_mask=wire_mask)
        return distribution_distance(st, target_stats), st

    best_loss, best_stats = _eval(current)
    initial_loss = best_loss
    initial_stats = dict(best_stats)
    trace = [{"iter": 0, "distance": round(best_loss, 5), "stats": dict(best_stats)}]

    # Paired halo search keeps bone_contrast and motion_shift_px coupled so a 1-D step
    # cannot zero only one half of the pair and silently collapse subtraction halos.
    halo_pairs: tuple[tuple[float, float], ...] = (
        (0.0, 0.0),
        (0.18, 0.8),
        (0.28, 1.4),
        (0.36, 1.8),
        (0.48, 2.8),
        (0.65, 4.0),
        (0.82, 5.2),
    )
    i0_grid: tuple[float | None, ...] = (
        (None, 120.0, 220.0, 400.0, 750.0, 1500.0, 3000.0)
        if current.read_noise == 0.0
        else (120.0, 220.0, 400.0, 750.0, 1500.0, 3000.0)
    )
    grids: list[tuple[str, tuple]] = [
        ("i0", i0_grid),
        ("bolus_attenuation_scale", (0.35, 0.55, 0.75, 1.0, 1.3)),
        ("scatter_frac", (0.0, 0.12, 0.25, 0.40)),
        ("psf_sigma", (0.0, 0.4, 0.8, 1.2)),
    ]

    for it in range(1, max_iters + 1):
        improved = False
        best_cand = current
        for bc, ms in halo_pairs:
            cand = replace(current, bone_contrast=bc, motion_shift_px=ms)
            loss, st = _eval(cand)
            if loss + 1e-6 < best_loss:
                best_loss = loss
                best_stats = st
                best_cand = cand
                improved = True
        current = best_cand

        for field_name, candidates in grids:
            best_cand = current
            for val in candidates:
                cand = replace(current, **{field_name: val})
                loss, st = _eval(cand)
                if loss + 1e-6 < best_loss:
                    best_loss = loss
                    best_stats = st
                    best_cand = cand
                    improved = True
            current = best_cand
        trace.append({"iter": it, "distance": round(best_loss, 5), "stats": dict(best_stats)})
        if not improved:
            break

    report = {
        "initial_distance": round(initial_loss, 5),
        "final_distance": round(best_loss, 5),
        "initial_stats": initial_stats,
        "final_stats": best_stats,
        "target_stats": dict(target_stats),
        "iterations": len(trace) - 1,
        "trace": trace,
    }
    return current, report


__all__ = [
    "DSA_STRESS_PRESETS",
    "PRESET_ORDER",
    "REFERENCE_DISTRIBUTIONS",
    "STRESS_SCHEMA",
    "DSAStressParams",
    "apply_detector_stress",
    "calibrate_stress_to_stats",
    "clutter_attenuation",
    "distribution_distance",
    "edge_bolus_weights",
    "effective_frame_index",
    "measure_dsa_stats",
    "resolve_stress",
    "subtraction_halo_attenuation",
    "synthetic_bone_field",
    "venous_blush_attenuation",
]
