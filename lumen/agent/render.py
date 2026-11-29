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
    """A C-arm position and field: angles in degrees, the field's centre and width in mm."""
    lao: float
    cra: float
    center: tuple
    field_mm: float
    size: int = 384

    def project(self, points) -> np.ndarray:
        """Pixel coordinates (column, row) of 3-D points; row 0 is the top of the image."""
        d = view_direction(self.lao, self.cra)
        right, up = _image_axes(d)
        p = np.asarray(points, float).reshape(-1, 3) - np.asarray(self.center, float)
        scale = self.size / self.field_mm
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


def _chord_layer(view: View, points: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Path length (mm) through one tube: the deepest chord of its discs at each pixel."""
    size = view.size
    px_mm = view.field_mm / size
    pts, rs = _densify(points, radii, step=max(px_mm, 0.25))
    uv = view.project(pts)
    out = np.zeros((size, size), np.float32)
    for (c, r), rad in zip(uv, rs):
        rp = rad / px_mm
        c0, c1 = int(np.floor(c - rp)), int(np.ceil(c + rp)) + 1
        r0, r1 = int(np.floor(r - rp)), int(np.ceil(r + rp)) + 1
        if c1 <= 0 or r1 <= 0 or c0 >= size or r0 >= size:
            continue
        c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, size), min(r1, size)
        cc, rr = np.meshgrid(np.arange(c0, c1) + 0.0, np.arange(r0, r1) + 0.0)
        d2 = ((cc - c) ** 2 + (rr - r) ** 2) * px_mm ** 2
        chord = 2.0 * np.sqrt(np.clip(rad ** 2 - d2, 0.0, None))
        np.maximum(out[r0:r1, c0:c1], chord, out=out[r0:r1, c0:c1])
    return out


def roadmap(asset, view: View) -> np.ndarray:
    """The contrast road-map's transmission image (1 = clear) for every vessel of an asset."""
    length = np.zeros((view.size, view.size), np.float32)
    for e in asset.edges:
        pts, field = asset.edge_arrays(e)
        pts = np.asarray(pts, float)
        # the lumen's mean radius around the circumference, along the centreline
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        s = arc * (field.s[-1] / arc[-1]) if arc[-1] > 0 else arc
        radii = np.interp(s, field.s, field.R.mean(axis=1))
        length += _chord_layer(view, pts, radii)
    return BACKGROUND * np.exp(-MU_CONTRAST * length)


def _stroke(img: np.ndarray, uv: np.ndarray, width_px: float, level: float):
    size = img.shape[0]
    half = width_px / 2.0
    for a, b in zip(uv[:-1], uv[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) * 2)))
        for t in np.linspace(0.0, 1.0, n + 1):
            c, r = a + (b - a) * t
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


def frame(base: np.ndarray, view: View, wire_nodes, target=None, *, wire_radius_mm=0.2,
          seed: int = 0) -> np.ndarray:
    """One fluoroscopy frame as 8-bit grey: road-map, wire, target ring and noise."""
    img = base.copy()
    uv = view.project(wire_nodes)
    width = max(1.6, 2.0 * wire_radius_mm * view.size / view.field_mm)
    _stroke(img, uv, width, WIRE_LEVEL)
    if target is not None:
        _ring(img, view.project(target)[0], radius_px=max(7.0, 0.025 * view.size), level=0.97)
    rng = np.random.default_rng(seed)
    img = img + rng.normal(0.0, NOISE, img.shape) * np.sqrt(np.clip(img, 0.05, 1.0))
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
